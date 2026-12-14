#include "joint_periodic_inverse.hpp"
#include <eonopt/physical_prior_joint.hpp>
#include <json/json.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <initializer_list>

namespace pc=eonopt::periodic_cardio;
namespace opt=eonopt;
namespace native=eon::cardio;
namespace be=eon::cardio::experimental;
using opt::Vector;
using opt::Matrix;

namespace {
using Json::Value;
using pc::require;
constexpr std::size_t input_limit=4U*1024U*1024U;
void fields(const Value& v,std::initializer_list<const char*> names){
    require(v.isObject()&&v.size()==names.size(),"Unexpected JSON fields");
    for(const char* key:names)require(v.isMember(key),"Missing JSON field");
}
void array(const Value& v,std::size_t lo,std::size_t hi){
    require(v.isArray()&&v.size()>=lo&&v.size()<=hi,"Invalid array size");
}
std::string label(const Value& v){
    require(v.isString(),"Expected string");
    auto s=v.asString();
    require(!s.empty()&&s.size()<=128&&s.find('\0')==std::string::npos,"Invalid string");
    return s;
}
double number(const Value& v){
    require(v.isNumeric()&&!v.isBool(),"Expected JSON number");
    const double x=v.asDouble();require(std::isfinite(x),"Nonfinite JSON number");return x;
}
std::size_t count(const Value& v,std::size_t lo,std::size_t hi){
    require(v.isUInt()&&v.type()!=Json::realValue,"Expected unsigned JSON integer");
    const auto n=static_cast<std::size_t>(v.asUInt());
    require(n>=lo&&n<=hi,"Integer outside allowed range");return n;
}
Value load(const char* path){
    std::ifstream stream(path,std::ios::binary);
    require(bool(stream),"Cannot open periodic request");
    std::string raw(input_limit+1,'\0');
    stream.read(raw.data(),static_cast<std::streamsize>(raw.size()));
    require(!stream.bad()&&static_cast<std::size_t>(stream.gcount())<=input_limit,"Request byte limit or read error");
    raw.resize(static_cast<std::size_t>(stream.gcount()));
    require(raw.find('\0')==std::string::npos,"NUL in JSON");
    Json::CharReaderBuilder builder;
    Json::CharReaderBuilder::strictMode(&builder.settings_);
    builder["collectComments"]=false;builder["stackLimit"]=32;
    builder["rejectDupKeys"]=true;builder["failIfExtra"]=true;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    Value v;Json::String error;
    if(!reader->parse(raw.data(),raw.data()+raw.size(),&v,&error))
        throw std::invalid_argument("Invalid request JSON: "+error);
    return v;
}
std::string json(const Value& v){
    Json::StreamWriterBuilder b;b["indentation"]="";
    return Json::writeString(b,v);
}
struct Global {opt::Parameter parameter;std::string unit;double initial;};
double factor(const std::string& kind,const std::string& unit){
    constexpr double mmhg=133.322; // matches gui_parameters cardio-v1
    if(kind=="resistance"){
        if(unit=="mmHg*s/mL")return 1.;
        if(unit=="Pa*s/m^3")return 1e-6/mmhg;
        if(unit=="mmHg*min/L")return .06;
    }
    if(kind=="prescribed_pressure"){
        if(unit=="mmHg")return 1.;
        if(unit=="Pa")return 1./mmhg;
        if(unit=="kPa")return 1000./mmhg;
    }
    throw std::invalid_argument("Incompatible global and native parameter unit");
}
pc::ObservationKind observation_kind(const std::string& kind){
    using K=pc::ObservationKind;
    if(kind=="initial")return K::initial;
    if(kind=="endpoint")return K::endpoint;
    if(kind=="interval_transport")return K::interval_transport;
    if(kind=="cycle_transport")return K::cycle_transport;
    throw std::invalid_argument("Unsupported observation kind");
}
pc::PeriodicExperiment experiment(const Value& e,const std::vector<Global>& globals){
    fields(e,{"name","role","network","grid_s","phase_coordinates","bindings","observations","weight"});
    const auto role=label(e["role"]);
    require(role=="train"||role=="holdout","Invalid experiment role");
    const auto weight=number(e["weight"]);require(weight>0.,"Nonpositive experiment weight");
    const auto& network=e["network"];
    require(network.isObject(),"Expected embedded native network");
    array(network["modules"],1,64);
    // Restrict this first file-driven API to smooth open R/C/cosine/RL
    // networks. No file inclusion, arbitrary commands or valve events.
    bool prescribed=false;
    for(const auto& module:network["modules"]){
        require(module.isObject(),"Invalid native module");
        const auto type=label(module["type"]);
        require(type=="Pressure"||type=="C"||type=="Chamber"||type=="R"||type=="RL"||type=="Junction",
                "Unsupported native periodic module");
        if(type=="Chamber")require(label(module["activation"])=="cosine","Only smooth cosine chamber supported");
        if(type=="Pressure")prescribed=true;
    }
    require(prescribed,"Open network with prescribed pressure required");
    auto cfg=native::parse_config(json(network));
    require(!cfg.rk4&&cfg.nodes.size()+cfg.branches.size()<=64,"Invalid native network dimensions or integrator");
    for(const auto& n:cfg.nodes)
        require(n.beta==0.&&n.pactive==0.&&n.s==0.&&n.slope==0.&&n.qsource==0.,
                "Unsupported nonlinear storage or forcing");
    array(e["grid_s"],1,1000);
    std::vector<be::NativeRequest> grid;
    double last=0.;
    for(const auto& entry:e["grid_s"]){
        const auto end=number(entry);require(end>last,"Nonincreasing phase grid");
        grid.push_back({end,be::NativeRequestKind::smooth,"",""});last=end;
    }
    const auto period=60./cfg.hr;
    require(std::isfinite(period)&&period>0.&&std::abs(last-period)<=1e-11*period,
            "Grid must end at exactly one cardiac period");
    array(e["bindings"],1,32);
    std::vector<be::BEParameter> parameters;
    std::vector<pc::ParameterBinding> bindings;
    std::set<std::size_t> used;
    for(const auto& b:e["bindings"]){
        fields(b,{"kind","component","global"});
        const auto kind=label(b["kind"]),component=label(b["component"]),global=label(b["global"]);
        const auto it=std::find_if(globals.begin(),globals.end(),[&](const Global& g){return g.parameter.name==global;});
        require(it!=globals.end(),"Unknown global parameter");
        const auto j=static_cast<std::size_t>(it-globals.begin());
        require(used.insert(j).second,"Duplicate global parameter binding");
        const auto f=factor(kind,it->unit);
        const auto lo=it->parameter.lower*f,hi=it->parameter.upper*f,init=it->initial*f;
        require(std::isfinite(lo)&&std::isfinite(hi)&&lo<hi&&std::isfinite(init)&&lo<=init&&init<=hi,
                "Unrepresentable native parameter bounds");
        if(kind=="resistance"){
            require(lo>0.,"Resistance lower bound must be positive");
            std::size_t matched=0;
            for(auto& branch:cfg.branches)if(branch.name==component&&branch.r>0.&&branch.cq==0.){
                branch.r=init;++matched;
            }
            require(matched==1,"Unknown native resistance component");
            parameters.push_back({be::BEParameterKind::resistance,component});
        }else{
            std::size_t matched=0;
            for(auto& node:cfg.nodes)if(node.name==component&&node.activation==native::Activation::pressure){
                node.pext=init;++matched;
            }
            require(matched==1,"Unknown native pressure component");
            parameters.push_back({be::BEParameterKind::prescribed_pressure,component});
        }
        bindings.push_back({pc::parameter_label(parameters.back()),j,f});
    }
    // Coordinate chart for an open smooth network. The native shooting
    // kernel still checks invariance and nonsingularity at execution.
    be::HybridNetwork net(cfg);
    const auto n=net.names().size();
    require(n<=128,"Native coordinate limit");
    array(e["phase_coordinates"],1,32);
    const auto d=static_cast<std::size_t>(e["phase_coordinates"].size());
    Matrix basis(n,Vector(d)),left(d,Vector(n));
    std::set<std::string> expected,selected;
    for(const auto& node:cfg.nodes)
        if(node.activation!=native::Activation::pressure&&node.activation!=native::Activation::junction)
            expected.insert("V_"+node.name);
    for(const auto& branch:cfg.branches)if(branch.l>0.)
        expected.insert("Q_"+branch.name);
    std::size_t index=0;
    for(const auto& item:e["phase_coordinates"]){
        auto name=label(item);
        require(expected.count(name)==1&&selected.insert(name).second,"Invalid or repeated phase coordinate");
        const auto i=net.dof(name);basis[i][index]=1.;left[index][i]=1.;++index;
    }
    require(selected==expected,"Phase coordinates must cover the open differential state");
    array(e["observations"],1,512);
    std::vector<pc::Observation> observations;
    for(const auto& o:e["observations"]){
        fields(o,{"kind","step","name","unit","target","sigma"});
        observations.push_back({observation_kind(label(o["kind"])),count(o["step"],0,999),
                                label(o["name"]),label(o["unit"]),number(o["target"]),number(o["sigma"])});
    }
    auto seed=net.initial();
    return {label(e["name"]),role=="train"?opt::ExperimentRole::training:opt::ExperimentRole::holdout,
            pc::Model(std::move(cfg),std::move(seed),std::move(grid),std::move(basis),std::move(left),
                      std::move(parameters),std::move(observations)),std::move(bindings),weight};
}
const char* stop_name(opt::TrustStop stop){
    switch(stop){
    case opt::TrustStop::stationary:return "stationary";
    case opt::TrustStop::evaluation_limit:return "evaluation_limit";
    case opt::TrustStop::action_limit:return "action_limit";
    case opt::TrustStop::iteration_limit:return "iteration_limit";
    case opt::TrustStop::radius_limit:return "radius_limit";
    }
    throw std::logic_error("Unknown trust stop");
}
Value vector_json(const Vector& x){
    Value out(Json::arrayValue);for(double a:x)out.append(a);return out;
}
Value matrix_json(const Matrix& m){
    Value out(Json::arrayValue);for(const auto& row:m)out.append(vector_json(row));return out;
}
Value jacobian_json(const opt::JointLinearization& lin){
    Matrix rows(lin.rows(),Vector(lin.dimension()));
    for(std::size_t j=0;j<lin.dimension();++j){
        Vector v(lin.dimension());v[j]=1.;const auto col=lin.apply(v);
        for(std::size_t i=0;i<lin.rows();++i)rows[i][j]=col[i];
    }
    return matrix_json(rows);
}
const char* covariance_name(opt::CovarianceStatus status){
    switch(status){
    case opt::CovarianceStatus::available:return "available";
    case opt::CovarianceStatus::rank_deficient:return "rank_deficient";
    case opt::CovarianceStatus::active_bound:return "active_bound";
    case opt::CovarianceStatus::numerical_failure:return "numerical_failure";
    }
    throw std::logic_error("Unknown covariance status");
}
Value costs(const opt::JointLinearization& lin){
    Value out(Json::arrayValue);
    for(const auto& c:lin.costs()){
        Value row;row["name"]=c.name;row["rows"]=static_cast<Json::UInt>(c.rows);row["objective"]=c.objective;
        out.append(row);
    }
    return out;
}
}
int main(int argc,char** argv)try{
    require(argc==3,"usage: eonopt-periodic-json validate|fit|sample-training request.json");
    const std::string command=argv[1];require(command=="validate"||command=="fit"||command=="sample-training","Unknown command");
    const auto v=load(argv[2]);
    fields(v,{"schema","parameters","experiments","options","training_budget","holdout_budget"});
    require(label(v["schema"])=="eonopt.native-periodic-request.v1","Unsupported request schema");
    array(v["parameters"],1,32);array(v["experiments"],2,16);
    std::vector<Global> globals;std::vector<opt::Parameter> parameters;Vector initial;
    opt::PhysicalPriors priors;
    std::set<std::string> names;
    for(const auto& p:v["parameters"]){
        if(p.isMember("prior_mean")||p.isMember("prior_sd")){
            fields(p,{"name","unit","lower","upper","initial","scale","prior_mean","prior_sd"});
            priors.push_back(opt::PhysicalGaussianPrior{number(p["prior_mean"]),number(p["prior_sd"])});
        }else{
            fields(p,{"name","unit","lower","upper","initial","scale"});
            priors.push_back(std::nullopt);
        }
        const auto name=label(p["name"]),scale=label(p["scale"]);
        require(names.insert(name).second&&(scale=="linear"||scale=="log"),"Invalid global name or scale");
        opt::Parameter spec{name,number(p["lower"]),number(p["upper"]),
                            scale=="log"?opt::Scale::logarithmic:opt::Scale::linear};
        const auto x=number(p["initial"]);
        globals.push_back({spec,label(p["unit"]),x});parameters.push_back(spec);initial.push_back(x);
    }
    opt::ParameterSpace space(std::move(parameters));
    (void)opt::physical_prior_rows(space,priors,space.normalize(initial));
    const auto& opts=v["options"];
    fields(opts,{"max_iterations","max_evaluations","gradient_tolerance"});
    opt::TrustOptions options;
    options.max_iterations=count(opts["max_iterations"],1,256);
    options.max_evaluations=count(opts["max_evaluations"],1,256);
    options.gradient_tolerance=number(opts["gradient_tolerance"]);
    require(options.gradient_tolerance>0.&&options.gradient_tolerance<1.,"Invalid gradient tolerance");
    options.cg_relative_tolerance=1e-3;
    const auto training=count(v["training_budget"],1,4096),holdout=count(v["holdout_budget"],1,16);
    std::vector<pc::PeriodicExperiment> experiments;
    for(const auto& e:v["experiments"])experiments.push_back(experiment(e,globals));
    const auto problem=pc::make_periodic_problem(std::move(space),std::move(experiments));
    pc::validate_periodic_budget(problem,training,holdout,options);
    Value out;
    out["schema"]="eonopt.native-periodic-result.v1";
    out["scope"]="smooth fixed-phase open native 0D; reported optimization diagnostics, not independent or clinical acceptance";
    out["training_budget"]=static_cast<Json::UInt>(training);out["holdout_budget"]=static_cast<Json::UInt>(holdout);
    out["training_experiments"]=static_cast<Json::UInt>(problem.unit_problem().training_count());
    out["holdout_experiments"]=static_cast<Json::UInt>(problem.unit_problem().holdout_count());
    if(command=="validate"){
        out["status"]="validated_configuration";out["periodic_model_callbacks"]=0;
    }else if(command=="sample-training"){
        const auto data=problem.linearize_physical(initial,opt::ExperimentRole::training);
        out["status"]="sampled_training";
        out["training_objective"]=data.value();
        out["training_costs"]=costs(data);
        out["training_model_callbacks"]=out["training_experiments"];
        out["holdout_model_callbacks"]=0;
    }else{
        const auto result=opt::fit_physical_map(problem,initial,priors,training,options);
        const auto& fit=result.training;const auto& optimizer=fit.fit.optimizer;
        const auto held=problem.linearize_physical(fit.physical,opt::ExperimentRole::holdout);
        out["status"]=stop_name(optimizer.stop);
        out["training_objective"]=result.data.value();out["holdout_objective"]=held.value();
        out["prior_objective"]=.5*opt::trust_detail::dot(result.prior.residual,result.prior.residual);
        out["map_objective"]=optimizer.value;
        out["projected_gradient"]=optimizer.projected_gradient;
        out["roundoff_polish_steps"]=static_cast<Json::UInt>(optimizer.roundoff_polish_steps);
        out["training_model_callbacks"]=static_cast<Json::UInt>(fit.fit.model_evaluations);
        out["holdout_model_callbacks"]=out["holdout_experiments"];
        out["training_costs"]=costs(result.data);out["holdout_costs"]=costs(held);
        out["unit_coordinates"]=vector_json(optimizer.x);
        out["unit_gradient"]=vector_json(optimizer.gradient);
        out["training_residual"]=vector_json(result.data.residual());
        out["training_jacobian_unit"]=jacobian_json(result.data);
        out["holdout_residual"]=vector_json(held.residual());
        out["prior_residual"]=vector_json(result.prior.residual);
        out["prior_jacobian_diagonal"]=vector_json(result.prior.diagonal);
        const auto& info=result.information;
        out["data_rank"]=static_cast<Json::UInt>(info.data_rank.rank);
        out["augmented_rank"]=static_cast<Json::UInt>(info.augmented_rank.rank);
        out["covariance_status"]=optimizer.stop==opt::TrustStop::stationary?covariance_name(info.status):"nonstationary";
        out["unit_covariance"]=matrix_json(info.covariance);
        out["physical_covariance"]=matrix_json(info.physical_covariance);
        out["covariance_inverse_error"]=info.inverse_error;
        out["parameters"]=Value(Json::arrayValue);
        for(std::size_t j=0;j<globals.size();++j){
            Value p;p["name"]=globals[j].parameter.name;p["unit"]=globals[j].unit;p["value"]=fit.physical[j];
            out["parameters"].append(p);
        }
    }
    std::cout<<json(out)<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<"error: "<<e.what()<<'\n';return 1;}
