#include "eonopt/backends.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>

using namespace eonopt;
void check(bool yes,const char* msg) { if(!yes) throw std::runtime_error(msg); }
void near(double actual,double expected,double tol,const char* msg) {
    if(!std::isfinite(actual)||std::abs(actual-expected)>tol) {
        std::cerr<<msg<<" actual="<<actual<<" expected="<<expected<<" tolerance="<<tol<<'\n'; throw std::runtime_error(msg);
    }
}
template<class Error,class F> void throws(F f) { try { f(); } catch(const Error&) { return; } throw std::runtime_error("expected exception not raised"); }
ParameterSpace unit(std::size_t n) { std::vector<Parameter> p;for(std::size_t i=0;i<n;++i)p.push_back({"x"+std::to_string(i),0,1});return ParameterSpace(std::move(p)); }
void space_test() {
    const ParameterSpace s({{"a",-3,7},{"b",0.01,100,Scale::logarithmic}});
    for(Vector u:{Vector{0,0},Vector{1,1},Vector{0.3,0.5}}) {auto back=s.normalize(s.denormalize(u));for(std::size_t i=0;i<2;++i)near(back[i],u[i],1e-14,"roundtrip");}
    near(s.denormalize({0.2,0.5})[1],1,1e-14,"log midpoint");
    near(s.physical_per_unit({0.2,0.5})[1],std::log(10000.0),1e-12,"log transform derivative");
}
void sampling() {
    auto s=unit(3); auto a=latin_hypercube(s,127,44); check(a==latin_hypercube(s,127,44),"LHS reproducibility");
    check(a!=latin_hypercube(s,127,45),"LHS seed");
    for(std::size_t j=0;j<3;++j) { std::vector<int> counts(127);for(auto& x:a){check(x[j]>=0&&x[j]<1,"LHS bounds");++counts[static_cast<std::size_t>(127*x[j])];}for(auto c:counts)check(c==1,"LHS strata"); }
    SobolDesign d(s,10,2); check(d.size()==50,"Sobol size");
    for(std::size_t j=0;j<3;++j) for(std::size_t i=0;i<10;++i) { auto a0=d.point(i),b=d.point(i+10),ab=d.point((j+2)*10+i); for(std::size_t k=0;k<3;++k)check(ab[k]==(j==k?b[k]:a0[k]),"hybrid layout"); }
}
void sobol() {
    auto s=unit(3); Evaluator e(s,scalar_model([](auto& x){return 1+x[0]+2*x[1];}));
    SobolDesign d(s,30000,123); auto y=evaluate_sobol(e,d); auto r=sobol_jansen(d,y);
    const Vector exact{0.2,0.8,0}; for(std::size_t i=0;i<3;++i){near(r.first[i],exact[i],0.025,"additive S1");near(r.total[i],exact[i],0.025,"additive ST");}
    near(r.total[2],0,0,"inactive total"); near(r.variance,5.0/12,0.01,"analytic variance");check(e.calls()==150000,"Sobol evaluation count");
    std::cout<<"additive S1="<<r.first[0]<<","<<r.first[1]<<","<<r.first[2]<<" ST="<<r.total[0]<<","<<r.total[1]<<","<<r.total[2]<<'\n';
}
void ishigami() {
    const double pi=std::acos(-1.0); ParameterSpace s({{"a",-pi,pi},{"b",-pi,pi},{"c",-pi,pi}});
    Evaluator e(s,scalar_model([](auto& x){return std::sin(x[0])+7*std::pow(std::sin(x[1]),2)+0.1*std::pow(x[2],4)*std::sin(x[0]);}));
    SobolDesign d(s,60000,124); auto r=sobol_jansen(d,evaluate_sobol(e,d));
    const double v1=0.5+0.1*pi*pi*pi*pi/5+0.01*std::pow(pi,8)/50, v2=49.0/8, v13=0.01*std::pow(pi,8)*(1.0/18-1.0/50), v=v1+v2+v13;
    const Vector first{v1/v,v2/v,0},total{(v1+v13)/v,v2/v,v13/v};
    for(std::size_t i=0;i<3;++i) {near(r.first[i],first[i],0.035,"Ishigami S1");near(r.total[i],total[i],0.035,"Ishigami ST");}
    near(r.variance,v,0.25,"Ishigami variance");
    std::cout<<"Ishigami S1="<<r.first[0]<<","<<r.first[1]<<","<<r.first[2]<<" ST="<<r.total[0]<<","<<r.total[1]<<","<<r.total[2]<<'\n';
}
void morris_test() {
    auto s=unit(3); Evaluator e(s,scalar_model([](auto& x){return 4*x[0]-2*x[1]+0.7;}));
    auto r=morris(e,50,6,5); const Vector exact{4,-2,0}; for(std::size_t i=0;i<3;++i){near(r.mean[i],exact[i],1e-12,"Morris mean");near(r.mean_absolute[i],std::abs(exact[i]),1e-12,"Morris mu star");near(r.standard_deviation[i],0,1e-12,"Morris sigma");}
    check(e.calls()==200,"Morris count");
    Evaluator e2(s,scalar_model([](auto& x){return x[0]*x[1];}));auto q=morris(e2,100,4,17);check(q.standard_deviation[0]>0.1&&q.standard_deviation[1]>0.1,"Morris interaction");
}
void derivatives() {
    ParameterSpace s({{"a",-2,3},{"b",0.1,10,Scale::logarithmic}});
    Evaluator e(s,[](auto& x){return Vector{x[0]*x[0]+x[1],x[0]*x[1]};});
    for(Vector u:{Vector{0,0},Vector{1,1},Vector{0.4,0.5}}) {
        auto x=s.denormalize(u);auto J=jacobian(e,u,1e-5,true);near(J[0][0],2*x[0],1e-7,"df/da");near(J[0][1],1,1e-7,"df/db");near(J[1][0],x[1],1e-7,"dg/da");near(J[1][1],x[0],1e-7,"dg/db");
        auto U=jacobian(e,u);auto dx=s.physical_per_unit(u);for(std::size_t i=0;i<2;++i)for(std::size_t j=0;j<2;++j)near(U[i][j],J[i][j]*dx[j],1e-8,"chain rule");
    }
    check(e.calls()==30,"Jacobian count");
}
void derivative_plan() {
    // Unit offsets can be distinct even when the solver would see three identical values.
    ParameterSpace narrow({{"a",0,1},{"b",1e16,1e16+4}});
    Evaluator e(narrow, scalar_model([](const Vector& x){return x[1];}), 5);
    const Vector u{.5,.5};
    throws<std::invalid_argument>([&]{jacobian(e,u,1e-5,true);});
    throws<std::invalid_argument>([&]{jacobian_from_baseline(e,u,{1e16+2});});
    check(e.calls()==0,"collapsed physical stencil spent calls");
    near(jacobian(e,u,.5,true)[0][1],1.,0,"representable physical stencil");
    check(e.remaining()==0,"exact budget");

    Evaluator tiny(unit(2), scalar_model([](const Vector& x){return x[0];}));
    throws<std::invalid_argument>([&]{jacobian(tiny,{0,.5},1e-20);});
    check(tiny.calls()==0,"invalid last column spent calls");
    Evaluator short_budget(unit(2), scalar_model([](const Vector& x){return x[0];}), 3);
    throws<BudgetExhausted>([&]{jacobian(short_budget,u);});
    throws<BudgetExhausted>([&]{jacobian_from_baseline(short_budget,u,{.5});});
    check(short_budget.calls()==0,"partial stencil on budget failure");

    Matrix seen;
    Evaluator cached(unit(2), [&](const Vector& x){
        seen.push_back(x);
        return Vector{x[0]+2*x[1],x[0]*x[1]};
    }, 5);
    const auto J=jacobian_from_baseline(cached,{0,1},{2,0},.25);
    check(J==Matrix{{1,2},{1,0}},"one-sided cached Jacobian");
    check(seen==Matrix{{.25,1},{.5,1},{0,.75},{0,.5}},"perturbation order or baseline reuse");
    throws<std::domain_error>([&]{jacobian_from_baseline(cached,{0,1},{2});});
    check(cached.calls()==4,"known baseline mismatch spent calls");
    Evaluator failure(unit(1), [](const Vector&)->Vector{throw std::runtime_error("model failed");});
    throws<std::runtime_error>([&]{jacobian_from_baseline(failure,{.5},{0});});
    check(failure.calls()==1,"failed perturbation accounting");
}
void optimizer() {
    auto s=unit(2); const ScalarModel f=[](auto& x){return std::pow(x[0]-0.37,2)+2*std::pow(x[1]-1.4,2);};
    auto r=pattern_search(s,f,{0,0});check(r.stop==StopReason::converged,"optimization status");near(r.parameters[0],0.37,2e-7,"interior optimum");near(r.parameters[1],1,0,"bound optimum");near(r.objective,0.32,1e-12,"objective");
    auto b=pattern_search(s,f,{0,0},{2,0.25,1e-7});check(b.stop==StopReason::evaluation_limit&&b.evaluations==2,"hard budget");check(b.objective<f({0,0}),"best partial poll retained");
}
void calibration() {
    ParameterSpace s({{"R",0.2,3,Scale::logarithmic},{"C",0.3,5,Scale::logarithmic}});
    Model predict=[](auto& x){return Vector{80*x[0],100*std::exp(-0.3/(x[0]*x[1])),100*std::exp(-1.5/(x[0]*x[1]))};};
    auto residual=weighted_residual(predict,predict({1.2,1.8}),{1,1,1});
    auto f=[&](auto& x){return least_squares_cost(residual(x));};
    auto r=pattern_search(s,f,{0.6,3.5},{50000,0.25,1e-9});check(r.stop==StopReason::converged,"calibration status");near(r.parameters[0],1.2,1e-6,"recover R");near(r.parameters[1],1.8,1e-6,"recover C");check(r.objective<1e-10,"calibration cost");
    std::cout<<"calibration R="<<r.parameters[0]<<" C="<<r.parameters[1]<<" cost="<<r.objective<<" evaluations="<<r.evaluations<<'\n';
}
void errors() {
    auto s=unit(2); throws<std::invalid_argument>([]{ParameterSpace bad({{"x",1,1}});});throws<std::invalid_argument>([]{ParameterSpace bad({{"x",0,1},{"x",0,2}});});
    throws<std::invalid_argument>([]{ParameterSpace bad({{"x",-1,1,Scale::logarithmic}});});throws<std::invalid_argument>([&]{s.denormalize({-0.01,1});});
    Evaluator e(s,scalar_model([](auto&){return std::numeric_limits<double>::quiet_NaN();}),1);
    throws<std::domain_error>([&]{e.scalar({0,0});});check(e.calls()==1,"failed attempt counted");throws<BudgetExhausted>([&]{e.scalar({0,0});});
    Evaluator c(s,scalar_model([](auto&){return 4.;}),100);SobolDesign d(s,20,1);auto y=evaluate_sobol(c,d);throws<std::domain_error>([&]{sobol_jansen(d,y);});
    Evaluator b(s,scalar_model([](auto&){return 1.;}),2);throws<BudgetExhausted>([&]{evaluate_sobol(b,d);});check(b.calls()==0,"fixed design preflight");
    throws<std::invalid_argument>([&]{morris(b,10,5,1);});throws<std::invalid_argument>([&]{weighted_residual([](auto&){return Vector{1};},{1},{0});});
    int calls=0;Evaluator changing(s,[&](auto&){return Vector(++calls,0);});changing.evaluate({0,0});throws<std::domain_error>([&]{changing.evaluate({0,0});});
}
void adapters() {
    int enabled=0;
#ifdef EONOPT_HAS_NLOPT
    {++enabled;auto s=unit(2);auto f=[](auto& x){return std::pow(x[0]-0.2,2)+std::pow(x[1]-0.8,2);};auto r=optimize_nlopt(s,f,{0.5,0.5});check(r.stop==StopReason::converged,"NLopt converged");near(r.parameters[0],0.2,1e-5,"NLopt x");near(r.parameters[1],0.8,1e-5,"NLopt y");auto b=optimize_nlopt(s,f,{0.5,0.5},{2,0.25,1e-7});check(b.evaluations<=2&&b.stop==StopReason::evaluation_limit,"NLopt budget");}
#endif
#ifdef EONOPT_HAS_CERES
    {++enabled;auto s=unit(2);auto f=[](auto& x){return Vector{x[0]-0.3,2*(x[1]-0.7),x[0]+x[1]-1};};auto r=calibrate_ceres(s,f,3,{0.0,1.0});check(r.stop==StopReason::converged,"Ceres converged");near(r.parameters[0],0.3,1e-6,"Ceres x");near(r.parameters[1],0.7,1e-6,"Ceres y");auto b=calibrate_ceres(s,f,3,{0.0,1.0},{1,100,1e-5});check(b.evaluations==1&&b.stop==StopReason::evaluation_limit,"Ceres budget");}
#endif
#ifdef EONOPT_HAS_OPENTURNS
    {++enabled;auto s=unit(2);Evaluator e(s,scalar_model([](auto& x){return x[0]+2*x[1];}));SobolDesign d(s,40000,111);auto y=evaluate_sobol(e,d);auto r=sobol_openturns(d,y);auto n=sobol_jansen(d,y);for(std::size_t i=0;i<2;++i){near(r.first[i],n.first[i],0.025,"OpenTURNS/native S1");near(r.total[i],n.total[i],0.025,"OpenTURNS/native ST");}check(e.calls()==d.size(),"no duplicate model calls");}
#endif
    std::cout<<enabled<<" optional backends tested\n";
    if(!enabled) throw std::runtime_error("no optional backend enabled");
}
int main(int argc,char** argv) {
    const std::map<std::string,void(*)()> tests{{"space",space_test},{"sampling",sampling},{"sobol",sobol},{"ishigami",ishigami},{"morris",morris_test},{"derivatives",derivatives},{"derivative_plan",derivative_plan},{"optimizer",optimizer},{"calibration",calibration},{"errors",errors},{"adapters",adapters}};
    try { if(argc!=2)throw std::invalid_argument("test name required");tests.at(argv[1])();std::cout<<"PASS "<<argv[1]<<'\n';return 0; }
    catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
