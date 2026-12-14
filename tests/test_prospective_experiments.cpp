#include <eonopt/prospective_experiments.hpp>
#include <iomanip>
#include <iostream>
using namespace eonopt;
namespace {
void gate(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
void near(double a,double b,double tolerance=1e-10){gate(std::isfinite(a)&&std::abs(a-b)<=tolerance,"Prospective numerical mismatch");}
}
int main(){
    std::size_t baseline_calls=0,calls=0;
    ParameterSpace space({{"shared",1.,4.,Scale::logarithmic},{"pressure",0.,10.}});
    JointProblem problem({"shared","pressure"},{{"training",ExperimentRole::training,{0,1},2,1.,
        [&](const Vector&){++baseline_calls;return ResidualBlock{{0.,0.},{{1.,0.},{0.,1.}}};}}});
    const Vector point{2.,5.};const auto u=space.normalize(point);
    const auto training=problem.linearize(u,ExperimentRole::training);
    const auto scale=space.physical_per_unit(u);
    std::vector<ProspectiveExperiment> c{
        {"a",{1,0},1,1,4.,[&](const Vector& p){++calls;near(p[0],5.);near(p[1],2.);return Matrix{{0.,1./scale[0]}};}},
        {"b",{0},1,1,1.,[&](const Vector&){++calls;return Matrix{{2./scale[0]}};}},
        {"c",{1},1,1,1.,[&](const Vector&){++calls;return Matrix{{1./scale[1]}};}}
    };
    bool rejected=false;try{(void)prospective_blocks(space,point,training,c,{"holdout"},2);}
    catch(const std::invalid_argument&){rejected=true;}gate(rejected&&calls==0,"Budget dispatched partial pool");
    auto bad=c;bad.back().name="holdout";rejected=false;
    try{(void)prospective_blocks(space,point,training,bad,{"holdout"},3);}
    catch(const std::invalid_argument&){rejected=true;}gate(rejected&&calls==0,"Reserved name dispatched");
    bad=c;bad.back().columns={0,0};rejected=false;
    try{(void)prospective_blocks(space,point,training,bad,{"holdout"},3);}
    catch(const std::invalid_argument&){rejected=true;}gate(rejected&&calls==0,"Duplicate column dispatched");
    const auto blocks=prospective_blocks(space,point,training,c,{"holdout"},3);
    gate(calls==3&&blocks.model_calls==3&&baseline_calls==1,"Evaluation accounting");
    near(blocks.candidates[0].jacobian[0][0],2.);near(blocks.candidates[0].jacobian[0][1],0.);
    near(blocks.candidates[2].jacobian[0][1],1.);
    ExperimentDesignOptions o;o.budget=2;
    const auto design=greedy_experiment_design(blocks.baseline,blocks.candidates,{},o);
    gate(design.selected.size()==2&&design.selected[0].index==0&&design.selected[1].index==2,"Wrong complementary experiment");
    const auto info=local_information(planned_information_rows(blocks,design));
    gate(info.status==CovarianceStatus::available&&info.data_rank.rank==2&&calls==3&&baseline_calls==1,"Unexpected calls or rank");
    near(info.covariance[0][0],.2);near(info.covariance[1][1],.5);
    auto forged=design;forged.spent=3;rejected=false;
    try{(void)planned_information_rows(blocks,forged);}catch(const std::invalid_argument&){rejected=true;}
    gate(rejected,"Forged cost accepted");
    std::cout<<std::setprecision(17)<<"PROSPECTIVE calls="<<calls<<" baseline_calls="<<baseline_calls
             <<" selected="<<design.selected[0].index<<','<<design.selected[1].index
             <<" C00="<<info.covariance[0][0]<<" C11="<<info.covariance[1][1]<<'\n';
}
