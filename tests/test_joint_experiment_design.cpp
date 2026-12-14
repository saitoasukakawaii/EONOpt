#include <eonopt/joint_experiment_design.hpp>
#include <iomanip>
#include <iostream>
using namespace eonopt;
namespace {
void gate(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
void near(double x,double y,double tol=1e-12){gate(std::isfinite(x)&&std::abs(x-y)<tol,"Design gain mismatch");}
void rank_first(){
    const Matrix base{{1.,0.,0.}};
    const std::vector<ExperimentCandidate> c{{"redundant",{{100.,0.,0.}},1},
        {"b",{{0.,1.,0.}},2},{"c",{{0.,0.,1.}},2},
        {"bc",{{0.,1.,0.},{0.,0.,1.}},5}};
    ExperimentDesignOptions o;o.budget=6;
    const auto r=greedy_experiment_design(base,c,{},o);
    gate(r.initial_data_rank==1&&r.initial_augmented_rank==1&&r.final_data_rank==3,"Rank recovery");
    gate(r.selected.size()==2&&r.selected[0].index==3&&r.selected[1].index==0&&r.spent==6,"Rank-first selection");
    gate(!r.selected[0].logdet_gain&&r.selected[1].logdet_gain.has_value(),"Undefined singular determinant gain");
    near(*r.selected[1].logdet_gain,std::log(10001.));
    gate(r.stop==ExperimentDesignStop::budget_limit,"Rank design budget");
    std::cout<<"DESIGN_RANK initial="<<r.initial_data_rank<<" final="<<r.final_data_rank
             <<" cost="<<r.spent<<" gain="<<*r.selected[1].logdet_gain<<'\n';
}
void cost_and_update(){
    const Matrix base{{1.,0.},{0.,1.}};
    const std::vector<ExperimentCandidate> c{{"A",{{2.,0.}},1},
        {"B",{{2.,0.}},1},{"C",{{0.,1.}},1},
        {"expensive",{{3.,0.},{0.,3.}},4}};
    ExperimentDesignOptions o;o.budget=2;
    const auto r=greedy_experiment_design(base,c,{},o);
    // Initial A/B gain log(5), C gain log(2). After A, the repeated A
    // direction only contributes log(9/5) < log(2). Must recompute.
    gate(r.selected.size()==2&&r.selected[0].index==0&&r.selected[1].index==2,"Updated information and ties");
    near(*r.selected[0].logdet_gain,std::log(5.));near(*r.selected[1].logdet_gain,std::log(2.));
    gate(r.spent==2&&r.final_data_rank==2,"Cost accounting");
    o.budget=4;const auto b=greedy_experiment_design(base,c,{},o);
    gate(!b.selected.empty()&&b.selected[0].index==0,"Cost-normalized D gain");
    // The budget expires part way through the initial candidate scan.
    o.max_factorizations=4;const auto limited=greedy_experiment_design(base,c,{},o);
    gate(limited.selected.empty()&&limited.spent==0&&limited.factorizations==4&&
         limited.stop==ExperimentDesignStop::factorization_limit,"Partial scoring committed");
    std::cout<<"DESIGN_UPDATED gains="<<*r.selected[0].logdet_gain<<','<<*r.selected[1].logdet_gain
             <<" factorizations="<<r.factorizations<<'\n';
}
void prior_and_contracts(){
    ExperimentDesignOptions o;o.budget=1;
    const auto p=greedy_experiment_design({{1.,0.}},{{"new",{{0.,2.}},1}},{0.,1.},o);
    gate(p.initial_data_rank==1&&p.initial_augmented_rank==2&&p.final_data_rank==2,"Prior hidden rank");
    near(*p.selected[0].logdet_gain,std::log(5.));
    const auto s=greedy_experiment_design({{1.,0.}},{{"same",{{2.,0.}},1}},{},o);
    gate(s.selected.empty()&&s.stop==ExperimentDesignStop::rank_stalled,"Singular design stall");
    const auto z=greedy_experiment_design({{1.}},{{"zero",{{0.}},1}},{},o);
    gate(z.selected.empty()&&z.stop==ExperimentDesignStop::no_gain,"Zero information gain");
    bool rejected=false;try{(void)greedy_experiment_design({{1.}},{{"bad",{{1.}},0}},{},o);}
    catch(const std::invalid_argument&){rejected=true;}gate(rejected,"Zero cost accepted");
    rejected=false;try{(void)greedy_experiment_design({{1.}},{{"bad",{{1.}},1}},{-1.},o);}
    catch(const std::invalid_argument&){rejected=true;}gate(rejected,"Negative prior accepted");
}
}
int main(){std::cout<<std::setprecision(17);rank_first();cost_and_update();prior_and_contracts();}
