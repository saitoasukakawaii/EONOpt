#include <eonopt/joint_information.hpp>
#include <iomanip>
#include <iostream>
using namespace eonopt;
namespace {
void gate(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
void near(double a,double b,double tol=1e-10){gate(std::isfinite(a)&&std::abs(a-b)<=tol,"information numerical mismatch");}
void data_and_prior(){
    const Matrix j{{1.,2.},{2.,4.},{3.,6.}};
    const auto a=local_information(j);
    gate(a.data_rank.rank==1&&a.augmented_rank.rank==1&&a.status==CovarianceStatus::rank_deficient&&a.covariance.empty(),"data rank or singular gate");
    const auto b=local_information(j,{1.,1.},{2.,3.});
    gate(b.data_rank.rank==1&&b.augmented_rank.rank==2&&b.status==CovarianceStatus::available,"prior must not change data rank");
    // H=[[15,28],[28,57]], det=71. Data alone is rank one.
    near(b.covariance[0][0],57./71.);near(b.covariance[0][1],-28./71.);
    near(b.covariance[1][0],-28./71.);near(b.covariance[1][1],15./71.);
    near(b.physical_covariance[0][0],4.*57./71.);near(b.physical_covariance[0][1],-6.*28./71.);
    near(b.physical_covariance[1][1],9.*15./71.);
    near(b.correlation[0][1],-28./std::sqrt(57.*15.));
    gate(b.inverse_error<1e-10,"prior inverse residual");
    const auto bound=local_information(j,{1.,1.},{},{true,false});
    gate(bound.status==CovarianceStatus::active_bound&&bound.covariance.empty()&&bound.data_rank.rank==1,"bound guard");
    const auto zero=local_information({{0.,0.}},{4.,9.});
    gate(zero.data_rank.rank==0&&zero.augmented_rank.rank==2&&zero.status==CovarianceStatus::available,"zero data with prior");
    near(zero.covariance[0][0],.25);near(zero.covariance[1][1],1./9.);
    std::cout<<"INFO_PRIOR data_rank="<<b.data_rank.rank<<" augmented_rank="<<b.augmented_rank.rank
             <<" C00="<<b.covariance[0][0]<<" C01="<<b.covariance[0][1]<<" inverse_error="<<b.inverse_error<<'\n';
}
void joint_and_pivot(){
    std::size_t calls=0,held=0;
    JointProblem p({"shared","a","b"},{
        {"a",ExperimentRole::training,{0,1},2,4.,[&](const Vector&){++calls;return ResidualBlock{{0.,0.},{{1.,1.},{1.,0.}}};}},
        {"b",ExperimentRole::training,{2,0},1,1.,[&](const Vector&){++calls;return ResidualBlock{{0.},{{1.,2.}}};}},
        {"hold",ExperimentRole::holdout,{0},1,1.,[&](const Vector&){++held;return ResidualBlock{{0.},{{1.}}};}}
    });
    const auto snapshot=p.linearize({2.,3.,-1.},ExperimentRole::training);
    const auto a=joint_information(snapshot,{}, {2.,3.,4.});
    gate(calls==2&&held==0,"diagnostic invoked a model");
    gate(a.status==CovarianceStatus::available&&a.data_rank.rank==3,"joint full rank");
    // J = [[2,2,0],[2,0,0],[2,0,1]]. C = J^-1 J^-T.
    const Matrix expected{{.25,-.25,-.5},{-.25,.5,.5},{-.5,.5,2.}};
    for(std::size_t i=0;i<3;++i)for(std::size_t j=0;j<3;++j)near(a.covariance[i][j],expected[i][j]);
    near(a.physical_covariance[1][2],6.);near(a.standard_deviation[2],std::sqrt(2.));
    // Make the second column much larger: QR must unpermute covariance.
    const auto b=local_information({{1.,0.},{0.,100.},{0.,0.}});
    gate(b.status==CovarianceStatus::available&&b.data_rank.permutation[0]==1,"pivot order");
    near(b.covariance[0][0],1.);near(b.covariance[1][1],1e-4);near(b.covariance[0][1],0.);
    std::cout<<"INFO_JOINT rank="<<a.data_rank.rank<<" max_inverse_error="<<a.inverse_error
             <<" model_calls="<<calls<<" holdout_calls="<<held<<'\n';
}
void ill_conditioned(){
    const auto a=local_information({{1.,1.},{0.,1e-10}});
    gate(a.data_rank.rank==1&&a.status==CovarianceStatus::rank_deficient,"rank gate on near dependent columns");
    InformationOptions o;o.rank_relative_tolerance=1e-12;
    const auto b=local_information({{1.,1.},{0.,1e-10}},{},{},{},o);
    gate(b.data_rank.rank==2,"relative rank diagnostic");
    // The inverse check may reject this badly conditioned case on a platform
    // where extended precision is insufficient. Do not demand covariance.
    gate(b.status==CovarianceStatus::numerical_failure||b.status==CovarianceStatus::available,"invalid covariance verdict");
    const auto tiny=local_information({{1e-200}});
    gate(tiny.status==CovarianceStatus::numerical_failure&&tiny.covariance.empty(),"overflowed covariance published");
    bool rejected=false;try{(void)local_information({{1.}}, {-1.});}catch(const std::invalid_argument&){rejected=true;}
    gate(rejected,"negative prior accepted");rejected=false;
    try{(void)local_information({{1.,2.},{3.}});}catch(const std::invalid_argument&){rejected=true;}
    gate(rejected,"ragged matrix accepted");
}
}
int main(){std::cout<<std::setprecision(17);data_and_prior();joint_and_pivot();ill_conditioned();}
