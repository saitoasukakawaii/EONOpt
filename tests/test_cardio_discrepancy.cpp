#include "eonopt/cardio_discrepancy.hpp"
#include <iostream>
using namespace eonopt;
namespace {
void gate(bool x,const char* why){if(!x)throw std::runtime_error(why);}
template<class F>void reject(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}gate(caught,"expected rejection");}
CardioResponse response(double a,double b){
    return {{{"left_inward_volume","m3",0.,.01},{"pressure","Pa",.01,.01}},{a,b}};
}
}
int main()try{
    // Adjacent fidelity discrepancies are positively correlated, not independent.
    const std::vector<CardioFidelityPair> train{
        {"a",{response(0.,1.),response(1.,3.),response(2.,5.)}},
        {"b",{response(0.,1.),response(2.,5.),response(4.,9.)}},
        {"c",{response(0.,1.),response(3.,7.),response(6.,13.)}}
    };
    auto fit=fit_paired_cardio_discrepancy(train);
    gate(fit.bias==Vector({4.,8.})&&fit.adjacent_mean==Matrix({{2.,4.},{2.,4.}}),"paired total mean");
    double v=0.,cross=0.;for(std::size_t j=0;j<3;++j){v+=fit.factor[0][j]*fit.factor[0][j];cross+=fit.factor[0][j]*fit.factor[1][j];}
    gate(std::abs(v-4.)<1e-14&&std::abs(cross-8.)<1e-14,"paired covariance retains cross-fidelity correlation");
    auto low=response(2.,3.),target=response(6.,11.);
    auto corrected=fit.corrected("held",low);
    gate(cardio_squared_error(corrected,target,{1.,2.})==0.&&cardio_squared_error(low,target,{1.,2.})==32.,"held-out corrected values");
    reject([&]{fit.corrected("a",low);});
    reject([&]{auto bad=train;bad[1].scenario="a";fit_paired_cardio_discrepancy(bad);});
    reject([&]{auto bad=train;bad[1].levels.pop_back();fit_paired_cardio_discrepancy(bad);});
    reject([&]{auto bad=train;bad[1].levels[1].layout[0].unit="mL";fit_paired_cardio_discrepancy(bad);});
    reject([&]{auto bad=train;bad[1].levels[1].layout[0].end_s=.02;fit_paired_cardio_discrepancy(bad);});
    reject([&]{auto bad=train;bad[1].levels[1].values[0]=std::numeric_limits<double>::infinity();fit_paired_cardio_discrepancy(bad);});
    reject([&]{cardio_squared_error(low,target,{1.,0.});});
    std::cout<<"CARDIO_PAIRED_REFERENCE mean=4 covariance=4 cross=8 heldout=0 PASS\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
