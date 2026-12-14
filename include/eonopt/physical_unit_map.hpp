#pragma once
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace eonopt {
// A declared positive multiplicative unit map. No unit-string inference.
// x_local = factor * x_global; J_global = J_local * diag(factor).
class PhysicalUnitMap {
    std::vector<double> factors_;
    static double multiply(double value,double factor){
        const double mapped=value*factor;
        if(!std::isfinite(value)||!std::isfinite(mapped)||(value!=0.&&mapped==0.))
            throw std::invalid_argument("Unrepresentable physical unit conversion");
        return mapped;
    }
public:
    explicit PhysicalUnitMap(std::vector<double> factors):factors_(std::move(factors)){
        if(factors_.empty()||factors_.size()>256)
            throw std::invalid_argument("Invalid physical unit map dimension");
        for(double f:factors_)if(!std::isfinite(f)||f<=0.)
            throw std::invalid_argument("Physical unit factors must be finite and positive");
    }
    std::size_t size()const noexcept{return factors_.size();}
    std::vector<double> local_values(const std::vector<double>& global)const{
        if(global.size()!=size())throw std::invalid_argument("Physical unit value shape");
        std::vector<double> local;local.reserve(size());
        for(std::size_t j=0;j<size();++j)local.push_back(multiply(global[j],factors_[j]));
        return local;
    }
    std::vector<std::vector<double>> pullback(std::vector<std::vector<double>> local)const{
        for(auto& row:local){
            if(row.size()!=size())throw std::invalid_argument("Physical unit Jacobian shape");
            for(std::size_t j=0;j<size();++j)row[j]=multiply(row[j],factors_[j]);
        }
        return local;
    }
};
} // namespace eonopt
