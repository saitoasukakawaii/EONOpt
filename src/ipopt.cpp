#include "eonopt/hpc_backends.hpp"
#include <IpIpoptApplication.hpp>
#include <IpTNLP.hpp>
#include <exception>

namespace eonopt {
namespace {
using Ipopt::Index;
using Ipopt::Number;
class NLP final : public Ipopt::TNLP {
    const ParameterSpace& space_;
    const ValueJacobian& model_;
    const Vector initial_,lo_,hi_;
    const std::size_t budget_;
    Vector last_x_,values_;
    Matrix jac_;
public:
    std::size_t calls=0;
    bool exhausted=false;
    std::exception_ptr failure;
    Vector final_x,final_g;
    double final_f=std::numeric_limits<double>::infinity();
    NLP(const ParameterSpace& s,const ValueJacobian& f,Vector initial,Vector lo,Vector hi,std::size_t budget)
        :space_(s),model_(f),initial_(std::move(initial)),lo_(std::move(lo)),hi_(std::move(hi)),budget_(budget){}
    bool evaluate(Index n,const Number* x) noexcept {
        try {
            Vector u(x,x+n);
            if(u==last_x_&&!values_.empty()) return true;
            if(calls>=budget_){exhausted=true;return false;}
            ++calls;
            auto p=space_.denormalize(u);
            auto v=model_(p);
            ensure(v.first.size()==lo_.size()+1&&v.second.size()==v.first.size(),"Ipopt response dimensions");
            require_finite(v.first);
            auto dx=space_.physical_per_unit(u);
            for(auto& row:v.second){ensure(row.size()==space_.size(),"Ipopt Jacobian dimension");for(std::size_t j=0;j<row.size();++j)row[j]*=dx[j];require_finite(row);}
            last_x_=std::move(u);values_=std::move(v.first);jac_=std::move(v.second);return true;
        }catch(...){failure=std::current_exception();return false;}
    }
    bool get_nlp_info(Index& n,Index& m,Index& nnz_jac_g,Index& nnz_h_lag,IndexStyleEnum& style) override {
        n=static_cast<Index>(space_.size());m=static_cast<Index>(lo_.size());nnz_jac_g=n*m;nnz_h_lag=0;style=C_STYLE;return true;
    }
    bool get_bounds_info(Index n,Number* xl,Number* xu,Index m,Number* gl,Number* gu) override {
        std::fill(xl,xl+n,0.);std::fill(xu,xu+n,1.);
        if(m){std::copy(lo_.begin(),lo_.end(),gl);std::copy(hi_.begin(),hi_.end(),gu);}return true;
    }
    bool get_starting_point(Index,bool init_x,Number* x,bool init_z,Number*,Number*,Index,bool init_lambda,Number*) override {
        if(!init_x||init_z||init_lambda)return false;
        std::copy(initial_.begin(),initial_.end(),x);return true;
    }
    bool eval_f(Index n,const Number* x,bool,Number& f) override {
        if(!evaluate(n,x))return false;f=values_[0];return true;
    }
    bool eval_grad_f(Index n,const Number* x,bool,Number* g) override {
        if(!evaluate(n,x))return false;std::copy(jac_[0].begin(),jac_[0].end(),g);return true;
    }
    bool eval_g(Index n,const Number* x,bool,Index m,Number* g) override {
        if(!m)return true;if(!evaluate(n,x))return false;std::copy(values_.begin()+1,values_.end(),g);return true;
    }
    bool eval_jac_g(Index n,const Number* x,bool,Index m,Index,Index* rows,Index* cols,Number* values) override {
        if(!m)return true;
        if(!values){for(Index i=0;i<m;++i)for(Index j=0;j<n;++j){rows[i*n+j]=i;cols[i*n+j]=j;}return true;}
        if(!evaluate(n,x))return false;
        for(Index i=0;i<m;++i)std::copy(jac_[i+1].begin(),jac_[i+1].end(),values+i*n);
        return true;
    }
    bool eval_h(Index,const Number*,bool,Number,Index,const Number*,bool,Index,Index*,Index*,Number*) override {return false;}
    void finalize_solution(Ipopt::SolverReturn,Index n,const Number* x,const Number*,const Number*,Index m,const Number* g,const Number*,Number f,const Ipopt::IpoptData*,Ipopt::IpoptCalculatedQuantities*) override {
        final_x.assign(x,x+n);if(m)final_g.assign(g,g+m);final_f=f;
    }
};
}
ConstrainedResult optimize_ipopt(const ParameterSpace& s,const ValueJacobian& f,const Vector& initial,
                                  const Vector& lo,const Vector& hi,std::size_t budget,int iterations,double tol) {
    auto imax=static_cast<std::size_t>(std::numeric_limits<Index>::max());
    ensure(bool(f)&&lo.size()==hi.size()&&s.size()<=imax&&lo.size()<=imax/s.size()&&budget>0&&iterations>0&&std::isfinite(tol)&&tol>0,"invalid Ipopt inputs");
    require_finite(lo);require_finite(hi);
    for(std::size_t i=0;i<lo.size();++i)ensure(lo[i]<=hi[i]&&lo[i]>-1e19&&hi[i]<1e19,"invalid finite constraint bounds");
    Ipopt::SmartPtr<NLP> problem=new NLP(s,f,s.normalize(initial),lo,hi,budget);
    Ipopt::SmartPtr<Ipopt::IpoptApplication> app=IpoptApplicationFactory();
    app->Options()->SetStringValue("hessian_approximation","limited-memory");
    app->Options()->SetNumericValue("bound_relax_factor",0);
    app->Options()->SetNumericValue("tol",tol);
    app->Options()->SetNumericValue("constr_viol_tol",tol);
    app->Options()->SetIntegerValue("max_iter",iterations);
    app->Options()->SetIntegerValue("print_level",0);
    if(app->Initialize()!=Ipopt::Solve_Succeeded)throw std::runtime_error("Ipopt initialization failed");
    auto status=app->OptimizeTNLP(problem);
    if(problem->failure)std::rethrow_exception(problem->failure);
    if(problem->final_x.empty())throw std::runtime_error("Ipopt produced no final point");
    require_finite(problem->final_g);ensure(std::isfinite(problem->final_f)&&problem->final_g.size()==lo.size(),"invalid Ipopt final output");
    double violation=0;
    for(std::size_t i=0;i<lo.size();++i)violation=std::max({violation,lo[i]-problem->final_g[i],problem->final_g[i]-hi[i]});
    StopReason reason=StopReason::failed;
    if(problem->exhausted)reason=StopReason::evaluation_limit;
    else if((status==Ipopt::Solve_Succeeded||status==Ipopt::Solved_To_Acceptable_Level)&&violation<=tol)reason=StopReason::converged;
    else if(status==Ipopt::Maximum_Iterations_Exceeded)reason=StopReason::iteration_limit;
    return {{s.denormalize(problem->final_x),problem->final_f,problem->calls,reason,"Ipopt status "+std::to_string(status)},problem->final_g,violation};
}
} // namespace eonopt
