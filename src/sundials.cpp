#include "eonopt/sundials_sensitivity.hpp"
#include <cvodes/cvodes.h>
#include <cvodes/cvodes_ls.h>
#include <nvector/nvector_serial.h>
#include <sunmatrix/sunmatrix_dense.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sundials/sundials_context.h>
#include <exception>
#include <climits>
#include <type_traits>
namespace eonopt {
namespace {
static_assert(std::is_same<realtype,double>::value,"EONOpt CVODES adapter requires double precision SUNDIALS");
struct Owner{
    SUNContext ctx=nullptr;N_Vector y=nullptr;N_Vector* s=nullptr;int ns=0;SUNMatrix a=nullptr;SUNLinearSolver ls=nullptr;void* mem=nullptr;
    ~Owner(){if(mem)CVodeFree(&mem);if(ls)SUNLinSolFree(ls);if(a)SUNMatDestroy(a);if(s)N_VDestroyVectorArray(s,ns);if(y)N_VDestroy(y);if(ctx)SUNContext_Free(&ctx);}
};
struct Data{const OdeRhs& rhs;const OdeJacobian& jac;const Vector& p;std::size_t n;std::exception_ptr error;};
void check(int flag,const char* name){if(flag!=0)throw std::runtime_error(std::string(name)+" failed: "+std::to_string(flag));}
Vector unpack(N_Vector v,std::size_t n){auto* ptr=N_VGetArrayPointer(v);return Vector(ptr,ptr+n);}
void pack(N_Vector v,const Vector& x,std::size_t n){ensure(x.size()==n,"CVODES vector dimension");require_finite(x);std::copy(x.begin(),x.end(),N_VGetArrayPointer(v));}
int rhs(realtype t,N_Vector y,N_Vector yd,void* raw){
    auto& d=*static_cast<Data*>(raw);
    try{pack(yd,d.rhs(t,unpack(y,d.n),d.p),d.n);return 0;}
    catch(...){d.error=std::current_exception();return -1;}
}
int sens(int,realtype t,N_Vector y,N_Vector,int i,N_Vector s,N_Vector sd,void* raw,N_Vector,N_Vector){
    auto& d=*static_cast<Data*>(raw);
    try{auto j=d.jac(t,unpack(y,d.n),d.p);ensure(j.first.size()==d.n&&j.second.size()==d.n,"CVODES Jacobian rows");
        auto v=unpack(s,d.n);Vector out(d.n);
        for(std::size_t k=0;k<d.n;++k){ensure(j.first[k].size()==d.n&&j.second[k].size()==d.p.size(),"CVODES Jacobian columns");require_finite(j.second[k]);out[k]=dot(j.first[k],v)+j.second[k][static_cast<std::size_t>(i)];}
        pack(sd,out,d.n);return 0;
    }catch(...){d.error=std::current_exception();return -1;}
}
}
CvodesResult cvodes_forward(const OdeRhs& f,const OdeJacobian& jac,const Vector& y0,const Vector& p,const Matrix& s0,double t0,double t1,double rtol,double atol){
    ensure(bool(f)&&bool(jac)&&!y0.empty()&&!p.empty()&&p.size()<=INT_MAX&&s0.size()==y0.size(),"invalid CVODES setup");
    require_finite(y0);require_finite(p);require_finite({t0,t1,rtol,atol});ensure(t1>t0&&rtol>0&&atol>0,"invalid CVODES time or tolerance");
    for(const auto& row:s0){ensure(row.size()==p.size(),"initial sensitivity dimension");require_finite(row);}
    Data d{f,jac,p,y0.size(),nullptr};Owner o;o.ns=static_cast<int>(p.size());
    check(SUNContext_Create(nullptr,&o.ctx),"SUNContext_Create");
    o.y=N_VNew_Serial(static_cast<sunindextype>(y0.size()),o.ctx);if(!o.y)throw std::bad_alloc();pack(o.y,y0,y0.size());
    o.s=N_VCloneVectorArray(o.ns,o.y);if(!o.s)throw std::bad_alloc();
    for(int i=0;i<o.ns;++i){Vector col(y0.size());for(std::size_t k=0;k<col.size();++k)col[k]=s0[k][i];pack(o.s[i],col,col.size());}
    o.mem=CVodeCreate(CV_BDF,o.ctx);if(!o.mem)throw std::bad_alloc();
    check(CVodeInit(o.mem,rhs,t0,o.y),"CVodeInit");check(CVodeSStolerances(o.mem,rtol,atol),"CVodeSStolerances");
    check(CVodeSetUserData(o.mem,&d),"CVodeSetUserData");
    o.a=SUNDenseMatrix(y0.size(),y0.size(),o.ctx);if(!o.a)throw std::bad_alloc();
    o.ls=SUNLinSol_Dense(o.y,o.a,o.ctx);if(!o.ls)throw std::bad_alloc();check(CVodeSetLinearSolver(o.mem,o.ls,o.a),"CVodeSetLinearSolver");
    check(CVodeSensInit1(o.mem,o.ns,CV_SIMULTANEOUS,sens,o.s),"CVodeSensInit1");
    check(CVodeSensEEtolerances(o.mem),"CVodeSensEEtolerances");check(CVodeSetSensErrCon(o.mem,SUNTRUE),"CVodeSetSensErrCon");
    check(CVodeSetMaxNumSteps(o.mem,100000),"CVodeSetMaxNumSteps");
    realtype reached=t0;int status=CVode(o.mem,t1,o.y,&reached,CV_NORMAL);if(d.error)std::rethrow_exception(d.error);check(status,"CVode");
    ensure(std::abs(reached-t1)<=1e-12*std::max(1.,std::abs(t1)),"CVODES did not reach final time");
    check(CVodeGetSens(o.mem,&reached,o.s),"CVodeGetSens");
    CvodesResult out{unpack(o.y,y0.size()),Matrix(y0.size(),Vector(p.size()))};require_finite(out.state);
    for(int i=0;i<o.ns;++i){auto col=unpack(o.s[i],y0.size());require_finite(col);for(std::size_t k=0;k<col.size();++k)out.sensitivity[k][i]=col[k];}
    return out;
}
}
