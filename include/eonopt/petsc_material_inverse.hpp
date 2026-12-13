#pragma once
#ifdef EONOPT_HAS_PETSC
#include "eonopt/petsc_spatial_precision.hpp"

namespace eonopt {
// Borrow A and B, with matching intermediate Vec ownership.
// Matrix-free R_E B and B^T R_E^T, including rectangular or shell A.
// All handles and layouts must remain unchanged during the owner's life.
// No assembled product and no replicated material or control vector.
class PetscRightComposition {
    Mat a_=nullptr,b_=nullptr,shell_=nullptr;
    spatial_detail::VecWork intermediate_;
    static PetscErrorCode apply(Mat shell,Vec x,Vec y,bool transpose){
        PetscFunctionBeginUser;void* raw=nullptr;PetscCall(MatShellGetContext(shell,&raw));
        auto& c=*static_cast<PetscRightComposition*>(raw);
        PetscCheck(x!=y,PetscObjectComm((PetscObject)shell),PETSC_ERR_ARG_WRONG,"Aliased composition vectors");
        if(transpose){
            PetscCall(MatMultTranspose(c.a_,x,c.intermediate_.v));
            PetscCall(MatMultTranspose(c.b_,c.intermediate_.v,y));
        }else{
            PetscCall(MatMult(c.b_,x,c.intermediate_.v));
            PetscCall(MatMult(c.a_,c.intermediate_.v,y));
        }
        PetscFunctionReturn(0);
    }
    static PetscErrorCode forward(Mat m,Vec x,Vec y){return apply(m,x,y,false);}
    static PetscErrorCode transpose(Mat m,Vec x,Vec y){return apply(m,x,y,true);}
public:
    PetscRightComposition()=default;
    PetscRightComposition(const PetscRightComposition&)=delete;
    PetscRightComposition& operator=(const PetscRightComposition&)=delete;
    ~PetscRightComposition(){if(shell_)MatDestroy(&shell_);}
    Mat get()const noexcept{return shell_;}
    PetscErrorCode initialize(Mat A,Mat B){
        using namespace spatial_detail;
        PetscFunctionBeginUser;
        PetscCheck(A&&B,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing composition operator");
        auto comm=PetscObjectComm((PetscObject)A);
        PetscCheck(!shell_&&!intermediate_.v,comm,PETSC_ERR_ARG_WRONGSTATE,"Composition already initialized");
        VecWork domain,range,mid;
        PetscCall(MatCreateVecs(A,&intermediate_.v,&range.v));
        PetscCall(MatCreateVecs(B,&domain.v,&mid.v));
        PetscCall(same_layout(intermediate_.v,mid.v));
        PetscInt n,m,np,mp;PetscCall(VecGetSize(domain.v,&n));PetscCall(VecGetSize(range.v,&m));
        PetscCall(VecGetLocalSize(domain.v,&np));PetscCall(VecGetLocalSize(range.v,&mp));
        PetscCheck(n>0&&m>0,comm,PETSC_ERR_ARG_SIZ,"Empty composition");
        a_=A;b_=B;
        PetscCall(MatCreateShell(comm,mp,np,m,n,this,&shell_));
        PetscCall(MatShellSetOperation(shell_,MATOP_MULT,(void(*)(void))forward));
        PetscCall(MatShellSetOperation(shell_,MATOP_MULT_TRANSPOSE,(void(*)(void))transpose));
        PetscFunctionReturn(0);
    }
};

// For a nonnegative sparse incidence matrix N, define the vertex-sharing
// graph A=N^T N, L=diag(A*1)-A, Q=alpha I+beta L.
// Self loops cancel; alpha>0 makes Q SPD even on disconnected graphs.
// This is a graph regularizer, not a mesh-consistent FE stiffness matrix.
// Caller owns an assembled real AIJ incidence matrix with finite
// nonnegative entries. The sparse product is assembled; high-degree
// incidence may introduce fill, so this is not a bounded-memory guarantee.
inline PetscErrorCode create_incidence_graph_prior(Mat N,PetscReal alpha,PetscReal beta,Mat* output){
    using namespace spatial_detail;
    PetscFunctionBeginUser;
    PetscCheck(N&&output,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing graph prior argument");
    auto comm=PetscObjectComm((PetscObject)N);
    PetscCheck(!*output&&std::isfinite(alpha)&&alpha>0&&std::isfinite(beta)&&beta>=0,
        comm,PETSC_ERR_ARG_WRONG,"Invalid graph prior weights/output");
    VecWork p;PetscCall(MatCreateVecs(N,&p.v,nullptr));
    PetscInt n;PetscCall(VecGetSize(p.v,&n));PetscCheck(n>0,comm,PETSC_ERR_ARG_SIZ,"Empty graph controls");
    MatWork q;PetscCall(MatTransposeMatMult(N,N,MAT_INITIAL_MATRIX,PETSC_DEFAULT,&q.v));
    VecWork degree;PetscCall(VecDuplicate(p.v,&degree.v));PetscCall(MatGetRowSum(q.v,degree.v));
    PetscCall(VecScale(degree.v,beta));PetscCall(VecShift(degree.v,alpha));
    PetscCall(MatScale(q.v,-beta));PetscCall(MatSetOption(q.v,MAT_NEW_NONZERO_ALLOCATION_ERR,PETSC_FALSE));
    PetscCall(MatDiagonalSet(q.v,degree.v,ADD_VALUES));
    PetscCall(MatAssemblyBegin(q.v,MAT_FINAL_ASSEMBLY));PetscCall(MatAssemblyEnd(q.v,MAT_FINAL_ASSEMBLY));
    PetscCall(MatSetOption(q.v,MAT_SYMMETRIC,PETSC_TRUE));
    *output=q.v;q.v=nullptr;PetscFunctionReturn(0);
}

// Fixed quadratic prior in the optimizer's declared coordinates.
// Q must be a fixed real SPD precision; mean and Q borrowed. Adds
// .5*(x-mean)^T Q (x-mean), Q*(x-mean), and Q*d to the caller's data terms.
// A positive diagonal inverse is available as a fixed Newton-CG PC.
class PetscQuadraticPrior {
    Mat q_=nullptr;Vec mean_=nullptr;
    spatial_detail::VecWork delta_,work_,inverse_diagonal_;
public:
    PetscQuadraticPrior()=default;
    PetscQuadraticPrior(const PetscQuadraticPrior&)=delete;
    PetscQuadraticPrior& operator=(const PetscQuadraticPrior&)=delete;
    PetscErrorCode initialize(Mat Q,Vec mean){
        using namespace spatial_detail;
        PetscFunctionBeginUser;
        PetscCheck(Q&&mean,PETSC_COMM_SELF,PETSC_ERR_ARG_NULL,"Missing quadratic prior");
        auto comm=PetscObjectComm((PetscObject)mean);
        PetscCheck(!q_&&!delta_.v,comm,PETSC_ERR_ARG_WRONGSTATE,"Prior already initialized");
        PetscCall(square_on(Q,mean));PetscReal finite;PetscCall(VecNorm(mean,NORM_INFINITY,&finite));
        PetscCheck(std::isfinite(finite),comm,PETSC_ERR_FP,"Nonfinite prior mean");
        PetscCall(VecDuplicate(mean,&delta_.v));PetscCall(VecDuplicate(mean,&work_.v));
        PetscCall(VecDuplicate(mean,&inverse_diagonal_.v));PetscCall(MatGetDiagonal(Q,inverse_diagonal_.v));
        PetscReal mn,mx;PetscCall(VecMin(inverse_diagonal_.v,nullptr,&mn));PetscCall(VecNorm(inverse_diagonal_.v,NORM_INFINITY,&mx));
        PetscCheck(mn>0&&std::isfinite(mx)&&std::isfinite(1./mn),comm,PETSC_ERR_ARG_WRONG,"Invalid prior diagonal");
        PetscCall(VecReciprocal(inverse_diagonal_.v));q_=Q;mean_=mean;
        PetscFunctionReturn(0);
    }
    PetscErrorCode add_value_gradient(Vec x,PetscReal* value,Vec gradient=nullptr){
        PetscFunctionBeginUser;
        PetscCheck(q_&&x&&value&&(!gradient||(gradient!=x&&gradient!=mean_)),
            PETSC_COMM_SELF,PETSC_ERR_ARG_WRONG,"Invalid prior value/gradient arguments");
        auto comm=PetscObjectComm((PetscObject)mean_);
        PetscCall(spatial_detail::same_layout(mean_,x));
        if(gradient)PetscCall(spatial_detail::same_layout(mean_,gradient));
        PetscCall(VecWAXPY(delta_.v,-1.,mean_,x));PetscCall(MatMult(q_,delta_.v,work_.v));
        PetscScalar v;PetscCall(VecDot(delta_.v,work_.v,&v));
        PetscCheck(std::isfinite(v)&&v>=0.&&std::isfinite(*value+.5*v),comm,PETSC_ERR_FP,"Invalid quadratic prior energy");
        if(gradient)PetscCall(VecAXPY(gradient,1.,work_.v));
        *value+=.5*v;PetscFunctionReturn(0);
    }
    PetscErrorCode add_action(Vec direction,Vec output){
        PetscFunctionBeginUser;
        PetscCheck(q_&&direction&&output&&direction!=output&&output!=mean_,PETSC_COMM_SELF,PETSC_ERR_ARG_WRONG,"Invalid prior action arguments");
        PetscCall(spatial_detail::same_layout(mean_,direction));PetscCall(spatial_detail::same_layout(mean_,output));
        PetscCall(MatMult(q_,direction,work_.v));PetscCall(VecAXPY(output,1.,work_.v));PetscFunctionReturn(0);
    }
    PetscErrorCode diagonal_inverse(Vec x,Vec y)const{
        PetscFunctionBeginUser;
        PetscCheck(q_&&x&&y&&y!=mean_,PETSC_COMM_SELF,PETSC_ERR_ARG_WRONG,"Invalid prior inverse arguments");
        PetscCall(spatial_detail::same_layout(mean_,x));PetscCall(spatial_detail::same_layout(mean_,y));
        PetscCall(VecPointwiseMult(y,x,inverse_diagonal_.v));PetscFunctionReturn(0);
    }
};
} // namespace eonopt
#endif
