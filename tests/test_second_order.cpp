#include "eonopt/history.hpp"
#include <iostream>
using namespace eonopt;
namespace {
Vector solve3(Matrix a,Vector b,bool transpose=false){
    if(transpose)for(int i=0;i<3;++i)for(int j=0;j<i;++j)std::swap(a[i][j],a[j][i]);
    for(int k=0;k<3;++k){int p=k;for(int i=k+1;i<3;++i)if(std::abs(a[i][k])>std::abs(a[p][k]))p=i;
        ensure(std::abs(a[p][k])>1e-14,"singular oscillator tangent");std::swap(a[k],a[p]);std::swap(b[k],b[p]);
        for(int i=k+1;i<3;++i){double q=a[i][k]/a[k][k];for(int j=k;j<3;++j)a[i][j]-=q*a[k][j];b[i]-=q*b[k];}}
    for(int i=2;i>=0;--i){for(int j=i+1;j<3;++j)b[i]-=a[i][j]*b[j];b[i]/=a[i][i];}return b;
}
struct Trajectory{double objective;HistoryInitial initial;std::vector<HistoryStep> steps;};
Trajectory simulate(const Vector& p){
    const double rho=.4,am=(2-rho)/(1+rho),af=1/(1+rho),gamma=.5+am-af,beta=.25*(1+am-af)*(1+am-af),m=1.3,c=.2,k=p[0],load=p[1];
    double time=0;Vector u{.12,.03,(-c*.03-k*.12)/m};
    Trajectory result{.1*dot(u,u),{{{0,0},{0,0},{-.12/m,0}},{.2*u[0],.2*u[1],.2*u[2]},{0,0}},{}};
    for(int n=1;n<=10;++n){double h=n%2?.06:.09,shape=std::sin(.7*(time+af*h));auto old=u;
        // Independent Newmark predictor/corrector state update.
        double d0=old[0]+h*old[1]+h*h*(.5-beta)*old[2],v0=old[1]+h*(1-gamma)*old[2];
        double next_a=(load*shape-m*(1-am)*old[2]-c*((1-af)*old[1]+af*v0)-k*((1-af)*old[0]+af*d0))/(m*am+c*af*gamma*h+k*af*beta*h*h);
        u={d0+beta*h*h*next_a,v0+gamma*h*next_a,next_a};time+=h;
        Matrix A{{k*af,c*af,m*am},{1,0,-beta*h*h},{0,1,-gamma*h}};
        Matrix B{{k*(1-af),c*(1-af),m*(1-am)},{-1,-h,-h*h*(.5-beta)},{0,-1,-h*(1-gamma)}};
        Matrix Rp{{(1-af)*old[0]+af*u[0],-shape},{0,0},{0,0}};
        double w=n==10?1:h;result.objective+=.5*w*(u[0]*u[0]+.1*u[1]*u[1])+.01*h*dot(p,p);
        result.steps.push_back({{B},Rp,{w*u[0],.1*w*u[1],0},{.02*h*p[0],.02*h*p[1]},
            [A](const Vector& x){return solve3(A,x);},[A](const Vector& x){return solve3(A,x,true);}});
    }return result;
}
}
int main(){
    Vector p{2.4,.8};auto a=simulate(p);auto g=history_adjoint(a.initial,a.steps),t=history_tangent(a.initial,a.steps);
    for(int j=0;j<2;++j){auto plus=p,minus=p;plus[j]+=1e-6;minus[j]-=1e-6;double fd=(simulate(plus).objective-simulate(minus).objective)/2e-6;
        ensure(std::abs(g[j]-t[j])<1e-11&&std::abs(g[j]-fd)<1e-8,"second-order alpha gradient");}
    auto rows=taylor_test([](const Vector& x){return simulate(x).objective;},p,g,{.3,-.2},{.02,.01,.005});
    ensure(rows[0].first_order/rows[1].first_order>3.8&&rows[1].first_order/rows[2].first_order>3.8,"second-order Taylor convergence");
    auto jac=alpha_wall_jacobian(.07,1.1,.65,.95,.5);ensure(jac.size()==5&&jac[0].size()==4,"alpha wall map dimensions");
    std::cout<<"Second-order generalized-alpha augmented displacement/velocity/acceleration adjoint PASS\n";
}
