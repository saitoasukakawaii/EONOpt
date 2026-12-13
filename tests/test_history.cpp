#include "eonopt/history.hpp"
#include <iostream>
using namespace eonopt;
struct Run {double j;HistoryInitial initial;std::vector<HistoryStep> steps;};
Run compute(double p,bool alpha){
    Vector u{.3*p,.1*p};
    Run out{.1*dot(u,u),{{{.3},{.1}},{.2*u[0],.2*u[1]},{0}},{}};
    double old=u[0],hprev=0;
    for(int k=1;k<=9;++k){
        double h=k%2?.07:.09;Vector prev=u;
        Matrix A,B,C;Vector Rp0;
        if(!alpha){
            auto c=bdf_coefficients(h,hprev);
            A={{c.current+1.4,0},{0,1}};
            B={{c.previous,0},{0,-.8}};
            C={{c.older,0},{0,0}};
            u={(p-c.previous*prev[0]-c.older*old)/(c.current+1.4),.8*prev[1]+.1*p};
            Rp0={-1,-.1};old=prev[0];hprev=h;
        }else{
            double rho=.5,am=(3-rho)/(2*(1+rho)),af=1/(1+rho),gamma=.5+am-af;
            auto c=alpha_rate_map(h,am,gamma);
            // augmented (endpoint y, endpoint ydot); force evaluated at stage
            A={{1.4*af,am},{-c.rate_new,1}};
            B={{1.4*(1-af),1-am},{-c.rate_old,-c.rate_history}};
            Rp0={-1,0};
            double b0=p-B[0][0]*prev[0]-B[0][1]*prev[1],b1=-B[1][0]*prev[0]-B[1][1]*prev[1];
            double det=A[0][0]*A[1][1]-A[0][1]*A[1][0];u={(A[1][1]*b0-A[0][1]*b1)/det,(-A[1][0]*b0+A[0][0]*b1)/det};
        }
        auto solve=[A](const Vector& b){double d=A[0][0]*A[1][1]-A[0][1]*A[1][0];return Vector{(A[1][1]*b[0]-A[0][1]*b[1])/d,(-A[1][0]*b[0]+A[0][0]*b[1])/d};};
        auto transpose=[A](const Vector& b){double d=A[0][0]*A[1][1]-A[0][1]*A[1][0];return Vector{(A[1][1]*b[0]-A[1][0]*b[1])/d,(-A[0][1]*b[0]+A[0][0]*b[1])/d};};
        double weight=k==9?1:h;out.j+=.5*weight*dot(u,u)+.01*h*p*p;
        std::vector<Matrix> lags{B};if(!alpha&&k>1)lags.push_back(C);
        out.steps.push_back({lags,{{Rp0[0]},{Rp0[1]}},{weight*u[0],weight*u[1]},{.02*h*p},solve,transpose});
    }return out;
}
int main(){
    for(bool alpha:{false,true}){double p=.71;auto a=compute(p,alpha);auto adj=history_adjoint(a.initial,a.steps),tan=history_tangent(a.initial,a.steps);
        double fd=(compute(p+1e-6,alpha).j-compute(p-1e-6,alpha).j)/2e-6;
        ensure(std::abs(adj[0]-tan[0])<1e-11&&std::abs(adj[0]-fd)<1e-8,"history gradient mismatch");
        auto t=taylor_test([alpha](const Vector& x){return compute(x[0],alpha).j;},{p},adj,{1},{.02,.01,.005});
        ensure(t[0].first_order/t[1].first_order>3.9&&t[1].first_order/t[2].first_order>3.9,"history Taylor residual");
        std::cout<<(alpha?"Generalized-alpha":"Variable BDF2")<<" tangent/adjoint/FD PASS\n";
    }
}
