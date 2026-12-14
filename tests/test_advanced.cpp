#include "eonopt/advanced.hpp"
#include <iostream>
using namespace eonopt;
void check(bool b){if(!b)throw std::runtime_error("advanced test failed");}
void near(double x,double y,double tol=1e-10){check(std::isfinite(x)&&std::abs(x-y)<=tol);}
int main(){
    auto m=summarize({1,2,3,4,5});near(m.mean,3);near(m.variance,2.5);near(m.q50,3);near(m.q05,1.2);
    ParameterSpace s({{"a",0,1},{"b",0,1}});auto x=latin_hypercube(s,50,71);auto f=[](const Vector& p){return 1+2*p[0]-3*p[1]+4*p[0]*p[1]+5*p[1]*p[1];};Vector y;for(auto& a:x)y.push_back(f(a));QuadraticSurrogate q(x,y);for(auto& a:latin_hypercube(s,20,81))near(q(a),f(a));
    check(pareto_front({{1,3},{2,2},{3,1},{2,4},{1,3}})==std::vector<std::size_t>({0,1,2,4}));
    // R(u,p) = [2u0+u1-p0, 3u1-p1], J=u0+2u1+4p0.
    Matrix Rp{{-1,0},{0,-1}};
    auto S=tangent_columns(Rp,[](const Vector& b){return Vector{(b[0]-b[1]/3)/2,b[1]/3};});
    near(S[0][0],.5);near(S[0][1],-1./6);near(S[1][1],1./3);
    auto g=adjoint_gradient(Rp,{1,2},{4,0},[](const Vector& b){return Vector{b[0]/2,(b[1]-b[0]/2)/3};});near(g[0],4.5);near(g[1],.5);for(std::size_t j=0;j<2;++j)near(g[j],(j==0?4:0)+S[0][j]+2*S[1][j]);
    auto t=taylor_test([](const Vector& p){return p[0]*p[0]+3*p[1]*p[1];},{.2,.3},{.4,1.8},{1,-1},{.1,.05,.025});near(t[0].first_order/t[1].first_order,4);near(t[1].first_order/t[2].first_order,4);
    ParameterSpace log({{"x",1,100,Scale::logarithmic}});auto vg=unit_value_gradient(log,[](const Vector& p){return std::make_pair(p[0]*p[0],Vector{2*p[0]});},{.5});near(vg.first,100);near(vg.second[0],200*std::log(100.),1e-8);
    std::cout<<"UQ, held-out quadratic, Pareto, tangent/adjoint, Taylor and scaling PASS\n";
}
