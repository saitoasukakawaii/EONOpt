#include "eonsim_bridge.hpp"
#include <algorithm>
#include <iostream>
using namespace eonsim;
using namespace eonopt::eonsim_bridge;
template<class V> double maxerr(const V& a,const V& b){double e=0;for(std::size_t i=0;i<a.size();++i)e=std::max(e,std::abs(a[i]-b[i]));return e;}
template<class V> V difference(const V& a,const V& b,double h){V v{};for(std::size_t i=0;i<v.size();++i)v[i]=(a[i]-b[i])/(2*h);return v;}
template<class V> double inner(const V& a,const V& b){double s=0;for(std::size_t i=0;i<a.size();++i)s+=a[i]*b[i];return s;}
void check(bool x,const char* msg){if(!x)throw std::runtime_error(msg);}
int main(){
    Tet4Topology::Nodal<Point> xyz{{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}};
    FsiElementData data(xyz);data.fluid={1.2,.09,.035,.012,true};data.inlet_faces={{0,2,1},{0,1,3}};data.inlet_pressure=.83;
    Tet4Ale::State<double> x{},v{},w{};
    for(int k=0;k<Tet4Ale::dofs;++k){x[k]=.018*std::sin(k+.4);v[k]=std::cos(k+.2);w[k]=std::sin(k+.1);}
    auto col=inlet_pressure_column(data,x);
    auto plus=data,minus=data;const double eps=1e-5;plus.inlet_pressure+=eps;minus.inlet_pressure-=eps;
    auto fd=difference(fsi_element_residual(plus,x),fsi_element_residual(minus,x),eps);
    check(maxerr(col,fd)<2e-10,"pressure parameter column");
    auto a=fsi_element(data,x);auto av=fsi_element_action(data,x,v);auto atw=transpose_element_action<Tet4Ale>(a.tangent,w);
    check(std::abs(inner(av,w)-inner(v,atw))<1e-10*(1+std::abs(inner(av,w))),"fluid transpose action");
    auto g=tet4_geometry(xyz);Tet4Vector::State<double> s{},d{},oldv{};
    for(int k=0;k<Tet4Vector::dofs;++k){s[k]=.04*std::sin(k+.2);d[k]=.015*std::cos(k+.1);oldv[k]=.02*std::sin(k+.4);}
    for(auto law:{SolidLaw::linear,SolidLaw::neo_hookean,SolidLaw::nhk_m94}){
        SolidParameters p;p.young=117;p.poisson=.28;p.density=1.1;p.dt=.035;p.displacement_dt=.029;p.law=law;
        auto ec=young_column(g,p,s,d),dc=solid_density_column(g,p,s,oldv);auto pp=p,pm=p;
        pp.young+=eps;pm.young-=eps;
        check(maxerr(ec,difference(solid_element(g,pp,s,d,oldv,false).residual,solid_element(g,pm,s,d,oldv,false).residual,eps))<3e-9,"Young modulus column");
        pp=p;pm=p;pp.density+=eps;pm.density-=eps;
        check(maxerr(dc,difference(solid_element(g,pp,s,d,oldv,false).residual,solid_element(g,pm,s,d,oldv,false).residual,eps))<3e-9,"solid density column");
    }
    std::cout<<"Actual EONSim Tet4 kernels: pressure, Young and density partials; state transpose dot test PASS\n";
}
