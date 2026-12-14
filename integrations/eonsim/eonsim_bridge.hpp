#pragma once
// Optional bridge: compile only in a consumer linked with EONSim::kernels.
// All quantities are partial derivatives at fixed state, geometry, histories,
// and time-map coefficients. No global constraint/reduced-layout projection.
#include <eonsim/fsi_element.hpp>
#include <eonsim/solid_element.hpp>
#include <eonsim/time_integration.hpp>
#include <cmath>
#include <stdexcept>

namespace eonopt::eonsim_bridge {
using namespace eonsim;
inline Tet4Ale::State<double> inlet_pressure_column(const FsiElementData& data,const Tet4Ale::State<double>& state){
    // Residual uses the outward current traction area, including moving ALE.
    auto current=data.reference;
    for(int a=0;a<4;++a)for(int c=0;c<3;++c)current[a][c]+=state[Tet4Ale::dof(a,Tet4Ale::mesh_offset+c)];
    (void)tet4_geometry(current);
    Tet4Ale::State<double> result{};
    for(const auto& face:data.inlet_faces){
        bool used[4]{};
        for(int a:face){if(a<0||a>=4||used[a])throw std::invalid_argument("invalid inlet face");used[a]=true;}
        int opposite=0;while(used[opposite])++opposite;
        Tri3Topology::Nodal<Point> x{{current[face[0]],current[face[1]],current[face[2]]}};
        const auto surface=triangle_geometry(x,current[opposite]);
        for(int a:face)for(int c=0;c<3;++c)
            result[Tet4Ale::dof(a,c)]+=surface.area*surface.normal[c]/3.;
    }
    return result;
}
inline Tet4Vector::State<double> young_column(const Tet4Geometry& g,const SolidParameters& p,
        const Tet4Vector::State<double>& state,const Tet4Vector::State<double>& old_d){
    if(!(p.young>0)||!std::isfinite(p.young)||!(p.dt>=0)||!(p.displacement_dt>=0)||!std::isfinite(p.dt+p.displacement_dt))
        throw std::invalid_argument("invalid solid parameters");
    // Linear and both neo-Hookean laws have strain energy/stress homogeneous
    // of degree one in Young's modulus at fixed Poisson ratio. Evaluate the
    // exact unit-modulus material contribution, excluding inertia.
    auto x=state;
    if(p.dt>0){const double chain=p.displacement_dt>0?p.displacement_dt:p.dt;
        for(std::size_t i=0;i<x.size();++i)x[i]=old_d[i]+chain*state[i];}
    auto unit=p;unit.young=1;unit.dt=0;unit.displacement_dt=0;
    Tet4Vector::State<double> zero{};
    return solid_element(g,unit,x,zero,zero,false).residual;
}
inline Tet4Vector::State<double> solid_density_column(const Tet4Geometry& g,const SolidParameters& p,
        const Tet4Vector::State<double>& state,const Tet4Vector::State<double>& old_v){
    if(!(p.density>0)||!std::isfinite(p.density)||!(p.dt>=0)||!std::isfinite(p.dt)||!(g.volume>0))
        throw std::invalid_argument("invalid solid mass parameters");
    Tet4Vector::State<double> out{};
    if(p.dt>0)for(int a=0;a<4;++a)for(int b=0;b<4;++b)for(int c=0;c<3;++c)
        out[Tet4Vector::dof(a,c)]+=g.volume*Tet4Topology::mass_weight(a,b)*(state[Tet4Vector::dof(b,c)]-old_v[Tet4Vector::dof(b,c)])/p.dt;
    return out;
}
template<class Layout> inline typename Layout::template State<double> transpose_element_action(
        const typename Layout::template Matrix<double>& a,const typename Layout::template State<double>& w){
    typename Layout::template State<double> out{};
    for(int i=0;i<Layout::dofs;++i)for(int j=0;j<Layout::dofs;++j)out[j]+=a[Layout::matrix(i,j)]*w[i];
    return out;
}
}
