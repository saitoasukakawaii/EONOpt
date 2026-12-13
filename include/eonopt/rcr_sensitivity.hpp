#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
namespace eonopt {
// RCR stage elimination at a fixed accepted reference and stage time.
// Input columns: proximal R, distal R, C, evaluated distal pressure,
// capacitor reference, outlet pressure, effective dt. Row order:
// Q, capacitor pressure, capacitor time derivative.
struct RcrStageDerivatives {
    std::array<double,3> value{};
    std::array<std::array<double,7>,3> jacobian{};
};
inline RcrStageDerivatives rcr_stage_derivatives(double proximal,double distal,double compliance,
        double pd,double reference,double outlet,double dt){
    for(double x:{proximal,distal,compliance,pd,reference,outlet,dt})if(!std::isfinite(x))throw std::invalid_argument("nonfinite RCR input");
    if(proximal<0||distal<=0||compliance<=0||dt<=0)throw std::invalid_argument("invalid RCR parameters");
    const long double rp=proximal,rd=distal,c=compliance,h=dt,d=pd,ref=reference,p=outlet;
    const long double den=rd*c+h,a=h/den,zc=rd*a,z=rp+zc;
    const long double offset=(1-a)*ref+a*d,q=(p-offset)/z,pc=offset+zc*q,rate=(d-ref+rd*q)/den;
    RcrStageDerivatives out;out.value={double(q),double(pc),double(rate)};
    for(int j=0;j<7;++j){
        const long double drp=j==0,drd=j==1,dc=j==2,dpd=j==3,dref=j==4,dp=j==5,dh=j==6;
        const long double dden=c*drd+rd*dc+dh,da=(dh-a*dden)/den,dzc=a*drd+rd*da;
        const long double doffset=(1-a)*dref+a*dpd+(d-ref)*da;
        const long double dq=(dp-doffset-q*(drp+dzc))/z;
        out.jacobian[0][j]=double(dq);
        out.jacobian[1][j]=double(doffset+dzc*q+zc*dq);
        out.jacobian[2][j]=double((dpd-dref+drd*q+rd*dq-rate*dden)/den);
    }
    for(double v:out.value)if(!std::isfinite(v))throw std::runtime_error("nonfinite RCR value");
    for(const auto& row:out.jacobian)for(double v:row)if(!std::isfinite(v))throw std::runtime_error("nonfinite RCR derivative");
    return out;
}
}
