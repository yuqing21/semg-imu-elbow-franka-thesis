// Standalone software regression; no libfranka linkage or Robot connection.
#include "home_start_anchor.h"
#include <algorithm>
#include <iostream>
using Q=std::array<double,7>;
int main(){try{
  Q approved{{-.0354,.0155,-.1105,-1.4273,-.0734,4.4361,.7238}},measured=approved,desired=approved,z{};
  desired[3]+=.00048;desired[5]+=.00015;
  Q first=home_start_anchor(approved,measured,desired,z,z);
  for(unsigned k=0;k<7;++k)if(first[k]!=desired[k])throw std::runtime_error("First command jumped from desired position");
  if(std::abs(measured[3]-desired[3])/.001/.001<.25)throw std::runtime_error("Regression does not exercise measured/desired mismatch");
  for(int bad=0;bad<4;++bad){Q m=measured,d=desired,v{},a{};
    if(bad==0)d[3]+=.002;
    if(bad==1)m[3]+=.002;
    if(bad==2)v[3]=.001;
    if(bad==3)a[3]=.01;
    bool rejected=false;try{home_start_anchor(approved,m,d,v,a);}catch(const std::runtime_error&){rejected=true;}
    if(!rejected)throw std::runtime_error("Unsafe home start accepted");
  }
  const double pi=3.14159265358979323846,T=29.16,dt=.001;Q end=approved;
  end[3]=-170*pi/180;end[5]=170*pi/180;
  Q last=first,lv{},la{};double mv=0,ma=0,mj=0;
  for(int i=1;i<=29162;++i){const double u=std::min(1.,i*dt/T),b=u*u*u*(10+u*(-15+6*u));Q out;
    for(unsigned k=0;k<7;++k){out[k]=approved[k]+(end[k]-approved[k])*b+(first[k]-approved[k]);
      double v=(out[k]-last[k])/dt,a=(v-lv[k])/dt,j=(a-la[k])/dt;
      mv=std::max(mv,std::abs(v));ma=std::max(ma,std::abs(a));mj=std::max(mj,std::abs(j));last[k]=out[k];lv[k]=v;la[k]=a;
    }
  }
  if(mv>.1||ma>.25||mj>1.)throw std::runtime_error("Home discrete derivatives exceeded caps");
  for(unsigned k=0;k<7;++k)if(std::abs(last[k]-end[k])>.001)throw std::runtime_error("Home endpoint outside verified zero tolerance");
  std::cout<<"HOME START REGRESSION PASSED; no robot connection; vmax="<<mv<<" amax="<<ma<<" jmax="<<mj<<"\n";
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}return 0;}
