// Read-only state timing probe. No control, unlock, or recovery calls.
#include <franka/robot.h>
#include <franka/control_tools.h>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
int main(int argc,char**argv){
  if(argc!=2&&argc!=3)return 2;
  const double duration=argc==3?std::stod(argv[2]):5.;
  if(!std::isfinite(duration)||duration<=0||duration>120)return 2;
  std::string error;if(!franka::setCurrentThreadToHighestSchedulerPriority(&error)){std::cerr<<error;return 2;}
  franka::Robot robot(argv[1],franka::RealtimeConfig::kEnforce);
  const size_t maximum=static_cast<size_t>(duration*1500)+1000;
  std::vector<double> arrival,source;arrival.reserve(maximum);source.reserve(maximum);
  double first=0,last=0,last_source=0;
  robot.read([&](const franka::RobotState& state){
    double now=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    double t=state.time.toSec();
    if(first==0)first=now;
    else{arrival.push_back(now-last);source.push_back(t-last_source);}
    last=now;last_source=t;return now-first<duration&&arrival.size()<maximum;
  });
  auto report=[](std::vector<double>& v,const char* name){
    std::sort(v.begin(),v.end());if(v.empty())return;
    std::cout<<name<<" samples="<<v.size()<<" median_ms="<<v[v.size()/2]*1000
      <<" p999_ms="<<v[static_cast<size_t>((v.size()-1)*.999)]*1000
      <<" max_ms="<<v.back()*1000<<" gaps_over5ms="<<std::count_if(v.begin(),v.end(),[](double x){return x>.00501;})
      <<" gaps_over10ms="<<std::count_if(v.begin(),v.end(),[](double x){return x>.01001;})<<'\n';
  };
  std::cout<<"READ ONLY: no motion API called\n";report(arrival,"host_arrival");report(source,"robot_state_time");
}
