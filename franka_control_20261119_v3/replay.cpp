// Default: inspect only, no robot connection. No automatic recovery or start-pose move.
#include <franka/robot.h>
#include <franka/control_types.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <csignal>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "home_start_anchor.h"

using Q = std::array<double,7>;
constexpr double kJ6Maximum = 255.0 * 3.14159265358979323846 / 180.0;
volatile std::sig_atomic_t interrupted = 0;
void stop_signal(int) { interrupted = 1; }
struct Point { double t; Q q; };
struct Plan { Q zero,lo,hi,v,a,j; bool home=false; std::vector<Point> points; };
double number(std::istream& in) {
  double x;
  if (!(in >> x) || !std::isfinite(x)) throw std::runtime_error("Invalid/nonfinite plan");
  return x;
}
Q read_q(std::istream& in) { Q q; for (auto& x:q) x=number(in); return q; }
void check_q(const Q& q, const Plan& p) {
  if (!std::isfinite(q[5]) || q[5] > kJ6Maximum)
    throw std::runtime_error("J6 exceeds absolute 255deg application ceiling");
  for (size_t k=0;k<7;++k) if (!std::isfinite(q[k]) || q[k]<p.lo[k] || q[k]>p.hi[k])
    throw std::runtime_error("Target outside validated session envelope; never clipped");
}
Plan load(const std::string& path) {
  std::ifstream in(path); std::string magic; in>>magic;
  if(magic!="FRANKA_POSITIVE_CAPPED_V3" && magic!="FRANKA_HOME_V1") throw std::runtime_error("Wrong plan schema: v3 positive capped replay or explicit home only");
  Plan p; p.home=(magic=="FRANKA_HOME_V1");p.zero=read_q(in);p.lo=read_q(in);p.hi=read_q(in);p.v=read_q(in);p.a=read_q(in);p.j=read_q(in);
  for(size_t k=0;k<7;++k) {
    if(p.lo[k]>=p.hi[k] || p.v[k]<=0 || p.v[k]>.2 || p.a[k]<=0 || p.a[k]>.5 || p.j[k]<=0 || p.j[k]>2)
      throw std::runtime_error("Invalid envelope or replay software ceilings");
  }
  size_t n=0; if(!(in>>n)||n<2||n>50000) throw std::runtime_error("Bad point count");
  if(p.home && n!=2) throw std::runtime_error("Home plan must have exactly two endpoints");
  for(size_t i=0;i<n;++i) {
    Point point{number(in),read_q(in)};check_q(point.q,p);
    if((i==0 && point.t!=0) || (i>0 && point.t<=p.points.back().t)) throw std::runtime_error("Bad timestamps");
    for(size_t k=0;k<7;++k) {
      if(!p.home && k!=3 && k!=5 && std::abs(point.q[k]-p.zero[k])>1e-10) throw std::runtime_error("Only J4/J6 may change during replay");
      if(!p.home && (k==3 || k==5) && (point.q[k]-p.zero[k]<-1e-9 || point.q[k]-p.zero[k]>1.5707963267948966+1e-9))
        throw std::runtime_error("V3 requires POSITIVE J4/J6 increments within 0..90deg");
      if(i==0 && std::abs(point.q[k]-p.zero[k])>1e-10) throw std::runtime_error("First point differs from anchor");
      if(i>0) {
        const auto& before=p.points.back();double dt=point.t-before.t,d=std::abs(point.q[k]-before.q[k]);
        if(1.875*d/dt>p.v[k]+1e-9 || (10/std::sqrt(3.))*d/(dt*dt)>p.a[k]+1e-9 || 60*d/(dt*dt*dt)>p.j[k]+1e-9)
          throw std::runtime_error("Quintic derivative limit exceeded");
      }
    }
    p.points.push_back(point);
  }
  std::string extra;if(in>>extra) throw std::runtime_error("Trailing plan data");
  if(p.points.back().t>300) throw std::runtime_error("Duration exceeds 300s");
  return p;
}
struct Sample { double t; Q measured,commanded,dq; };
int main(int argc,char** argv) {
  try {
    if(argc!=3 && argc!=7) throw std::runtime_error("Usage: replay --inspect PLAN | replay --execute ROBOT_IP PLAN NEW_LOG I_CONFIRM_PHYSICAL_LIMITS_MAPPING_AND_CLEAR_WORKSPACE --confirm-onsite");
    const bool execute=argc==7 && std::string(argv[1])=="--execute" && std::string(argv[6])=="--confirm-onsite";
    if(!execute && !(argc==3 && std::string(argv[1])=="--inspect")) throw std::runtime_error("Explicit mode required");
    const Plan p=load(argv[execute?3:2]);
    std::cout<<"kind="<<(p.home?"HOME_ALL_7_JOINTS":"J4_J6_REPLAY")<<" validated points="<<p.points.size()<<" duration_s="<<p.points.back().t<<"\n";
    if(!execute) {std::cout<<"INSPECT ONLY: no robot connection, no motion\n";return 0;}
    // Reserved acknowledgement argument prevents accidental shortened invocation.
    const std::string acknowledgement=p.home?"I_CONFIRM_HOME_ALL_7_JOINTS_AND_CLEAR_PATH":"I_CONFIRM_PHYSICAL_LIMITS_MAPPING_AND_CLEAR_WORKSPACE";
    if(std::string(argv[5])!=acknowledgement) throw std::runtime_error("Missing mode-specific onsite acknowledgement");
    {std::ifstream existing(argv[4]);if(existing.good()) throw std::runtime_error("Refuse existing log path");}
    std::ofstream output(argv[4]);if(!output) throw std::runtime_error("Cannot open new log");
    output<<"elapsed_s";for(auto field:{"measured","commanded","velocity"})for(int k=1;k<=7;++k)output<<','<<field<<"_j"<<k;output<<'\n';
    franka::Robot robot(argv[2],franka::RealtimeConfig::kEnforce);
    auto initial=robot.readOnce();
    if(initial.current_errors || initial.last_motion_errors) throw std::runtime_error("Robot errors present; no automatic recovery");
    check_q(initial.q,p);
    for(size_t k=0;k<7;++k) {
      if(std::abs(initial.q[k]-p.zero[k])>.001) throw std::runtime_error("Actual pose differs from approved anchor; regenerate plan, never auto-move");
      if(std::abs(initial.dq[k])>.005) throw std::runtime_error("Robot not stationary");
    }
    // Home must start at the controller's desired pose, preserving first-command
    // continuity despite the small measured/desired static tracking difference.
    Q zero=p.home?home_start_anchor(p.zero,initial.q,initial.q_d,initial.dq_d,initial.ddq_d):initial.q; Q offset;
    for(size_t k=0;k<7;++k) offset[k]=zero[k]-p.zero[k];
    for(const auto& point:p.points){Q q=point.q;for(size_t k=0;k<7;++k)q[k]+=offset[k];check_q(q,p);}
    std::vector<Sample> log;log.reserve(static_cast<size_t>(p.points.back().t*100)+100);
    std::signal(SIGINT,stop_signal);std::signal(SIGTERM,stop_signal);
    double elapsed=0,next_log=0;size_t index=0;bool first=true;
    auto flush=[&](){output<<std::setprecision(12);for(const auto& s:log){output<<s.t;for(const auto& q:{s.measured,s.commanded,s.dq})for(double x:q)output<<','<<x;output<<'\n';}output.flush();};
    try {
      robot.control([&](const franka::RobotState& state,franka::Duration period)->franka::JointPositions {
        // On interruption abort the FCI loop; Franka handles its stop. No return-to-zero,
        // automatic error recovery, continued playback, or claimed software smooth-stop.
        if(interrupted) throw std::runtime_error("Operator interrupted: FCI abort, no automatic resume");
        if(first){
          if(p.home){
            zero=home_start_anchor(p.zero,state.q,state.q_d,state.dq_d,state.ddq_d);
            for(size_t k=0;k<7;++k)offset[k]=zero[k]-p.zero[k];
            for(const auto& point:p.points){Q q=point.q;for(size_t k=0;k<7;++k)q[k]+=offset[k];check_q(q,p);}
          }
          first=false;return franka::JointPositions(zero);
        }
        const double dt=period.toSec();
        if(dt<=0 || dt>.005) throw std::runtime_error("Unexpected control-cycle gap: "+std::to_string(dt)+" seconds (limit0.005; not relaxed)");
        elapsed+=dt;
        while(index+1<p.points.size()-1 && elapsed>p.points[index+1].t) ++index;
        const auto& a=p.points[index];const auto& b=p.points[index+1];
        const double u=std::max(0.,std::min(1.,(elapsed-a.t)/(b.t-a.t)));
        const double blend=u*u*u*(10+u*(-15+6*u));Q command;
        for(size_t k=0;k<7;++k){command[k]=a.q[k]+blend*(b.q[k]-a.q[k])+offset[k];if(std::abs(state.q[k]-command[k])>.05)throw std::runtime_error("Measured/commanded deviation exceeds initial replay gate");}
        check_q(command,p);
        if(elapsed>=next_log){log.push_back({elapsed,state.q,command,state.dq});next_log+=.01;}
        if(elapsed>=p.points.back().t)return franka::MotionFinished(franka::JointPositions(command));
        return franka::JointPositions(command);
      });
    } catch(...) {flush();throw;}
    flush();std::cout<<(p.home?"HOME FINISHED":"OFFLINE REPLAY FINISHED")<<"; not realtime sensor control\n";
  } catch(const std::exception& e) {std::cerr<<"BLOCKED/STOPPED: "<<e.what()<<'\n';return 2;}
  return 0;
}
