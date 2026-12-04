// Explicitly armed, local 1kHz velocity follower. Network/file I/O stays off RT.
#include <franka/robot.h>
#include <franka/control_types.h>
#include <franka/rate_limiting.h>
#include <franka/lowpass_filter.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <sys/socket.h>
#include <sys/time.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <sys/mman.h>
#include <pthread.h>
#include <sched.h>
#include "trajectory_queue.h"
#include "increment_filter.h"
#include "cycle_health.h"

using Q=std::array<double,7>;
constexpr double pi=3.14159265358979323846;
constexpr double vmax=.1,amax=.25,jmax=1.,timeout=.5;
constexpr double j6cap=255.*pi/180.;
const Q lower{{-2.7437,-1.7837,-2.9007,-3.0421,-2.8065,.5445,-3.0159}};
const Q upper{{2.7437,1.7837,2.9007,-.1518,2.8065,4.5169,3.0159}};
volatile std::sig_atomic_t signal_stop=0;
void on_signal(int){signal_stop=1;}
double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
double clip(double x,double a,double b){return std::max(a,std::min(b,x));}
void check(const Q& q){
  for(size_t j=0;j<7;++j)if(!std::isfinite(q[j])||q[j]<lower[j]+.03||q[j]>upper[j]-.03)
    throw std::runtime_error("Position outside conservative FR3 bounds and 0.03rad margin");
  if(q[5]>j6cap)throw std::runtime_error("J6 exceeds absolute255deg ceiling");
}
struct Target{double stamp=0,age=999,shoulder=0,elbow=0;bool valid=false;};
struct Shared{
  std::atomic<unsigned long> generation{0};
  std::atomic<double> stamp{0},age{999},shoulder{0},elbow{0};
  std::atomic<int> valid{0},state{0};
  std::atomic<double> actual4{0},actual6{0},target4{0},target6{0},feedback_stamp{0};
  double zero4=0,zero6=0;
  double maximum_increment=90.;PointRing queue;
  std::atomic<bool> sealed{false},operator_stop{false},overflow{false};
  std::atomic<double> latest_source{0},playhead{0};
  std::atomic<double> max_cycle_ms{0},success_rate{0};std::atomic<unsigned> recent_cycle_gaps{0};
  std::atomic<double> max_callback_us{0},last_callback_us{0},last_host_gap_ms{0};
  std::atomic<bool> stop{false},bound{false};
  void put(const Target& t){++generation;stamp=t.stamp;age=t.age;shoulder=t.shoulder;elbow=t.elbow;valid=t.valid;++generation;}
  Target get(const Target& fallback=Target{}){
    for(int attempt=0;attempt<3;++attempt){auto a=generation.load();if(a%2)continue;
      Target t{stamp.load(),age.load(),shoulder.load(),elbow.load(),valid.load()!=0};
      if(a==generation.load())return t;}
    return fallback;
  }
  void heartbeat(Target t){const auto previous=get();t.shoulder=previous.shoulder;t.elbow=previous.elbow;put(t);}
};
const char* state_name(int s){
  switch(s){case 0:return "starting";case 1:return "holding_zero_waiting_windows";
    case 2:return "following";case 3:return "braking_latched";case 4:return "finished";
    case 6:return "waiting_human_neutral";case 7:return "confirming_neutral_1s";
    case 8:return "finishing_buffer";case 9:return "completed_path";
    case 10:return "settling_completed_path";default:return "fault";}
}
void receiver(Shared& shared,const std::string& status_file){
  cpu_set_t housekeeping;CPU_ZERO(&housekeeping);CPU_SET(3,&housekeeping);
  if(pthread_setaffinity_np(pthread_self(),sizeof(housekeeping),&housekeeping)!=0){shared.stop=true;return;}
  int fd=socket(AF_INET,SOCK_DGRAM,0);
  if(fd<0){shared.stop=true;return;}
  sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(50161);addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
  timeval wait{0,20000};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&wait,sizeof(wait));
  if(bind(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))!=0){close(fd);shared.stop=true;return;}
  shared.bound=true;char buffer[512];unsigned long last_seq=0;double report=0;IncrementFilter increments;
  while(!shared.stop){
    auto n=recv(fd,buffer,sizeof(buffer)-1,0);
    if(n>0){buffer[n]=0;std::istringstream in(buffer);std::string magic,extra,kind;unsigned long seq=0;int valid=0;Target t;double source=0;
      if((in>>magic>>seq>>t.stamp>>t.age>>t.shoulder>>t.elbow>>valid>>source>>kind)&&!(in>>extra)
         &&magic=="FRANKA_QUEUE_V2"&&seq>last_seq){
        last_seq=seq;double age=now()-t.stamp;
        t.valid=valid==1&&std::isfinite(t.stamp)&&std::isfinite(t.age)&&t.age>=0&&t.age<=timeout
          &&std::isfinite(t.shoulder)&&std::isfinite(t.elbow)&&age>=0&&age<.1
          &&t.shoulder>=-10&&t.shoulder<=180&&t.elbow>=-90&&t.elbow<=180;
        if(kind=="STOP"){shared.operator_stop=true;t.valid=false;shared.put(t);}
        else if(kind=="DATA"&&t.valid&&!shared.sealed){
          const double maxel=std::min(shared.maximum_increment,(j6cap-.0011-shared.zero6)*180/pi);
          if(!std::isfinite(source)||source<=shared.latest_source.load())t.valid=false;
          if(t.valid){
            auto filtered=increments.update({{clip(t.shoulder,0,shared.maximum_increment),clip(t.elbow,0,maxel)}});
            if(!shared.queue.push({source,filtered[0],filtered[1]}))shared.overflow=true;
            shared.latest_source=source;
          }
          shared.put(t);
        }else if(kind=="END"&&t.valid){
          if(!shared.sealed&&!shared.queue.push({shared.latest_source.load()+.5,0.,0.}))shared.overflow=true;
          shared.sealed=true;const auto previous=shared.get();t.shoulder=previous.shoulder;t.elbow=previous.elbow;shared.put(t);}
        else if(kind=="HEARTBEAT"&&t.valid&&shared.latest_source.load()>0){shared.heartbeat(t);}
        else{t.valid=false;shared.put(t);}
      }
    }
    if(now()-report>.1){
      const std::string tmp=status_file+".tmp";
      {std::ofstream out(tmp);out.precision(15);out<<"{\"controller_state\":\""<<state_name(shared.state.load())<<"\",\"monotonic_s\":"<<now()
        <<",\"feedback_monotonic_s\":"<<shared.feedback_stamp.load()
        <<",\"actual_j4_rad\":"<<shared.actual4.load()<<",\"actual_j6_rad\":"<<shared.actual6.load()
        <<",\"target_j4_rad\":"<<shared.target4.load()<<",\"target_j6_rad\":"<<shared.target6.load()
        <<",\"zero_j4_rad\":"<<shared.zero4<<",\"zero_j6_rad\":"<<shared.zero6
        <<",\"increment_hysteresis_deg\":1.5,\"increment_zero_band_deg\":1.0,\"network_timeout_ms\":500"
        <<",\"maximum_cycle_ms\":"<<shared.max_cycle_ms.load()<<",\"recent_cycle_gaps\":"<<shared.recent_cycle_gaps.load()
        <<",\"control_command_success_rate\":"<<shared.success_rate.load()
        <<",\"maximum_callback_compute_us\":"<<shared.max_callback_us.load()
        <<",\"last_callback_compute_us\":"<<shared.last_callback_us.load()<<",\"last_callback_wall_gap_ms\":"<<shared.last_host_gap_ms.load()
        <<",\"queue_points\":"<<shared.queue.size()<<",\"terminal_zero_appended\":"<<(shared.sealed?"true":"false")
        <<",\"queue_delay_s\":"<<(shared.playhead>0?std::max(0.,shared.latest_source.load()-shared.playhead.load()):0.)<<"}\n";}
      std::rename(tmp.c_str(),status_file.c_str());report=now();
    }
  }
  close(fd);
}
struct Join{Shared& s;std::thread& t;~Join(){s.stop=true;if(t.joinable())t.join();}};
struct Sample{double t,age,shoulder,elbow;Q measured,position,velocity;int state;double queue_delay;Q target;};
struct StartGate{
  bool following=false,latched=false;double neutral_start=-1,last_packet=-1;int neutral_frames=0;
  int update(double elapsed,const Target& t,double age,bool force_stop){
    const bool fresh=t.valid&&age>=0&&age<=timeout;
    if(force_stop||(following&&!fresh))latched=true;
    if(!following&&!latched){
      if(fresh&&std::abs(t.shoulder)<=5&&std::abs(t.elbow)<=5){
        if(neutral_start<0)neutral_start=elapsed;
        if(t.stamp!=last_packet){++neutral_frames;last_packet=t.stamp;}
        if(elapsed-neutral_start>=1&&neutral_frames>=10)following=true;
      }else{neutral_start=-1;neutral_frames=0;}
    }
    if(latched)return 3;
    if(following)return 2;
    if(fresh)return (std::abs(t.shoulder)<=5&&std::abs(t.elbow)<=5)?7:6;
    return 1;
  }
};
Q command(const Q& q,const Q& last_v,const Q& last_a,const Q& target,bool active){
  auto hi=franka::computeUpperLimitsJointVelocity(q);auto lo=franka::computeLowerLimitsJointVelocity(q);
  // Reserve extrapolation headroom for a bounded10ms callback gap.
  const double work_v=vmax-amax*.010,work_a=amax-jmax*.010;
  Q desired{},acc{},jerk{};acc.fill(work_a);jerk.fill(jmax);
  for(size_t j=0;j<7;++j){hi[j]=std::min(work_v,hi[j]);lo[j]=std::max(-work_v,lo[j]);
    const double goal=(active&&(j==3||j==5))?clip(target[j]-q[j],lo[j],hi[j]):0.;
    // A bounded acceleration demand avoids driving the jerk limiter as a
    // bang-bang velocity relay, particularly during a loss-of-input stop.
    const double demand=clip(4.*(goal-last_v[j]),-work_a,work_a);
    desired[j]=last_v[j]+demand*.001;
  }
  return franka::limitRate(hi,lo,acc,jerk,desired,last_v,last_a);
}
Q mapped(const Q& zero,const Target& t,double maximum){
  Q result=zero;
  result[3]+=clip(t.shoulder,0,maximum)*pi/180.;
  result[5]=std::min(j6cap-.0011,zero[5]+clip(t.elbow,0,maximum)*pi/180.);
  check(result);return result;
}
void self_test(){
  {
    Shared live;live.latest_source=100.;live.put({1.,.01,0.,0.,true});StartGate startup;
    for(int k=0;k<1300;++k){
      if(k%50==0)live.heartbeat({1.+k*.001,.005,0.,0.,true});
      auto t=live.get();startup.update(k*.001,t,.01,false);
    }
    if(!startup.following||!live.get().valid||live.sealed||live.queue.size()!=0)
      throw std::runtime_error("Live heartbeat reset neutral gate or added trajectory points");
  }
  CycleHealth health;
  if(!health.accept(.007,.5)||!health.accept(.001,.501)||health.accept(.011,.6))
    throw std::runtime_error("Bounded cycle handling failed");
  CycleHealth repeated;
  for(int k=0;k<3;++k)if(!repeated.accept(.007,k*.1))throw std::runtime_error("Isolated jitter rejected");
  if(repeated.accept(.007,.4))throw std::runtime_error("Repeated jitter not stopped");
  // The robot extrapolates constant acceleration through missing callbacks.
  // Verify next commands against returned desired velocity/acceleration, not
  // stale local command history, including two isolated7ms gaps.
  {
    Q q{{0,0,0,-170*pi/180.,0,170*pi/180.,0}},v{},a{};Q target=q;
    target[3]+=.5;target[5]+=.5;
    for(int k=0;k<10000;++k){
      if(k==900||k==2600){for(int lost=0;lost<6;++lost){
        for(size_t j=0;j<7;++j){v[j]+=a[j]*.001;q[j]+=v[j]*.001;
          if(std::abs(v[j])>vmax+1e-7)throw std::runtime_error("Extrapolated velocity exceeded demo cap");}check(q);}}
      Q out=command(q,v,a,target,k<8000);
      for(size_t j=0;j<7;++j){double nexta=(out[j]-v[j])/.001;
        if(std::abs(out[j])>vmax+1e-7||std::abs(nexta)>amax+1e-7||std::abs(nexta-a[j])/.001>jmax+1e-5)
          throw std::runtime_error("Jitter extrapolation derivative test failed");
        q[j]+=out[j]*.001;v[j]=out[j];a[j]=nexta;}check(q);
    }
  }
  IncrementFilter filter;
  for(int k=0;k<200;++k){auto g=filter.update({{.7+.2*std::sin(k),1.1+.2*std::sin(k)}});
    if(g[0]!=0||g[1]!=0)throw std::runtime_error("Initial jitter moved target");}
  for(int k=0;k<=900;++k){double value=k*.1;auto g=filter.update({{value,value}});
    if(std::abs(g[0]-value)>1.500001)throw std::runtime_error("Slow increment lost or gain changed");}
  auto back=filter.update({{0.,0.}});
  if(back[0]!=0||back[1]!=0)throw std::runtime_error("Return did not reach zero");
  StartGate gate;Target sample;
  for(int k=0;k<100;++k)if(gate.update(k*.02,sample,999,false)!=1)throw std::runtime_error("Started without Windows data");
  sample.valid=true;sample.shoulder=20;
  for(int k=100;k<200;++k){sample.stamp=k*.02;if(gate.update(k*.02,sample,.05,false)!=6)throw std::runtime_error("Started away from neutral");}
  sample.shoulder=0;
  for(int k=200;k<260;++k){sample.stamp=k*.02;gate.update(k*.02,sample,.05,false);}
  if(!gate.following)throw std::runtime_error("Neutral gate failed");
    if(gate.update(6.,sample,.6,false)!=3)throw std::runtime_error("Timeout did not latch");
  for(int k=300;k<400;++k){sample.stamp=k*.02;if(gate.update(k*.02,sample,.05,false)!=3)throw std::runtime_error("Unexpected auto-rearm");}
  Q q{{0,0,0,-170*pi/180.,0,170*pi/180.,0}},v{},a{};const Q zero=q;
  double maxv=0,maxa=0,maxj=0;
  for(int k=0;k<30000;++k){
    Target t;t.shoulder=(k<12000?90:0);t.elbow=t.shoulder;
    Q target=mapped(zero,t,90);bool active=k<20000;
    Q out=command(q,v,a,target,active);
    for(size_t j=0;j<7;++j){double acceleration=(out[j]-v[j])/.001;
      maxv=std::max(maxv,std::abs(out[j]));maxa=std::max(maxa,std::abs(acceleration));
      maxj=std::max(maxj,std::abs(acceleration-a[j])/.001);
      if(j!=3&&j!=5&&std::abs(out[j])>1e-12)throw std::runtime_error("Fixed joint moved");
      q[j]+=out[j]*.001;a[j]=acceleration;v[j]=out[j];}
    check(q);
  }
  if(maxv>vmax+1e-7||maxa>amax+1e-7||maxj>jmax+1e-5)
    throw std::runtime_error("Derivative self-test failed");
  for(double x:v)if(std::abs(x)>1e-5){std::cerr<<"Brake residual="<<x<<std::endl;throw std::runtime_error("Brake test failed");}
  PointRing points;
  for(int k=0;k<=80;++k){double time=k*.025;double value=time<=1?90*time:90*(2-time);
    auto g=filter.update({{value,std::min(value,(j6cap-.0011-zero[5])*180/pi)}});
    if(!points.push({time,g[0],g[1]}))throw std::runtime_error("Test queue overflow");}
  QueuePlayer player(points);q=zero;v.fill(0);a.fill(0);double peak=0;bool finished=false;
  for(int k=0;k<300000;++k){
    auto g=player.step({{(q[3]-zero[3])*180/pi,(q[5]-zero[5])*180/pi}},.001,true);
    Target target;target.shoulder=g[0];target.elbow=g[1];Q goal=mapped(zero,target,90);
    Q out=command(q,v,a,goal,!player.drained);
    for(size_t j=0;j<7;++j){double acc=(out[j]-v[j])/.001;
      if(std::abs(out[j])>vmax+1e-7||std::abs(acc)>amax+1e-7||std::abs(acc-a[j])/.001>jmax+1e-5)
        throw std::runtime_error("Queue derivative constraint failed");
      q[j]+=out[j]*.001;a[j]=acc;v[j]=out[j];}
    check(q);peak=std::max(peak,(q[3]-zero[3])*180/pi);
    if(player.drained){finished=true;break;}
  }
  if(!finished||peak<89.4||std::abs(q[3]-zero[3])>.001||std::abs(q[5]-zero[5])>.001)
    throw std::runtime_error("Buffered path missed peak or final point");
  std::cout<<"QUEUE SELFTEST PASSED; 2s human path completed in order; shoulder peak_deg="<<peak<<std::endl;
  std::cout<<"SELFTEST PASSED; no robot connection; vmax="<<maxv<<" amax="<<maxa<<" jmax="<<maxj<<std::endl;
}
int network_dry_run(const std::string& status_file,bool single=false){
  // No Robot instance, robot socket, recovery or motion API in this function.
  Shared shared;Q zero{{0,0,0,-170*pi/180.,0,170*pi/180.,0}},q=zero,v{},a{};
  shared.zero4=zero[3];shared.zero6=zero[5];shared.actual4=q[3];shared.actual6=q[5];
  std::thread listener(receiver,std::ref(shared),status_file);Join guard{shared,listener};
  for(int k=0;k<100&&!shared.bound&&!shared.stop;++k)std::this_thread::sleep_for(std::chrono::milliseconds(10));
  if(!shared.bound||shared.stop)throw std::runtime_error("Dry-run local receiver unavailable");
  if(mlockall(MCL_CURRENT|MCL_FUTURE)!=0)throw std::runtime_error("Dry-run memory lock failed");
  std::vector<Sample> prefaulted(60100);prefaulted[0].t=1.;
  StartGate gate;QueuePlayer player(shared.queue);Target coherent;double start=now(),peak=0,elbow_peak=0;
  auto tick=std::chrono::steady_clock::now();shared.state=1;
  while(now()-start<60.){
    tick+=std::chrono::milliseconds(1);std::this_thread::sleep_until(tick);
    auto t=shared.get(coherent);coherent=t;double current=now();
    shared.state=gate.update(current-start,t,current-t.stamp+t.age,shared.operator_stop||shared.overflow||shared.stop);
    if(gate.latched)throw std::runtime_error("Dry-run control protection stopped path");
    Q target=zero;
    if(gate.following){auto g=player.step({{(q[3]-zero[3])*180/pi,(q[5]-zero[5])*180/pi}},.001,shared.sealed);
      Target requested;requested.shoulder=g[0];requested.elbow=g[1];target=mapped(zero,requested,90);
      shared.playhead=player.playhead;if(shared.sealed)shared.state=8;}
    auto out=command(q,v,a,target,gate.following);
    for(size_t j=0;j<7;++j){double acceleration=(out[j]-v[j])/.001;
      if(std::abs(out[j])>vmax+1e-7||std::abs(acceleration)>amax+1e-7||std::abs(acceleration-a[j])/.001>jmax+1e-5)
        throw std::runtime_error("Dry-run derivative bound exceeded");
      q[j]+=out[j]*.001;v[j]=out[j];a[j]=acceleration;}check(q);
    shared.actual4=q[3];shared.actual6=q[5];shared.target4=target[3];shared.target6=target[5];shared.feedback_stamp=current;
    peak=std::max(peak,(q[3]-zero[3])*180/pi);
    elbow_peak=std::max(elbow_peak,(q[5]-zero[5])*180/pi);
    if(player.drained){
      if((single?std::abs(peak)>1e-8:peak<18.5)||elbow_peak<18.5||std::abs(q[3]-zero[3])>.001||std::abs(q[5]-zero[5])>.001)
        throw std::runtime_error("Dry-run peak or zero incomplete");
      shared.state=9;std::this_thread::sleep_for(std::chrono::milliseconds(500));
      std::cout<<"NETWORK_DRY_RUN_COMPLETED; no robot connection; shoulder_peak="<<peak<<" elbow_peak="<<elbow_peak<<" elapsed_s="<<now()-start<<std::endl;
      return 0;
    }
  }
  throw std::runtime_error("Dry-run timed out");
}
int main(int argc,char** argv){
  try{
    if(argc==2&&std::string(argv[1])=="--self-test"){self_test();return 0;}
    if(argc==3&&std::string(argv[1])=="--network-dry-run")return network_dry_run(argv[2]);
    if(argc==3&&std::string(argv[1])=="--network-dry-run-single")return network_dry_run(argv[2],true);
    if(argc!=8||std::string(argv[1])!="--execute"||std::string(argv[5])!="I_CONFIRM_ONSITE_REALTIME_PATH")
      throw std::runtime_error("Usage: --self-test | --execute ROBOT_IP ZERO_RAD_FILE NEW_CSV I_CONFIRM_ONSITE_REALTIME_PATH MAX_SECONDS MAX_INCREMENT_DEG");
    Q zero;std::ifstream ref(argv[3]);for(auto& x:zero)if(!(ref>>x))throw std::runtime_error("Bad zero file");
    std::string trailing;if(ref>>trailing)throw std::runtime_error("Trailing zero data");check(zero);
    double seconds=std::stod(argv[6]),maximum=std::stod(argv[7]);
    if(!std::isfinite(seconds)||seconds<10||seconds>600||!std::isfinite(maximum)||maximum<=0||maximum>90)
      throw std::runtime_error("Session limits invalid");
    {std::ifstream old(argv[4]);if(old.good())throw std::runtime_error("Refuse to overwrite log");}
    std::ofstream file(argv[4]);if(!file)throw std::runtime_error("Cannot create log");
    Shared shared;if(!shared.stamp.is_lock_free()||!shared.generation.is_lock_free())
      throw std::runtime_error("Lock-free atomics required");
    shared.zero4=zero[3];shared.zero6=zero[5];
    shared.maximum_increment=maximum;
    std::thread listener(receiver,std::ref(shared),std::string(argv[4])+".status.json");Join guard{shared,listener};
    for(int i=0;i<100&&!shared.bound&&!shared.stop;++i)std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if(!shared.bound||shared.stop)throw std::runtime_error("Cannot bind local receiver");
    // Prevent demand paging in the subsequent physical realtime loop.
    if(mlockall(MCL_CURRENT|MCL_FUTURE)!=0)throw std::runtime_error("Cannot lock realtime process memory; no control started");
    franka::Robot robot(argv[2],franka::RealtimeConfig::kEnforce);const auto initial=robot.readOnce();check(initial.q);
    if(initial.current_errors||initial.last_motion_errors)throw std::runtime_error("Robot errors; no automatic recovery");
    for(size_t j=0;j<7;++j)if(std::abs(initial.q[j]-zero[j])>.001||std::abs(initial.dq[j])>.005)
      throw std::runtime_error("Must explicitly home and verify all seven joints first");
    const Q anchor=initial.q_d;check(anchor);
    std::vector<Sample> samples(static_cast<size_t>(seconds*100)+100);size_t count=0;
    std::signal(SIGINT,on_signal);std::signal(SIGTERM,on_signal);
    double elapsed=0,next_log=0,stable_stop=0,last_callback_wall=0;
    bool first=true;StartGate gate;QueuePlayer player(shared.queue);bool completed_path=false;
    CycleHealth cycle_health;Target coherent;
    auto flush=[&](){file<<"elapsed_s,network_lease_age_upper_s,latest_human_shoulder_deg,latest_human_elbow_deg,state,queue_delay_s";
      for(auto tag:{"measured","desired","velocity","queue_target"}){for(int j=1;j<=7;++j)file<<','<<tag<<"_j"<<j;}file<<'\n';
      file.precision(12);for(size_t i=0;i<count;++i){auto& s=samples[i];file<<s.t<<','<<s.age<<','<<s.shoulder<<','<<s.elbow<<','<<s.state<<','<<s.queue_delay;
        for(auto& q:{s.measured,s.position,s.velocity,s.target}){for(double x:q)file<<','<<x;}file<<'\n';}file.flush();};
    shared.state=1;std::cout<<"HOLDING ZERO; waiting Windows calibration/start and 1s neutral input"<<std::endl;
    try{
      robot.control([&](const franka::RobotState& state,franka::Duration period)->franka::JointVelocities{
        const double callback_entry=now();
        if(last_callback_wall>0)shared.last_host_gap_ms=(callback_entry-last_callback_wall)*1000;
        last_callback_wall=callback_entry;
        if(first){first=false;return franka::JointVelocities(Q{});}
        const double dt=period.toSec();
        const bool cycle_ok=cycle_health.accept(dt,elapsed);
        shared.max_cycle_ms=cycle_health.maximum*1000;shared.recent_cycle_gaps=cycle_health.gaps;
        shared.success_rate=state.control_command_success_rate;
        if(!cycle_ok)throw std::runtime_error("Excessive cycle jitter; actual_period_ms="+std::to_string(dt*1000)
            +" previous_callback_compute_us="+std::to_string(shared.last_callback_us.load())
            +" host_callback_gap_ms="+std::to_string(shared.last_host_gap_ms.load()));
        elapsed+=dt;const auto t=shared.get(coherent);coherent=t;
        const double current=now();const double age=current-t.stamp+t.age;
        shared.state=gate.update(elapsed,t,age,signal_stop||shared.stop||shared.operator_stop||shared.overflow||elapsed>=seconds);
        if(completed_path)shared.state=10; // Normal final deceleration is not a fault latch.
        Q target=anchor;
        if(gate.following&&!gate.latched){
          auto g=player.step({{(state.q[3]-zero[3])*180/pi,(state.q[5]-zero[5])*180/pi}},dt>.0015?0.:dt,shared.sealed);
          Target queued;queued.shoulder=g[0];queued.elbow=g[1];target=mapped(zero,queued,maximum);
          shared.playhead=player.playhead;
          if(shared.sealed)shared.state=8;
          if(player.drained){completed_path=true;gate.latched=true;shared.state=10;}
        }
        Q out=command(state.q_d,state.dq_d,state.ddq_d,target,gate.following&&!gate.latched);
        Q next=state.q_d;for(size_t j=0;j<7;++j){next[j]+=.001*out[j];
          if(std::abs(state.q[j]-state.q_d[j])>.05)throw std::runtime_error("Tracking deviation exceeded0.05rad");
          if(j!=3&&j!=5&&std::abs(state.q[j]-anchor[j])>.005)throw std::runtime_error("Fixed joint drift exceeded0.005rad");}
        check(state.q);check(next);
        shared.actual4=state.q[3];shared.actual6=state.q[5];shared.target4=target[3];shared.target6=target[5];shared.feedback_stamp=current;
        const double compute_us=(now()-callback_entry)*1e6;shared.last_callback_us=compute_us;
        if(compute_us>shared.max_callback_us.load())shared.max_callback_us=compute_us;
        if(elapsed>=next_log&&count<samples.size()){samples[count++]={elapsed,age,t.shoulder,t.elbow,state.q,state.q_d,out,shared.state.load(),std::max(0.,shared.latest_source.load()-player.playhead),target};next_log+=.01;}
        if(gate.latched){bool stopped=true;for(size_t j=0;j<7;++j)stopped=stopped&&std::abs(out[j])<1e-5&&std::abs(state.ddq_d[j])<1e-3;
          stable_stop=stopped?stable_stop+dt:0.;if(stable_stop>.1)return franka::MotionFinished(franka::JointVelocities(Q{}));}
        return franka::JointVelocities(out);
      },franka::ControllerMode::kJointImpedance,false,franka::kMaxCutoffFrequency);
    }catch(...){shared.state=5;flush();std::this_thread::sleep_for(std::chrono::milliseconds(150));throw;}
    shared.state=completed_path?9:4;flush();
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    std::cout<<(completed_path?"BUFFERED PATH COMPLETED":"STOPPED")<<"; no automatic return, recovery or rearm"<<std::endl;
  }catch(const std::exception& e){std::cerr<<"BLOCKED/STOPPED: "<<e.what()<<std::endl;return 2;}
  return 0;
}
