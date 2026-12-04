// Explicitly authorized stationary physical closed-loop acceptance test.
// Default invocation does not connect to the robot. No home/trajectory/recovery.
#define main physical_entrypoint_not_called
#include "live_follow.cpp"
#undef main
struct PerfTick {double t,period_ms,host_gap_ms,compute_us,success,drift;};
int main(int argc,char** argv){
  if(argc!=5||std::string(argv[1])!="--execute"||std::string(argv[4])!="I_CONFIRM_STATIONARY_TEST"){
    std::cout<<"NO ROBOT CONNECTION. Explicit stationary180s acceptance test only.\n";return 0;}
  std::vector<PerfTick> data(182000);size_t count=0;double elapsed=0,last=0,max_period=0,max_compute=0;
  std::string failure;std::ofstream file;
  try{
    if(std::ifstream(argv[3]).good())throw std::runtime_error("Refuse existing benchmark log");
    file.open(argv[3]);if(!file)throw std::runtime_error("Cannot open benchmark log");
    if(mlockall(MCL_CURRENT|MCL_FUTURE)!=0)throw std::runtime_error("Memory lock failed; no robot connection");
    franka::Robot robot(argv[2],franka::RealtimeConfig::kEnforce);
    const auto initial=robot.readOnce();check(initial.q);
    if(initial.current_errors||initial.last_motion_errors)throw std::runtime_error("Robot error; no automatic recovery");
    for(double velocity:initial.dq)if(std::abs(velocity)>.005)throw std::runtime_error("Robot not stationary");
    const Q anchor=initial.q_d;CycleHealth health;bool first=true;double stable=0;
    std::signal(SIGINT,on_signal);std::signal(SIGTERM,on_signal);
    try{
      robot.control([&](const franka::RobotState& state,franka::Duration period)->franka::JointVelocities{
        const double entry=now(),host_gap=last>0?(entry-last)*1000:0;last=entry;
        if(first){first=false;return franka::JointVelocities(Q{});}
        const double dt=period.toSec();elapsed+=dt;
        const bool cycle_ok=health.accept(dt,elapsed);max_period=health.maximum*1000;
        Q out=command(state.q_d,state.dq_d,state.ddq_d,anchor,false);double drift=0;
        for(size_t j=0;j<7;++j){drift=std::max(drift,std::abs(state.q[j]-anchor[j]));
          if(std::abs(state.q[j]-state.q_d[j])>.05)throw std::runtime_error("Tracking error");}
        check(state.q);if(drift>.005)throw std::runtime_error("Stationary pose drift exceeded0.005rad");
        const double compute=(now()-entry)*1e6;max_compute=std::max(max_compute,compute);
        if(count<data.size())data[count++]={elapsed,dt*1000,host_gap,compute,state.control_command_success_rate,drift};
        if(!cycle_ok)throw std::runtime_error("Stationary test excessive cycle jitter");
        bool stopped=true;for(size_t j=0;j<7;++j)stopped=stopped&&std::abs(out[j])<1e-5&&std::abs(state.ddq_d[j])<1e-3;
        stable=(elapsed>=180||signal_stop)&&stopped?stable+dt:0.;
        if(stable>.1)return franka::MotionFinished(franka::JointVelocities(Q{}));
        return franka::JointVelocities(out);
      },franka::ControllerMode::kJointImpedance,false,franka::kMaxCutoffFrequency);
    }catch(const std::exception& e){failure=e.what();}
  }catch(const std::exception& e){failure=e.what();}
  if(file){file<<"elapsed_s,period_ms,host_gap_ms,compute_us,success_rate,pose_drift_rad\n";file.precision(12);
    for(size_t i=0;i<count;++i){const auto& p=data[i];file<<p.t<<','<<p.period_ms<<','<<p.host_gap_ms<<','<<p.compute_us<<','<<p.success<<','<<p.drift<<'\n';}file.close();}
  bool passed=failure.empty()&&elapsed>=180&&!signal_stop;
  std::cout<<"STATIONARY_TEST "<<(passed?"PASSED":"STOPPED/FAILED")<<" elapsed="<<elapsed<<" max_period_ms="<<max_period
           <<" max_compute_us="<<max_compute<<" reason="<<failure<<std::endl;
  return passed?0:1;
}
