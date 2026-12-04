// Offline-only test of the exact controller/player against recorded angle data.
// Rename the included physical entrypoint; this main NEVER calls it or Robot.
#define main physical_entrypoint_not_called
#include "live_follow.cpp"
#undef main
int main(int argc,char** argv){try{
  if(argc!=2)throw std::runtime_error("Offline trace CSV required; no robot connection");
  std::ifstream file(argv[1]);if(!file)throw std::runtime_error("Cannot open trace");
  std::string line;std::getline(file,line);PointRing ring;QueuePoint p;size_t points=0;double first=-1,last=0;
  while(std::getline(file,line)){
    std::replace(line.begin(),line.end(),',',' ');std::istringstream in(line);
    if(!(in>>p.source>>p.shoulder>>p.elbow))throw std::runtime_error("Bad trace row");
    if(first<0)first=p.source;p.source=p.source-first+1.;
    if(p.source<=last)throw std::runtime_error("Source time not increasing");last=p.source;
    if(!ring.push(p))throw std::runtime_error("Trace exceeds capacity");++points;
  }
  if(!points)throw std::runtime_error("Empty trace");
  ring.push({last+.5,0,0});QueuePlayer player(ring);
  Q zero{{0,0,0,-170*pi/180.,0,170*pi/180.,0}},q=zero,v{},a{};
  double maximum_sh=0,maximum_el=0,finish=-1;
  for(int k=0;k<1800000;++k){
    auto g=player.step({{(q[3]-zero[3])*180/pi,(q[5]-zero[5])*180/pi}},.001,true);
    Target t;t.shoulder=g[0];t.elbow=g[1];Q target=mapped(zero,t,90);
    auto out=command(q,v,a,target,!player.drained);
    for(size_t j=0;j<7;++j){double nexta=(out[j]-v[j])/.001;
      if(std::abs(out[j])>vmax+1e-7||std::abs(nexta)>amax+1e-7||std::abs(nexta-a[j])/.001>jmax+1e-5)
        throw std::runtime_error("Trace derivatives exceeded bounds");
      q[j]+=out[j]*.001;v[j]=out[j];a[j]=nexta;}check(q);
    maximum_sh=std::max(maximum_sh,(q[3]-zero[3])*180/pi);
    maximum_el=std::max(maximum_el,(q[5]-zero[5])*180/pi);
    if(player.drained){finish=k*.001;break;}
  }
  if(finish<0)throw std::runtime_error("Trace failed to finish");
  std::cout<<"{\"offline_only\":true,\"points\":"<<points<<",\"source_duration_s\":"<<last-1
           <<",\"execution_s\":"<<finish<<",\"extra_s\":"<<finish-(last-1)
           <<",\"shoulder_peak_deg\":"<<maximum_sh<<",\"elbow_peak_deg\":"<<maximum_el<<"}"<<std::endl;
  return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
