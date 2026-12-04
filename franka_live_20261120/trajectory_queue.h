#pragma once
#include <array>
#include <atomic>
#include <cmath>
#include <algorithm>

struct QueuePoint { double source=0,shoulder=0,elbow=0; };
class PointRing {
  static constexpr unsigned capacity=32768;
  std::array<QueuePoint,capacity> points{};
  std::atomic<unsigned> read_index{0},write_index{0};
 public:
  bool push(const QueuePoint& p){
    auto w=write_index.load(std::memory_order_relaxed);auto next=(w+1)%capacity;
    if(next==read_index.load(std::memory_order_acquire))return false;
    points[w]=p;write_index.store(next,std::memory_order_release);return true;
  }
  bool peek(unsigned offset,QueuePoint& p)const{
    auto r=read_index.load(std::memory_order_relaxed),w=write_index.load(std::memory_order_acquire);
    unsigned count=(w+capacity-r)%capacity;if(offset>=count)return false;
    p=points[(r+offset)%capacity];return true;
  }
  bool pop(QueuePoint& p){
    if(!peek(0,p))return false;
    read_index.store((read_index.load(std::memory_order_relaxed)+1)%capacity,std::memory_order_release);return true;
  }
  unsigned size()const{
    auto w=write_index.load(std::memory_order_acquire),r=read_index.load(std::memory_order_acquire);
    return (w+capacity-r)%capacity;
  }
};

// Elastic playback clock: no source knots are dropped. A reversal is mandatory
// only when future samples confirm a >=5deg return before a new extreme.
// This prevents small noise reversals from becoming precision stop points.
// No allocation/network/locks on the realtime consumer path.
class QueuePlayer {
  PointRing& ring;QueuePoint current;bool initialized=false;
  std::array<int,2> previous_direction{{0,0}};
  static int sign(double x){return x>1e-8?1:(x< -1e-8?-1:0);}
  static std::array<double,2> values(const QueuePoint& p){return {{p.shoulder,p.elbow}};}
 public:
  std::array<double,2> goal{{0,0}};double playhead=0;bool drained=false;
  explicit QueuePlayer(PointRing& q):ring(q){}
  std::array<double,2> step(const std::array<double,2>& actual,double dt,bool sealed){
    if(!initialized){if(!ring.pop(current))return goal;initialized=true;goal=values(current);playhead=current.source;}
    QueuePoint next,after;
    if(!ring.peek(0,next)){
      drained=sealed&&std::max(std::abs(goal[0]-actual[0]),std::abs(goal[1]-actual[1]))<=.05;
      return goal;
    }
    const bool lookahead=ring.peek(1,after);
    if(!lookahead&&!sealed)return goal; // Need one future knot to preserve a turn.
    auto a=values(current),b=values(next);
    if(playhead>=next.source-1e-9){
      bool reversal=false;
      for(unsigned j=0;j<2;++j){
        int incoming=sign(b[j]-a[j]);if(incoming==0)incoming=previous_direction[j];
        int outgoing=lookahead?sign(values(after)[j]-b[j]):0;
        if(incoming!=0&&outgoing!=0&&incoming!=outgoing){
          for(unsigned k=1;k<128;++k){
            QueuePoint future;if(!ring.peek(k,future))break;
            const double excursion=(values(future)[j]-b[j])*incoming;
            if(excursion>1e-8)break; // New extreme: this was a noise wiggle.
            if(excursion<=-5.){reversal=true;break;}
          }
        }
      }
      const double error=std::max(std::abs(b[0]-actual[0]),std::abs(b[1]-actual[1]));
      const double allowed=(!lookahead&&sealed)?.05:(reversal?.5:5.);
      goal=b;
      if(error>allowed)return goal;
      for(unsigned j=0;j<2;++j){int d=sign(b[j]-a[j]);if(d)previous_direction[j]=d;}
      ring.pop(current);playhead=current.source;
      return goal;
    }
    const double error=std::max(std::abs(goal[0]-actual[0]),std::abs(goal[1]-actual[1]));
    // Catch up through already-buffered timing/holds, never by raising joint
    // velocity. Every knot and confirmed major turn is still consumed in order.
    QueuePoint tail;double speed=1.;const auto count=ring.size();
    if(count&&ring.peek(count-1,tail)&&tail.source-playhead>.5)speed=4.;
    if(error<=5.)playhead=std::min(next.source,playhead+dt*speed);
    const double span=next.source-current.source;
    const double f=span>0?std::max(0.,std::min(1.,(playhead-current.source)/span)):1.;
    for(unsigned j=0;j<2;++j)goal[j]=a[j]+f*(b[j]-a[j]);
    return goal;
  }
};
