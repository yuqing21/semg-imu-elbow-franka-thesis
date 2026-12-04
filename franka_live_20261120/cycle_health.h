#pragma once
#include <cmath>
struct CycleHealth {
  double start=0.;unsigned gaps=0;double maximum=0.;
  bool accept(double dt,double elapsed){
    if(!std::isfinite(dt)||dt<.0005)return false;
    maximum=dt>maximum?dt:maximum;
    if(dt>.01001)return false;
    if(elapsed-start>=1.){start=elapsed;gaps=0;}
    if(dt>.0015)++gaps;
    return gaps<=3;
  }
};
