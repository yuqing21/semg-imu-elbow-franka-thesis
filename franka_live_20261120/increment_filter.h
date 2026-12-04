#pragma once
#include <array>
#include <cmath>

// Hysteresis on absolute offsets from the fixed session zero. Never integrate
// packet-to-packet differences: slow motion accumulates against held output,
// while sub-threshold noise cannot produce a random walk.
class IncrementFilter {
  std::array<double,2> held{{0.,0.}};
 public:
  static constexpr double threshold_deg=1.5;
  std::array<double,2> update(const std::array<double,2>& input){
    for(unsigned j=0;j<2;++j){
      if(input[j]<=1.)held[j]=0.;
      else if(std::abs(input[j]-held[j])>=threshold_deg)held[j]=input[j];
    }
    return held;
  }
};
