#pragma once
#include <array>
#include <cmath>
#include <stdexcept>

// The first command must continue q_d, not jump to the measured q. Even a
// sub-milliradian tracking error can become a large acceleration at1kHz.
inline std::array<double,7> home_start_anchor(
    const std::array<double,7>& approved,const std::array<double,7>& measured,
    const std::array<double,7>& desired,const std::array<double,7>& velocity,
    const std::array<double,7>& acceleration) {
  for(unsigned k=0;k<7;++k) {
    if(!std::isfinite(measured[k])||!std::isfinite(desired[k])||
       !std::isfinite(velocity[k])||!std::isfinite(acceleration[k])||
       std::abs(measured[k]-approved[k])>.001||
       std::abs(desired[k]-approved[k])>.001)
      throw std::runtime_error("Home start differs from approved anchor; regenerate plan");
    if(std::abs(velocity[k])>1e-5||std::abs(acceleration[k])>1e-3)
      throw std::runtime_error("Home desired motion not stationary; no automatic recovery");
  }
  return desired;
}
