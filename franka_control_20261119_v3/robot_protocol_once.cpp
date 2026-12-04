#include <franka/robot.h>
#include <iostream>
#include <exception>

// Read-only diagnostic: no control, recovery, or unlocking calls.
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    franka::Robot robot(argv[1], franka::RealtimeConfig::kIgnore);
    std::cout << "robot_server_protocol=" << robot.serverVersion() << std::endl;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
