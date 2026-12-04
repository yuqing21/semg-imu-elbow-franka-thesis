// Read-only ethtool ioctls. No setter commands are used.
#include <linux/ethtool.h>
#include <linux/sockios.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cstring>
#include <iostream>
#include <cerrno>
int main(){
  int fd=socket(AF_INET,SOCK_DGRAM,0);if(fd<0)return 2;
  ifreq request{};std::strncpy(request.ifr_name,"eno1",IFNAMSIZ-1);
  ethtool_drvinfo driver{};driver.cmd=ETHTOOL_GDRVINFO;request.ifr_data=reinterpret_cast<char*>(&driver);
  if(ioctl(fd,SIOCETHTOOL,&request)==0)std::cout<<"driver="<<driver.driver<<" version="<<driver.version<<'\n';
  else std::cout<<"driver query: "<<std::strerror(errno)<<'\n';
  ethtool_coalesce c{};c.cmd=ETHTOOL_GCOALESCE;request.ifr_data=reinterpret_cast<char*>(&c);
  if(ioctl(fd,SIOCETHTOOL,&request)==0)std::cout<<"rx_usecs="<<c.rx_coalesce_usecs<<" tx_usecs="<<c.tx_coalesce_usecs<<" adaptive_rx="<<c.use_adaptive_rx_coalesce<<" adaptive_tx="<<c.use_adaptive_tx_coalesce<<'\n';
  else std::cout<<"coalesce query: "<<std::strerror(errno)<<'\n';
  ethtool_eee e{};e.cmd=ETHTOOL_GEEE;request.ifr_data=reinterpret_cast<char*>(&e);
  if(ioctl(fd,SIOCETHTOOL,&request)==0)std::cout<<"eee_enabled="<<e.eee_enabled<<" eee_active="<<e.eee_active<<" tx_lpi="<<e.tx_lpi_enabled<<" lpi_timer="<<e.tx_lpi_timer<<'\n';
  else std::cout<<"EEE query: "<<std::strerror(errno)<<'\n';
  close(fd);
}
