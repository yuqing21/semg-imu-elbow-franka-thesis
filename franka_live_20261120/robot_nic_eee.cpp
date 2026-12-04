// Fixed-interface, reversible EEE setting. No robot API or motion calls.
#include <linux/ethtool.h>
#include <linux/sockios.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>
#include <dirent.h>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
bool controller_running(){
  DIR* d=opendir("/proc");if(!d)throw std::runtime_error("Cannot inspect processes");
  while(auto* e=readdir(d)){
    if(e->d_name[0]<'0'||e->d_name[0]>'9')continue;
    std::ifstream f(std::string("/proc/")+e->d_name+"/comm");std::string name;std::getline(f,name);
    if(name=="live_follow"||name=="franka_offline_"){closedir(d);return true;}
  }
  closedir(d);return false;
}
int main(int argc,char** argv){try{
  char host[256]{};gethostname(host,sizeof(host)-1);
  if(std::string(host).find("herbert")!=0)throw std::runtime_error("Herbert only");
  std::string action=argc>1?argv[1]:"--check";
  if(action!="--check"&&action!="--disable"&&action!="--restore")throw std::runtime_error("Use --check | --disable | --restore BACKUP");
  if((action=="--restore"&&argc!=3)||(action!="--restore"&&argc>2))throw std::runtime_error("Unexpected arguments");
  if(action!="--check"&&(geteuid()!=0||controller_running()))throw std::runtime_error("Requires local sudo and stopped controllers");
  int fd=socket(AF_INET,SOCK_DGRAM,0);if(fd<0)throw std::runtime_error("Cannot open ioctl socket");
  ifreq r{};std::strncpy(r.ifr_name,"eno1",IFNAMSIZ-1);
  ethtool_eee e{};e.cmd=ETHTOOL_GEEE;r.ifr_data=reinterpret_cast<char*>(&e);
  if(ioctl(fd,SIOCETHTOOL,&r)!=0)throw std::runtime_error("Cannot read eno1 EEE");
  if(action=="--disable"){
    std::time_t t=std::time(nullptr);char stamp[40];std::strftime(stamp,sizeof(stamp),"%Y%m%d_%H%M%SZ",std::gmtime(&t));
    std::string path=std::string("/opt/semg-fr3/franka_live_20261120/logs/eno1_eee_")+stamp+".txt";
    if(std::ifstream(path).good())throw std::runtime_error("Refuse existing backup");
    std::ofstream backup(path);if(!backup)throw std::runtime_error("Cannot create backup");
    backup<<e.eee_enabled<<' '<<e.tx_lpi_enabled<<' '<<e.advertised<<' '<<e.tx_lpi_timer<<'\n';backup.close();
    std::cout<<"Backup: "<<path<<std::endl;
    e.eee_enabled=0;e.tx_lpi_enabled=0;
  }else if(action=="--restore"){
    std::ifstream backup(argv[2]);unsigned enabled,lpi,advertised,timer;
    if(!(backup>>enabled>>lpi>>advertised>>timer)||enabled>1||lpi>1)throw std::runtime_error("Invalid backup");
    if(advertised&~e.supported)throw std::runtime_error("Backup advertises unsupported link modes");
    e.eee_enabled=enabled;e.tx_lpi_enabled=lpi;e.advertised=advertised;e.tx_lpi_timer=timer;
  }
  if(action!="--check"){
    e.cmd=ETHTOOL_SEEE;if(ioctl(fd,SIOCETHTOOL,&r)!=0)throw std::runtime_error("Cannot set EEE; backup retained");
    e.cmd=ETHTOOL_GEEE;if(ioctl(fd,SIOCETHTOOL,&r)!=0)throw std::runtime_error("Changed EEE but readback failed");
  }
  std::cout<<"eno1 eee_enabled="<<e.eee_enabled<<" eee_active="<<e.eee_active<<" tx_lpi="<<e.tx_lpi_enabled<<'\n';
  close(fd);return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
