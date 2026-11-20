// Aurora930 SDK RGB reader. Binary frames use a dedicated pipe, never stdout.
#include <chrono>
#include <csignal>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <tuple>
#include <unistd.h>
#include "deptrum/device.h"
#include "deptrum/stream.h"
using namespace deptrum;
using namespace deptrum::stream;
static volatile std::sig_atomic_t running=1;
static void stop_stream(int){running=0;}
static void check(int code,const char* what){if(code)throw std::runtime_error(std::string(what)+" code="+std::to_string(code));}
static void write_all(int fd,const void* ptr,size_t n){auto p=static_cast<const char*>(ptr);while(n){ssize_t k=write(fd,p,n);if(k<0&&errno==EINTR)continue;if(k<=0)throw std::runtime_error("output pipe closed");p+=k;n-=k;}}
int main(int argc,char**argv){try{
 if(argc!=3)throw std::runtime_error("usage: aurora_rgb_stream SERIAL OUTPUT_FD");
 const std::string serial=argv[1];int fd=std::stoi(argv[2]);
 std::signal(SIGTERM,stop_stream);std::signal(SIGINT,stop_stream);
 auto manager=DeviceManager::GetInstance();manager->RegisterDeviceConnectedCallback();
 std::vector<DeviceInformation> list;check(manager->GetDeviceList(list),"GetDeviceList");
 std::shared_ptr<Device> device;
 for(const auto& info:list){const auto& c=info.ir_camera;if(c.vid==0x3251&&c.pid==0x1930&&c.serial_number==serial){if(device)throw std::runtime_error("ambiguous serial");device=manager->CreateDevice(info);}}
 if(!device)throw std::runtime_error("Aurora930 serial not found or USB permission denied: "+serial);
 check(device->Open(),"Open");
 std::vector<std::tuple<FrameMode,FrameMode,FrameMode>> modes;check(device->GetSupportedFrameMode(modes),"GetSupportedFrameMode");
 bool found=false;for(auto mode:modes){if(std::get<1>(mode)==kRes640x400RgbYuv){check(device->SetMode(std::get<0>(mode),std::get<1>(mode),std::get<2>(mode)),"SetMode");found=true;break;}}
 if(!found)throw std::runtime_error("640x400 RGB NV12 mode unavailable");
 Stream* stream=nullptr;check(device->CreateStream(stream,{kRgb}),"CreateStream");check(stream->Start(),"Start");
 while(running){StreamFrames frames;int result=stream->GetFrames(frames,2000);if(!running)break;check(result,"GetFrames");
  const double received=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  for(const auto& f:frames.frame_ptr){if(f->frame_type!=kRgbFrame||!f->data||f->size<=0)continue;
   if(f->cols!=640||f->rows!=400||f->size!=640*400*3/2||(f->image_format!=kYuv420Nv12&&f->image_format!=kInvalidImageFormat))throw std::runtime_error("unexpected Aurora NV12 frame layout");
   char header[512];int n=snprintf(header,sizeof(header),"{\"serial\":\"%s\",\"index\":%d,\"timestamp_ms\":%llu,\"received_s\":%.9f,\"width\":640,\"height\":400,\"bytes\":%d,\"format\":\"NV12\"}\n",serial.c_str(),f->index,(unsigned long long)f->timestamp,received,f->size);
   if(n<=0||n>=int(sizeof(header)))throw std::runtime_error("header overflow");write_all(fd,header,n);write_all(fd,f->data.get(),f->size);
  }
 }
 stream->Stop();device->DestroyStream(stream);device->Close();return 0;
}catch(const std::exception&e){std::cerr<<"Aurora RGB reader: "<<e.what()<<std::endl;return 1;}}
