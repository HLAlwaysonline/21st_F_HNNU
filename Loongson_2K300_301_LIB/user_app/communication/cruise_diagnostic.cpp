#include "cruise_diagnostic.hpp"
#include "board_config.hpp"
#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <termios.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <system_error>
namespace cruise_diag {
namespace {
std::uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
}
void Recorder::publish(const Sample& s) {
    std::lock_guard<std::mutex> lock(mutex_);
    const int kind=s.imu_result==2?8:s.status; // 可恢复的IMU读错也锁存，status仍保留真实控制结果。
    if(kind>0 && kind<9 && kind!=7 && !data_.fault[kind].seq &&
        (s.status!=data_.latest.status || s.mode_before!=data_.latest.mode_before ||
         (s.imu_result==2)!=(data_.latest.imu_result==2))) {
        data_.before[kind]=data_.latest;data_.fault[kind]=s;
    }
    data_.latest=s;
}
Snapshot Recorder::snapshot() {std::lock_guard<std::mutex> lock(mutex_);return data_;}
void Recorder::acknowledge(unsigned kind,std::uint64_t seq) {
    std::lock_guard<std::mutex> lock(mutex_);
    if(kind<data_.fault.size() && data_.fault[kind].seq==seq) {data_.fault[kind]={};data_.before[kind]={};}
}
std::string encode(char kind,const Sample& s,std::uint64_t tx) {
    std::ostringstream o;o<<std::setprecision(10);
    o<<"DIAG1,"<<kind<<','<<s.seq<<','<<s.ns<<','<<tx<<','<<s.status<<','<<s.read_mask<<','<<s.mode_before
     <<','<<int(s.motor.mode)<<','<<s.left_period<<','<<s.right_period<<','<<s.left_sdk<<','<<s.right_sdk
     <<','<<s.left_mps<<','<<s.right_mps<<','<<s.gyro_raw<<','<<s.z_dps<<','<<s.imu_result<<','<<s.imu_ns
     <<','<<s.vision_ns<<','<<s.frame<<','<<s.vision_valid<<','<<s.deviation<<','<<s.period_ok
     <<','<<s.period_us<<','<<s.read_us<<','<<s.encoder_us<<','<<s.step_us
     <<','<<s.output.left_target_mps<<','<<s.output.right_target_mps<<','<<s.output.target_yaw_dps
     <<','<<s.output.left_pwm<<','<<s.output.right_pwm<<','<<s.motor.left_pwm<<','<<s.motor.right_pwm<<',';
    for(char c:s.error) {if(!c)break;o<<(c==',' || c=='\n' || c=='\r'?' ':c);}
    o<<'\n';return o.str();
}
Serial::~Serial() {stop_.store(true);if(worker_.joinable())worker_.join();if(fd_>=0)close(fd_);}
bool Serial::start(const char* device) {
    if(fd_>=0 || !device || !*device)return false;
    static_assert(board::kDiagnosticUartBaud==115200,"UART termios baud must match board config");
    int fd=open(device,O_WRONLY|O_NOCTTY|O_NONBLOCK|O_CLOEXEC);
    if(fd<0)return false;
    termios settings{};
    if(flock(fd,LOCK_EX|LOCK_NB) || tcgetattr(fd,&settings)) {close(fd);return false;}
    cfmakeraw(&settings);cfsetispeed(&settings,B115200);cfsetospeed(&settings,B115200);
    settings.c_cflag&=~(CRTSCTS|CSTOPB|PARENB|CSIZE);settings.c_cflag|=CLOCAL|CREAD|CS8;
    if(tcsetattr(fd,TCSANOW,&settings)) {close(fd);return false;}
    fd_=fd;
    try {worker_=std::thread(&Serial::run,this);}
    catch(const std::system_error&) {close(fd_);fd_=-1;return false;}
    return true;
}
void Serial::run() {
    std::array<std::uint64_t,9> sent{};std::uint64_t last=0;
    std::string pending="DIAG1,HEADER,kind,seq,sample_ns,tx_ns,status,read_mask,mode_before,mode_after,left_period,right_period,left_sdk,right_sdk,left_mps,right_mps,gyro_raw,z_dps,imu_result,imu_ns,vision_ns,frame,vision_valid,deviation,period_ok,period_us,imu_read_us,encoder_us,step_us,left_target,right_target,target_yaw,left_calculated_pwm,right_calculated_pwm,left_output_pwm,right_output_pwm,error\n";
    std::size_t offset=0;
    while(!stop_.load()) {
        if(offset==pending.size()) {
            for(unsigned i=1;i<sent.size();++i)if(sent[i]) {recorder_.acknowledge(i,sent[i]);sent[i]=0;}
            pending.clear();offset=0;
            const auto data=recorder_.snapshot();const auto now=now_ns();
            for(unsigned i=1;i<sent.size();++i)if(data.fault[i].seq) {
                if(data.before[i].seq)pending+=encode('B',data.before[i],now);
                pending+=encode('F',data.fault[i],now);sent[i]=data.fault[i].seq;
            }
            if(data.latest.seq && data.latest.seq!=last) {pending+=encode('N',data.latest,now);last=data.latest.seq;}
            // ponytail: 10Hz最新状态+每类首次故障，不传完整200Hz历史，避免压满115200串口。
        }
        if(offset<pending.size()) {
            const auto n=write(fd_,pending.data()+offset,pending.size()-offset);
            if(n>0)offset+=static_cast<std::size_t>(n);
            else if(n<0 && errno!=EAGAIN && errno!=EWOULDBLOCK && errno!=EINTR)break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}
}
