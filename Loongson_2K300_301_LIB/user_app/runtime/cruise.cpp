#include "cruise.hpp"
#include "cruise_control.hpp"
#include "cruise_settings.hpp"
#include "cruise_profiles.hpp"
#include "hmi.hpp"
#include "teleop.hpp"
#include "vofa.hpp"
#include "cruise_diagnostic.hpp"
#include <cstdlib>
#include "motor_output.hpp"
#include "tail_lights.hpp"
#include "esc_pwm.hpp"
#include "mpu6050.hpp"
#include "vision.hpp"
#include "lq_reg_pwm_encoder.hpp"
#include "lq_signal_handle.hpp"

#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace cruise
{
namespace
{
using Clock = std::chrono::steady_clock;
std::uint64_t now_ns()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    }
void stop_signal(int) { ls_system_running.store(false); }

struct Telemetry
{
    Output output;
    double z_dps = 0, left_mps = 0, right_mps = 0;
    double left_sdk = 0, right_sdk = 0;
    long long max_read_us = 0, max_period_us = 0;
    long long max_encoder_us = 0, max_step_us = 0, max_execution_us = 0;
    std::uint64_t overruns = 0, imu_errors = 0, imu_error_streak = 0;
};
}

bool run_with_vision(bool drive, int gyro_z_sign)
{
    Config config;
    config.gyro_z_sign = gyro_z_sign;
    config.schedule.enabled = true;
    const auto config_path = settings_path();
    const auto profiles_path = config_path + ".gears";
    const bool has_profiles = access(profiles_path.c_str(), F_OK) == 0;
    if (config_path.empty() || (!has_profiles && !load_settings(config_path, config)))
    {
        std::cerr << "[巡航] 控制参数文件损坏或读取失败，未初始化电机：" << config_path << '\n';
        return false;
    }
    Profiles profiles;
    profiles.current.control = config;
    for (auto& gear : profiles.gears) gear.values = profiles.current;
    if (!load_profiles(profiles_path, profiles))
    {
        std::cerr << "[巡航] 档位文件损坏或读取失败，未初始化电机：" << profiles_path << '\n';
        return false;
    }
    config = profiles.current.control;
    if (!valid_config(config) || (drive && gyro_z_sign == 0))
    {
        std::cerr << "[巡航] 参数非法或未确认Z轴方向，未初始化电机。\n";
        return false;
    }
    // 先获得唯一控制端口，避免另一进程仍在遥控时初始化电机、改写其PWM。
    struct Listener
    {
        int fd;
        ~Listener() { if (fd >= 0) close(fd); }
    } listener{teleop::open_control_listener()};
    if (listener.fd < 0)
    {
        std::cerr << "[巡航] 8090端口被占用或不可用，未初始化电机。\n";
        return false;
    }
    // SDK 通过 /dev/mem 操作寄存器；初始化失败时不能继续启动控制。
    const int fd = open("/dev/mem", O_RDWR | O_SYNC | O_CLOEXEC);
    if (fd < 0)
    {
        std::perror("[巡航] 无法打开 /dev/mem");
        return false;
    }
    close(fd);

    // 所有 SDK 资源先串行创建，摄像头结束且控制线程退出后才析构，避免注册表竞争。
    car::MotorOutput motors;
    car::TailLights tail_lights;
    car::EscPwm esc;
    ls_encoder_pwm left_encoder(BOARD_LEFT_ENCODER_PULSE_PIN, BOARD_LEFT_ENCODER_DIR_PIN);
    ls_encoder_pwm right_encoder(BOARD_RIGHT_ENCODER_PULSE_PIN, BOARD_RIGHT_ENCODER_DIR_PIN);
    gyro::Mpu6050 imu;
    std::cout << "[巡航] 请保持车体静止，正在初始化并校准MPU6050，当前PWM=0。\n" << std::flush;
    if (!imu.open(board::kImuI2cDevice, board::kImuI2cAddress) || !imu.initialize() || !imu.calibrate())
    {
        std::cerr << "[巡航] IMU准备失败：" << imu.last_error() << '\n';
        return false;
    }
    const auto bias = imu.bias_dps();
    std::cout << "[巡航] 零偏(度/秒)：" << bias[0] << ',' << bias[1] << ',' << bias[2]
              << "；编码器" << static_cast<unsigned>(board::kEncoderLinesPerRevolution) << "线；Z方向系数=" << gyro_z_sign << '\n';
    if (drive)
        std::cout << "[巡航] 动力待命：上位机显式启用后板端自主闭环，目标车速(m/s)=" << config.target_mps
                  << "，转向速度修正上限(m/s)=±" << config.max_turn_mps << "，PWM上限=" << config.max_pwm
                  << "。首次测试请架起驱动轮；停止/失效不会自动恢复。\n" << std::flush;
    else
        std::cout << "[巡航] 只联调：两轮电机PWM始终为0，可手动左右转动车体和向前转动车轮。\n" << std::flush;
    std::cout << "[电调] IO" << (BOARD_ESC_PWM_PIN & 0xff) << "，" << board::kEscPwmFrequencyHz
              << "Hz，负压默认关闭，待机" << board::kEscPwmDutyIdle / 100.0
              << "%，开启默认" << board::kEscPwmDutyStart / 100.0 << "%；只联调模式也输出电调信号。\n" << std::flush;

    std::mutex mutex;
    // GPIO23与电机方向脚共用输出寄存器，跨线程写入必须串行。
    std::mutex output_mutex;
    RemoteSession session(config, drive, [&](int left, int right) {
        std::lock_guard<std::mutex> lock(output_mutex);
        motors.set(left, right);
    });
    vofa::Server vofa_server([&] { return session.motor_state(now_ns()); });
    if (vofa_server.start())
        std::cout << "[VOFA] TCP " << vofa::kPort << "，JustFloat 8通道，只读观察，周期请求5ms。\n";
    else
        std::cerr << "[VOFA] 8092监听失败，请检查端口；现有控制入口继续运行。\n";
    // 两个调参界面共用事务锁；磁盘写入仅允许停车时执行，控制线程不获取此锁。
    std::mutex settings_mutex;
    int debug_owner=0; // 0普通、1环岛、2绕障；同一时刻只能一个调试窗口拥有视觉。
    // 调用方持有settings_mutex；遥控、屏幕和环岛使用同一事务及同一份当前参数。
    const auto apply_profile = [&](ProfileAction action, std::size_t id, std::uint64_t revision,
                                   const Profile& values) -> const char* {
        if (session.motor_state(now_ns()).mode != MotorMode::Stopped || esc.enabled()) return "busy";
        auto candidate = profiles;
        if (const char* error = change_profiles(candidate, action, id, revision, values)) return error;
        if (!session.configure(candidate.current.control)) return "busy";
        if (!save_profiles(profiles_path, candidate))
        { session.configure(profiles.current.control); return "persist"; }
        profiles = std::move(candidate);
        return nullptr;
    };
    const ProfileAccess profile_access{
        [&] { std::lock_guard<std::mutex> lock(settings_mutex); return profiles; },
        [&](ProfileAction action, std::size_t id, std::uint64_t revision, const Profile& values) -> const char* {
            std::lock_guard<std::mutex> lock(settings_mutex);
            return apply_profile(action,id,revision,values);
        }};
    std::atomic<std::uint64_t> screen_start{0};
    hmi::Screen screen(profile_access, [&] { return session.motor_state(now_ns()); },
        [&](std::uint64_t revision) { screen_start.store(revision); });
    const bool screen_ready = screen.open();
    std::cout << "[巡航] 本地参数文件：" << config_path << "；启动仅恢复参数，不恢复行驶。\n";
    std::atomic<std::int64_t> camera_frame_ms{0};
    vision::VisionResult latest_path;
    Telemetry telemetry;
    cruise_diag::Recorder diagnostic;
    cruise_diag::Serial serial_diagnostic(diagnostic);
    const char* diagnostic_device=std::getenv("LQ_DIAG_UART");
    const bool diagnostic_on=diagnostic_device && serial_diagnostic.start(*diagnostic_device?diagnostic_device:board::kDiagnosticUartDevice);
    if(diagnostic_device)std::cout<<"[DIAG] UART "<<(diagnostic_on?"ready":"unavailable")<<"; observer only\n";
    std::uint64_t last_log_ns = 0;
    const auto publish_path = [&](const vision::VisionResult& path) {
        camera_frame_ms.store(static_cast<std::int64_t>(now_ns() / 1000000));
        Telemetry snapshot;
        {
            std::lock_guard<std::mutex> lock(mutex);
            latest_path = path;
            snapshot = telemetry;
        }
        // 日志放在视觉线程并限频，控制线程只读取和计算，不等待终端输出。
        const auto now = now_ns();
        if (now - last_log_ns < 500000000) return;
        last_log_ns = now;
        const auto& out = snapshot.output;
        const auto applied = session.motor_state(now);
        std::cout << "[巡航] " << status_name(out.status) << " 模式=" << (drive ? "动力" : "只联调")
                  << '/' << (applied.mode == MotorMode::Manual ? "手动" : applied.mode == MotorMode::Cruise ? "巡航" :
                              applied.mode == MotorMode::SpeedTest ? "独立速度环" :
                              applied.mode == MotorMode::YawTest ? "角速度测试" :
                              applied.mode == MotorMode::Stopping ? "制动中" : "停车")
                  << " 画面DEV(px)=" << path.deviation_x2 / 2.0 << " valid=" << path.valid
                  << " 控制DEV(px)=" << out.deviation_px
                  << " Z原轴(dps)=" << snapshot.z_dps
                  << " 角速度目标/反馈=" << out.target_yaw_dps << '/' << out.measured_yaw_dps
                  << " 角速度误差(dps)=" << out.yaw_error_dps
                  << " 角度保持/目标/已转(deg)=" << out.angle_valid << '/' << out.target_angle_deg << '/' << out.angle_deg
                  << " 目标车速(m/s)=" << out.target_mps << " 转向速度上限(m/s)=" << out.max_turn_mps
                  << " 转向KP=" << out.turn_kp
                  << " 转向KD=" << out.turn_kd
                  << " 转向修正(m/s)=" << out.turn_mps
                  << " 目标轮速L/R=" << out.left_target_mps << '/' << out.right_target_mps
                  << " 实测L/R=" << snapshot.left_mps << '/' << snapshot.right_mps
                  << " 轮速误差L/R=" << out.left_target_mps - snapshot.left_mps << '/' << out.right_target_mps - snapshot.right_mps
                  << " 编码器库值L/R=" << snapshot.left_sdk << '/' << snapshot.right_sdk
                  << " 计算PWM=" << out.left_pwm << '/' << out.right_pwm
                  << " 门控输出快照PWM=" << applied.left_pwm << '/' << applied.right_pwm
                  << " 左右限幅=" << applied.left_limit << '/' << applied.right_limit
                  << " 到限幅转向/L/R=" << out.turn_at_limit << '/' << out.left_at_limit << '/' << out.right_at_limit
                  << " 当拍计算间隔(ms)=" << out.control_dt_s * 1000.0
                  << " 最大读取/周期(us)=" << snapshot.max_read_us << '/' << snapshot.max_period_us
                  << " 最大编码器/闭环含输出/整拍(us)=" << snapshot.max_encoder_us << '/' << snapshot.max_step_us << '/' << snapshot.max_execution_us
                  << " IMU读错累计/连续=" << snapshot.imu_errors << '/' << snapshot.imu_error_streak
                  << " 调度超期次数=" << snapshot.overruns << '\n';
    };

    struct sigaction action{}, old_int{}, old_term{};
    action.sa_handler = stop_signal;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, &old_int);
    sigaction(SIGTERM, &action, &old_term);
    std::atomic<bool> control_ok{true};
    std::atomic<bool> network_ok{true};
    std::thread worker, network;
    bool vision_ok = false;
    try
    {
        if (screen_ready) screen.run();
        worker = std::thread([&] {
            cruise_diag::Sample trace;std::uint64_t diagnostic_seq=0;
            try
            {
                gyro::Sample sample;
                Telemetry current;
                auto deadline = Clock::now();
                auto last_tick = deadline;
                bool first_tick = true;
                while (ls_system_running.load())
                {
                    std::this_thread::sleep_until(deadline);
                    if (!ls_system_running.load()) break;
                    const auto tick = Clock::now();
                    const auto period_us = first_tick ? 5000LL :
                        std::chrono::duration_cast<std::chrono::microseconds>(tick - last_tick).count();
                    first_tick = false;
                    last_tick = tick;
                    if(diagnostic_on) {
                        trace={};trace.seq=++diagnostic_seq;trace.ns=now_ns();trace.period_us=period_us;
                        trace.mode_before=int(session.motor_state(trace.ns).mode);
                    }
                    current.max_period_us = std::max(current.max_period_us, period_us);
                    const auto read_start = Clock::now();
                    const auto status = imu.read_sample(sample);
                    const auto read_us = std::chrono::duration_cast<std::chrono::microseconds>(
                        Clock::now() - read_start).count();
                    current.max_read_us = std::max(current.max_read_us, static_cast<long long>(read_us));
                    if(diagnostic_on) {
                        trace.imu_result=int(status);trace.read_us=read_us;trace.imu_ns=sample.timestamp_ns;
                        trace.gyro_raw=sample.gyro_raw[2];trace.z_dps=sample.gyro_dps[2];
                        if(status==gyro::ReadStatus::Ok)trace.read_mask|=1;
                    }
                    if (status == gyro::ReadStatus::Error) {
                        ++current.imu_errors; ++current.imu_error_streak;
                        if(diagnostic_on)std::snprintf(trace.error.data(),trace.error.size(),"%s",imu.last_error().c_str());
                    } else current.imu_error_streak=0;
                    // 读错/NoData仍在下一拍重读；sample保留真实的最后成功时间戳。
                    // 短暂缺采允许沿用至50ms，过期由控制器停车，不退出线程或自动恢复动力。

                    vision::VisionResult path;
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        path = latest_path;
                    }
                    current.z_dps = sample.gyro_dps[2];
                    const auto encoder_start = Clock::now();
                    current.left_sdk = left_encoder.encoder_get_count(&trace.left_period);
                    current.right_sdk = right_encoder.encoder_get_count(&trace.right_period);
                    if(diagnostic_on)trace.read_mask|=6;
                    const auto encoder_us=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-encoder_start).count();
                    current.max_encoder_us = std::max(current.max_encoder_us,static_cast<long long>(encoder_us));
                    current.left_mps = wheel_speed_mps(current.left_sdk, LQ_NUM_ENCODER_LINE, board::kLeftEncoderForwardSign);
                    current.right_mps = wheel_speed_mps(current.right_sdk, LQ_NUM_ENCODER_LINE, board::kRightEncoderForwardSign);
                    Input input;
                    input.vision_valid = path.valid;
                    input.vision_predicted = path.source == vision::PathSource::TrendPrediction;
                    input.ring_vision = path.ring_debug;
                    input.board_vision = path.board_debug;
                    input.vision_ns = path.timestamp_ms * 1000000;
                    input.deviation_px = vision::control_deviation_px(path);
                    input.imu_valid = sample.timestamp_ns != 0;
                    input.imu_ns = sample.timestamp_ns;
                    input.gyro_z_dps = current.z_dps;
                    input.left_mps = current.left_mps;
                    input.right_mps = current.right_mps;
                    if (!ls_system_running.load()) break;
                    const auto step_start = Clock::now();
                    const bool period_ok=period_us<=static_cast<long long>(kControlSampleTimeoutNs/1000) &&
                        Clock::now()-tick<=std::chrono::nanoseconds(kControlSampleTimeoutNs);
                    current.output = session.step(input, now_ns(), period_ok);
                    {
                        const auto state = session.motor_state(now_ns());
                        std::lock_guard<std::mutex> lock(output_mutex);
                        tail_lights.update(state.mode == MotorMode::Cruise &&
                            state.control_age_ms < kControlSampleTimeoutNs / 1000000,
                            current.output.deviation_px);
                    }
                    const auto finished = Clock::now();
                    if(diagnostic_on) {
                        trace.status=int(current.output.status);trace.read_mask|=8;
                        trace.left_sdk=current.left_sdk;trace.right_sdk=current.right_sdk;
                        trace.left_mps=current.left_mps;trace.right_mps=current.right_mps;
                        trace.vision_ns=input.vision_ns;trace.frame=path.frame;trace.vision_valid=path.valid;
                        trace.deviation=input.deviation_px;trace.output=current.output;
                        trace.motor=session.motor_state(now_ns());
                        trace.period_ok=period_ok;
                        trace.encoder_us=encoder_us;
                        trace.step_us=std::chrono::duration_cast<std::chrono::microseconds>(finished-step_start).count();
                        diagnostic.publish(trace);
                    }
                    current.max_step_us = std::max(current.max_step_us,
                        static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(finished - step_start).count()));
                    current.max_execution_us = std::max(current.max_execution_us,
                        static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(finished - tick).count()));
                    deadline += std::chrono::milliseconds(5);
                    if (Clock::now() >= deadline)
                    {
                        ++current.overruns;
                        // 超时后重新排下一拍，不用连续补跑多次PID追赶。
                        deadline = Clock::now() + std::chrono::milliseconds(5);
                    }
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        telemetry = current;
                    }
                }
            }
            catch (const std::exception& error)
            {
                session.fail("control_io");
                control_ok.store(false);
                if(diagnostic_on) {
                    if(!trace.seq) {trace.seq=++diagnostic_seq;trace.ns=now_ns();}
                    trace.status=8;trace.motor=session.motor_state(now_ns());
                    std::snprintf(trace.error.data(),trace.error.size(),"%s",error.what());
                    diagnostic.publish(trace);
                }
                std::cerr << "[巡航] 已停车：" << error.what() << '\n';
            }
            session.stop();
            std::lock_guard<std::mutex> lock(output_mutex);
            tail_lights.update(false, 0);
        });
        network = std::thread([&] {
            try
            {
                const auto command = [&](const teleop::ControlRequest& request) -> const char* {
                    std::lock_guard<std::mutex> lock(settings_mutex);
                    const auto& saved_config = profiles.current.control;
                    // 已在独立速度测试中时只更新目标/增益，保留两轮PID历史。
                    const bool updating_speed = request.action == teleop::CruiseAction::SpeedTest &&
                        session.motor_state(now_ns()).mode == MotorMode::SpeedTest;
                    const bool starting = !updating_speed && (request.action == teleop::CruiseAction::Arm ||
                        request.action == teleop::CruiseAction::ArmManual || request.action == teleop::CruiseAction::SpeedTest ||
                        request.action == teleop::CruiseAction::YawTest || request.action == teleop::CruiseAction::AngleTest);
                    if (starting && session.motor_state(now_ns()).mode == MotorMode::Stopping) return "stopping";
                    // 黑屏完成后才交给现有控制器；析构器在成功/拒绝时均解除临时停显标志。
                    struct DisplayGate
                    {
                        hmi::Screen& screen; bool starting;
                        ~DisplayGate() { if (starting) screen.release(); }
                    } display_gate{screen, starting};
                    if (starting)
                    {
                        // 环岛窗口拥有视觉时拒绝普通巡航/闭环启动；停车与急停始终可用。
                        if(debug_owner && (request.action!=teleop::CruiseAction::ArmManual ||
                            session.motor_state(now_ns()).ring_cruise || session.motor_state(now_ns()).board_cruise))return "ring_debug_active";
                        // 先停掉可能耗时的屏幕I/O，再等待停显之后实际读取的新控制采样。
                        // 不sleep猜延迟，沿用统一采样时限；此处仅等待，不启用电机。
                        session.stop();
                        screen.pause();
                        if (!session.wait_for_control_sample(now_ns(), std::chrono::milliseconds(200)))
                            return "control_not_ready";
                        if (!ls_system_running.load()) return "control_not_ready";
                    }
                    switch (request.action)
                    {
                    case teleop::CruiseAction::Arm:
                        if (request.use_saved)
                        {
                            if (!profile_valid(profiles.current)) return "config";
                            if (request.settings_revision && request.settings_revision != profiles.revision) return "gear_changed";
                            return session.arm(now_ns(), saved_config.target_mps, saved_config.max_turn_mps,
                                saved_config.turn.kp, saved_config.left_limit, saved_config.right_limit,
                                saved_config.turn.kd, saved_config.speed, saved_config.schedule);
                        }
                        return session.arm(now_ns(), request.speed_mmps / 1000.0, request.turn_mmps / 1000.0,
                            request.kp100 / 100.0, request.left_limit, request.right_limit, request.kd1000 / 1000.0, request.speed_gains);
                    case teleop::CruiseAction::ArmManual: return session.arm_manual(request.left_limit, request.right_limit);
                    case teleop::CruiseAction::ManualDrive: return session.manual_drive(request.left, request.right, now_ns());
                    case teleop::CruiseAction::SpeedTest:
                        return session.speed_test(now_ns(), request.speed_mmps / 1000.0, request.speed_gains, request.turn_mmps / 1000.0);
                    case teleop::CruiseAction::YawTest:
                        return session.yaw_test(now_ns(), request.yaw100 / 100.0,
                            request.kp100 / 100.0, request.kd1000 / 1000.0, saved_config);
                    case teleop::CruiseAction::AngleTest:
                        return session.angle_test(now_ns(), request.angle100 / 100.0,
                            request.kp100 / 100.0, request.kd1000 / 1000.0,
                            request.angle_kp100 / 100.0, request.rate_limit100 / 100.0, saved_config);
                    case teleop::CruiseAction::Heartbeat: return session.heartbeat();
                    case teleop::CruiseAction::Check: return session.fault(now_ns());
                    case teleop::CruiseAction::QuickStop: return session.quick_stop(now_ns());
                    case teleop::CruiseAction::Stop: session.stop(); screen.release(); return nullptr;
                    }
                    return "command";
                };
                std::cout << "[巡航] TCP 8090等待上位机；初始PWM=0。\n" << std::flush;
                if (!teleop::run_cruise_server(listener.fd, ls_system_running, camera_frame_ms, command, drive,
                    [&] { return session.motor_state(now_ns()); }, [&] { return profile_access.read().current.control; },
                    [](const Config&) -> const char* { return "revision_required"; },
                    {[&] { std::lock_guard<std::mutex> lock(settings_mutex);
                            return teleop::EscPwmState{esc.enabled(), esc.duty()}; },
                        [&](bool enabled, unsigned duty) { std::lock_guard<std::mutex> lock(settings_mutex);
                            return esc.set_output(enabled, duty); }}, profile_access,
                    [&] { const auto requested = screen_start.exchange(0);
                          return requested && requested == profile_access.read().revision; }))
                    network_ok.store(false);
            }
            catch (const std::exception& error)
            {
                network_ok.store(false);
                std::cerr << "[巡航] 通信失败：" << error.what() << '\n';
            }
            session.stop();
            ls_system_running.store(false);
        });
        const auto debug_command=[&](RingDriveAction action,bool board)->const char* {
            const int owner=board?2:1;
            std::lock_guard<std::mutex> lock(settings_mutex);
            const auto state=session.motor_state(now_ns());
            if(action==RingDriveAction::Open) {
                if(debug_owner && debug_owner!=owner)return "debug_busy";
                if(state.mode!=MotorMode::Stopped && state.mode!=MotorMode::Manual)return "ring_autonomous";
                if(board && state.mode==MotorMode::Manual)session.stop();
                const bool calibrated=profiles.gears.size()>=2 && profiles.gears[1].calibrated;
                if(!board || calibrated) {
                    if(!calibrated)return "gear_uncalibrated";
                    if(const char* error=apply_profile(ProfileAction::Select,2,profiles.revision,profiles.current))return error;
                } // 绕障只读画面不依赖档位标定；有二档时仍与环岛相同加载并回读。
                debug_owner=owner;return nullptr;
            }
            if(action==RingDriveAction::Close || action==RingDriveAction::Stop) {
                if((board && state.board_cruise) || (!board && state.ring_cruise))session.stop();
                if(action==RingDriveAction::Close && debug_owner==owner) {debug_owner=0;}
                screen.release();return nullptr;
            }
            if(debug_owner!=owner)return "ring_inactive";
            if(action==RingDriveAction::Keep) {
                if(const char* error=session.fault(now_ns()))return error;
                return session.ring_heartbeat(now_ns());
            }
            if((board && state.board_cruise) || (!board && state.ring_cruise))return nullptr; // 重复启动不能重置PID或复活失效巡航。
            if(state.mode!=MotorMode::Stopped)return "busy";
            if(!drive)return "drive_disabled";
            if(board && (profiles.gears.size()<2 || !profiles.gears[1].calibrated || profiles.selected!=2))
                return "gear_uncalibrated";
            session.stop();screen.pause();
            const bool ready=session.wait_for_control_sample(now_ns(),std::chrono::milliseconds(200));
            const auto& saved=profiles.current.control;
            const char* error=!ready || !ls_system_running.load()?"control_not_ready":
                session.arm(now_ns(),saved.target_mps,saved.max_turn_mps,saved.turn.kp,
                    saved.left_limit,saved.right_limit,saved.turn.kd,saved.speed,saved.schedule,!board,board);
            screen.release();return error;
        };
        vision_ok = vision::stream_gray_http(nullptr, publish_path,
            [&] { return session.motor_state(now_ns()); },
            [&](const cv::Mat& binary) { if (screen_ready) screen.offer_frame(binary); },[&](RingDriveAction a) {return debug_command(a,false);},
            [&](RingDriveAction a) {return debug_command(a,true);});
    }
    catch (const std::exception& error)
    {
        ls_system_running.store(false);
        std::cerr << "[巡航] 运行失败：" << error.what() << '\n';
    }
    ls_system_running.store(false);
    session.stop();
    screen.stop();
    if (worker.joinable()) worker.join();
    if (network.joinable()) network.join();
    motors.set(0, 0);
    sigaction(SIGINT, &old_int, nullptr);
    sigaction(SIGTERM, &old_term, nullptr);
    std::cout << "[巡航] 已退出，PWM=0。最大读取/周期(us)=" << telemetry.max_read_us
              << '/' << telemetry.max_period_us << "，最大编码器/闭环含输出/整拍(us)="
              << telemetry.max_encoder_us << '/' << telemetry.max_step_us << '/' << telemetry.max_execution_us
              << "，调度超期次数=" << telemetry.overruns << '\n';
    return vision_ok && control_ok.load() && network_ok.load();
}
} // 巡航命名空间结束
