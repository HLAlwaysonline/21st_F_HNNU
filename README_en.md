# 21st_F_HNNU

> 21st National Undergraduate Intelligent Vehicle Contest · "ZouMaGuanBei" (Track-through-Monument) Group · Loongson (Longqiu 2K301) Track

![Land-Air Amphibious Robot](MD_Image/IMG20261027230652.jpg)

A vision-based line-tracking intelligent vehicle built on the **Loongson 2K301 core board**. The complete system combines **C++ onboard vision + real-time PID control + Linux debugging host tool**, implementing track recognition, path planning, differential steering and closed-loop control on a domestic Loongson processor — targeting the full "ZouMaGuanBei" track (line tracking + roundabout + cross and other elements).

Repository: <https://github.com/HLAlwaysonline/21st_F_HNNU>

Demo run video: [▶️ Watch demo](MD_Image/car-demo-run.mp4)

---

## Table of Contents

- [Overview](#overview)
- [Demo Run](#demo-run)
- [System Architecture](#system-architecture)
- [Detailed Design (Hardware / Software)](#detailed-design)
- [Directory Structure](#directory-structure)
- [Build & Run](#build--run)
- [Development Conventions](#development-conventions)
- [Acknowledgments & License](#acknowledgments--license)

---

## Overview

| Item | Description |
| --- | --- |
| Contest | 21st National Undergraduate Intelligent Vehicle Contest (ZouMaGuanBei Group) |
| MCU | Longqiu Loongson 2K301 core board (Loongson LoongArch architecture) |
| Chassis | F-model car, dual-wheel differential drive + front caster wheel |
| Vision | USB UVC camera + C++ onboard real-time image processing |
| Control | Velocity loop (incremental PID) + steering loop (positional PID), 5 ms interrupt |
| Host Tool | Self-developed Python (Tkinter), runs on Linux and also supports Windows |
| Language | C++ (onboard) / Python (host tool) |

Core goal: an **end-to-end autonomous implementation** on a domestic Loongson processor — from camera capture → image binarization → boundary extraction → center line & look-ahead → deviation computation → triple-cascade PID motor closed-loop control — with dedicated algorithm design for roundabout, cross, slope and other "ZouMaGuanBei" track elements.

---

## Demo Run

<video src="MD_Image/car-demo-run.mp4" controls width="100%"></video>

> Real-car demo run video (line tracking + roundabout + cross and other elements).

---

## System Architecture

The vehicle runs two core threads, coupled through a shared "deviation" value:

![System Architecture](MD_Image/system-architecture-en.png)

[View Chinese version](MD_Image/system-architecture-zh.png)

- **Vision thread**: captures and processes frames at ~100–120 FPS, finally outputting the "lateral deviation" for control.
- **Control thread**: reads the deviation every 5 ms, executes velocity and steering closed loops, and drives the two motors for differential steering.

---

## Detailed Design

Click the tags below to expand each design (Hardware / Software):

<details>

<summary><🪫>🔶 Hardware Design</summary>

### Base Hardware

| Item | Spec |
| ----------- | ---------------------------------------- |
| MCU | Longqiu Loongson 2K301 (Loongson LoongArch architecture, domestic) |
| Chassis | F-model car, dual-wheel drive + front caster wheel, differential steering |
| Motors | Two RS380, rated 7.2 V, no-load ~15000 rpm |
| Battery | 11.4 V / 1500 mAh / 30C LiPo |
| Wheel diameter | 64 mm |
| Motor / wheel ratio | 4.25 : 1 (motor turns 4.25 revolutions per wheel revolution) |
| Encoder / wheel ratio | 2.26 : 1 (encoder turns 2.26 revolutions per wheel revolution) |
| Encoder | Longqiu directional encoder, 1024 lines |
| Camera | USB 2.0 UVC (driver-free), 130° FOV, up to 180 FPS (MJPEG) |
| Display | TFT 1.8-inch portrait, RGB565, 128×160 |

### Pinout & Interface Allocation

> See [hardware/wiring.md](hardware/wiring.md) for the complete wiring and configuration index; the key interfaces are summarized below.

**Motors & Encoders**

| Function | Interface | Note |
| --------- | ----------------- | ---------------- |
| Left motor PWM | ATIM CH2 / GPIO82 | 10 kHz |
| Right motor PWM | ATIM CH1 / GPIO81 | 10 kHz |
| Left motor direction | GPIO21 | Forward = low |
| Right motor direction | GPIO22 | Forward = high |
| Left encoder pulse/dir | GPIO64 / GPIO72 | Forward sign correction -1.0 |
| Right encoder pulse/dir | GPIO65 / GPIO73 | Forward sign correction +1.0 |
| Vacuum ESC signal | PWM2 / GPIO66 | 50 Hz, duty 5%–10% |

**Display & Keys (three-key tuning)**

| Function | GPIO |
| ----------------- | -------- |
| Display D/C, RST | 48, 49 |
| Display SCK, SDI, CS | 60, 62, 63 |
| UP / DOWN / OK keys | 44, 45, 80 |
| DIP switches | 17, 20 |

### Main Expansion Board (Tianheng Navigation V1.1)

A self-developed main expansion board (designed with LCSC/JLC EDA), integrating **brushed + brushless dual drive** and a **hardware watchdog**. The schematic has 4 pages, described as follows:

**Page 1 · Expansion Board Interface (core)**

Three on-board header rows break out all usable core-board pins, and integrate camera, encoder, display/gyro, tail-light and key/DIP-switch interfaces — the hub of the whole vehicle wiring.

![Expansion board interface schematic](MD_Image/hardware/sch-1-ext-board.png)

**Page 2 · Wireless & Drive**

Left/right brushless motor drivers (three-phase bridge + Hall interface) and left/right brushed motor drivers, realizing brushed/brushless integrated power output.

![Wireless & drive schematic](MD_Image/hardware/sch-2-wireless-drive.jpg)

> Full-resolution image for this page (Wireless & Drive) is to be added.

**Page 3 · Power & Drive**

Power tree: battery input → master switch (PMOS soft switch) → 14.8 V to 5 V (LMR51445) → 5 V to 3.3 V (SGM6036).

![Power & drive schematic](MD_Image/hardware/sch-3-power-drive.png)

**Page 4 · Hardware Watchdog**

Based on MAX6369 watchdog timer + 74LVC1G08 AND gate, with LED status indication, implementing hardware-level reset protection independent of software.

![Hardware watchdog schematic](MD_Image/hardware/sch-4-watchdog.png)

**PCB Layout (multi-layer)**

![PCB 2D layout](MD_Image/hardware/pcb-2d-layout.png)

**3D Assembly Render**

![Main expansion board 3D assembly render](MD_Image/hardware/pcb-3d-render.jpg)

> Schematic/PCB source files (LCSC EDA project), BOM and board photos will be open-sourced progressively following the directory convention in [hardware/README.md](hardware/README.md).

All hardware parameters (IO, PWM, direction, device paths, capture specs, mechanical conversion) are maintained centrally in  
[`board_config.hpp`](Loongson_2K300_301_LIB/user_app/hardware/board_config.hpp),  
referenced directly at usage sites to guarantee a "single source of truth".

</details>

<details>

<summary><👨‍💻>🔷 Software Design</summary>

### Software Architecture

The onboard program adopts a **modular layered** structure, decoupling runtime logic from `main.cpp`:

```
Loongson_2K300_301_LIB/user_app/
├── runtime/        # cruise: orchestrates vision, 5 ms control and network threads
├── vision/         # vision algorithms: pixel, boundary, geometry, center line, look-ahead, cross, roundabout
├── control/        # cruise_control / cruise_settings: closed-loop, gating, parameter persistence
├── hardware/       # onboard hardware access: gyro, mpu6050, motor_output
├── communication/  # teleop, vision_debug_server: remote control, parameters, telemetry
├── system/         # board_system_monitor: board-wide CPU/memory sampling
├── hmi/            # TFT1.8 display and three-key tuning
└── tests/          # unit/module tests for each module
```

`main.cpp` only parses startup arguments and selects the application entry:

| Startup argument | Function |
| ------------------------ | ------------------- |
| (none) | Run vision and vacuum control, two motors not initialized |
| `--teleop` | Teleop mode (with vision) |
| `--cruise-check [1\|-1]` | Cruise joint-debug, motor PWM = 0 |
| `--cruise 1\|-1` | Formal cruise (argument is gyro Z-direction sign) |
| `--binary-export <frames>` | Export binarized image sequence for offline analysis |

### Vision Pipeline

The vision pipeline fully implements "capture → preprocessing → boundary extraction → center line/look-ahead → deviation":

```
Camera capture (160×120, ~100 FPS)
        │  Longqiu grayscale capture + 180° rotation
        ▼
Binarization (OpenCV Otsu adaptive threshold)
        │
        ▼
Start-point localization (skip bottom 50 rows, pick longest valid white segment)
        │
        ▼
Independent left/right boundary tracking (three-neighbor growth, paired advance, stop on meet/cross)
        │
        ▼
Filtering & resampling (5-point mean + 3-pixel arc-length sampling)
        │
        ▼
Center line construction + adaptive look-ahead (AdaptiveLookahead)
        │
        ▼
Element verification (cross / single-side / roundabout candidates)
        │
        ▼
GuidancePredictor prediction → VisionResult (lateral deviation + validity + timestamp)
        │
        ▼
Control thread (reads deviation every 5 ms)
```

**Key design points**:

- **Otsu adaptive binarization**: no manual threshold needed, more robust across lighting conditions.
- **Independent left/right boundary tracking**: grows from both ends of the start white segment toward the far side, handling inner/outer asymmetry on curves.
- **Lost-line protection**: whole-trajectory edge-hit counting and width-change warnings; look-ahead point invalidated on edge-hit, with the predictor as fallback.
- **Adaptive look-ahead**: look-ahead distance adjusts dynamically with speed and confidence — shorter on curves, longer on straights.
- **Element recognition**: cross, single-side and roundabout candidates verified independently, decoupled from the main path logic for incremental extension.

> The vision algorithms follow the Longqiu official "ZouMaGuanBei" reference approach, but coordinates and parameters are re-calibrated for the current hardware (160×120, 2K301) — not a direct copy. See  
> [docs/vision-reference-alignment.md](docs/vision-reference-alignment.md) for the detailed comparison record.

### Motion Control

- **Control period**: 5 ms timer interrupt, reading the vision deviation once per period.
- **Velocity loop**: incremental PID, velocity unit unified to m/s, independent left/right parameters (`L/R KP/KI/KD`).
- **Steering loop**: positional PID, output steering amount; `steering > 0` means turn right (left wheel is the outer wheel).
- **Differential steering**: the two wheel speeds are synthesized from base speed and steering amount — outer wheel speeds up, inner wheel slows down.
- **Encoder feedback**: 1024-line directional encoder with forward-sign correction for real-time velocity closed loop.
- **Safety gating**: gyro direction must be confirmed before powering the drive; PWM software hard cap 7000 (70% duty); motor PWM can be 0 during joint-debug.

### HMI & Debugging

#### Onboard TFT1.8 + Three-Key Tuning

- Display shows status in real time; UP/DOWN/OK keys for parameter tuning (20 ms scan, 30 ms debounce, OK long-press 800 ms to return).
- Velocity/steering PID, base speed, `PWM MAX` and other parameters support `SAVE` to publish and write to disk (temp file + `fsync` + rename, config with CRC32 checksum).

#### Linux Host Tool (`Tools_host_linux/`)

Self-developed Python (Tkinter) debugging tool providing:

- **Image preview**: MJPEG real-time stream with overlay (center line, boundaries, look-ahead points, etc.).
- **Online tuning**: remote read/write of onboard parameters, including independent velocity/steering loop windows.
- **Teleop & cruise**: teleop mode, cruise start/emergency-stop, vacuum ESC control.
- **Telemetry curves**: receives onboard diagnostic data and plots it.

</details>

---

## Directory Structure

```
.
├── Loongson_2K300_301_LIB/   # Onboard project (build entry, user_app, drivers, Longqiu library)
│   ├── main/                 # main.cpp + build.sh build script
│   ├── user_app/             # Vehicle business code (vision / control / communication / hardware / HMI)
│   ├── libraries/            # Longqiu interface library
│   ├── driver/               # Linux drivers
│   └── tools/                # Complete toolchain & dependencies (cross compiler, OpenCV, ncnn, etc.)
├── Tools_host_linux/         # Linux host tool (Python)
├── Tools_host/               # Vendor host tool
├── hardware/                 # Hardware docs & wiring index
├── software/                 # Software navigation & toolchain docs
├── docs/                     # Development records, vision comparison, version control conventions
├── Doc/                      # Vendor docs (motherboard resource allocation, SPI config, etc.)
└── MD_Image/                 # Image assets
```

> Directory responsibilities at a glance:

| Directory | Role | Description |
|---|---|---|
| `Loongson_2K300_301_LIB/` | Onboard project core | Build entry, `user_app` business code, drivers & Longqiu library, full toolchain |
| `Tools_host_linux/` | Self-developed debug host tool | Python (Tkinter) image preview, tuning, teleop & telemetry |
| `hardware/` | Hardware docs | Wiring index, pin config & hardware archival conventions |
| `software/` | Software navigation | Module entry notes & toolchain usage docs |
| `docs/` | Development records | Vision comparison, version control conventions & stage notes |
| `Doc/` | Vendor docs | Motherboard resource allocation, SPI config methods, etc. |

---

## Build & Run

### Onboard Build

| Item | Description |
|---|---|
| Build entry | `Loongson_2K300_301_LIB/main/build.sh` |
| Cross compiler | LoongArch cross toolchain (x86_64 Linux host), stored in the repo at `tools/loongson-gnu-toolchain-8.3-x86_64-loongarch64-linux-gnu-rc1.6/` |
| Dependencies | OpenCV, ncnn, AprilTag, FFmpeg, archived under `tools/LQ_Dep_libs/` |
| Path config | Adjust absolute paths in `main/toolchain_path.cmake` after switching machines; see [software/toolchain.md](software/toolchain.md) |

### Run

| Command | Description |
|---|---|
| `./main --teleop` | Teleop mode (with vision) |
| `./main --cruise-check 1` | Cruise joint-debug (motor PWM = 0) |
| `./main --cruise 1` | Formal cruise (`1`/`-1` is gyro Z-direction sign) |
| `./main --binary-export <frames>` | Export binarized image sequence for offline analysis |

### Host Tool

See [Tools_host_linux/README.md](Tools_host_linux/README.md).

---

## Development Conventions

This project adopts modular development; see [AGENTS.md](AGENTS.md) and [docs/version-control.md](docs/version-control.md) for the complete collaboration conventions. Key points:

| Convention | Description |
|---|---|
| 🧩 Module decoupling | Runtime logic decoupled from `main.cpp`; business code unified under `user_app/` |
| 📍 Single source of truth | Hardware parameters maintained centrally in `board_config.hpp`, referenced directly |
| 🛡️ Safety first | Motor output disabled by default during vision development; validate algorithms via saved images / screen preview / logs first |
| ⚠️ Joint-debug protection | Must lift drive wheels and set PWM = 0 fail-safe before real-car motor testing |

---

## Acknowledgments & License

- This project is based on the [Longqiu Loongson 2K301 open-source library](https://gitee.com/lq-tech/Loongson_2k300_301_Library), preserving the original Git history, copyright notices and [LICENSE](LICENSE).
- The "ZouMaGuanBei" open-source project is referenced only for algorithm ideas and is not included in this repository.

---

## 🌐 中文版

[📖 阅读中文版 README](README.md)

---

*This README is a project overview; refer to the documents under `hardware/`, `software/`, `docs/` for module-level details.*
