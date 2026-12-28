# Unitree AS2-W Sim2Real 实机部署与遥控切换完整指南

本文档面向课题组接手 AS2-W 实机部署与复现平地 Sim2Real 闭环的成员，覆盖**底层协议与电机内环 PD 原理**、**有线网络与 C++ 编译**、**实机参数核验**、**五阶段安全验收流程**、**遥控器自由切换“原厂 AI ↔ 自研 RL 运控”**以及**常见现场故障排查**。

> 已通过平地零样本（Zero-Shot）全向行走实机验收，详细量化指标与黑匣子数据见 [平地 Sim2Real 验收记录](experiments/2026-12-12-sim2real-motor-pd.md)。

---

## 1. 部署架构与核心文件说明

仓库同时提供 **C++ 硬实时实机部署（推荐）** 与 **Python 部署/仿真入口**：

| 模块 | 路径 | 职责说明 |
|---|---|---|
| C++ 底层指令适配器 | `deploy/cpp/hg_command.hpp` | `unitree_hg::LowCmd_` 打包、`make_pd_command`（默认电机内环 PD）、`make_torque_command`（回退纯力矩）、`make_damping_command`、CRC32 与遥控解码 |
| C++ 只读影子推理 | `deploy/cpp/shadow.cpp` → `as2w_shadow` | 100% 只读订阅 `rt/lowstate` 并运行 ONNX 推理（`commands_published=0`），用于核验推理耗时、观测有限性与 50 Hz 周期抖动 |
| C++ 主控制器 | `deploy/cpp/control.cpp` → `as2w_control` | 500 Hz 控制循环、电机失能/冻结监控、`--takeover --hold-current` 无缝接管、`--auto-enter` 一键入网、退出自动恢复原厂 `ai`、`--trace` 黑匣子记录 |
| C++ 本地仿真桥 | `simulation/cpp/sim_bridge.cpp` → `as2w_sim_bridge` | 基于 MuJoCo C API 的 500 Hz `unitree_hg` DDS 虚拟机器人（严格锁定 `--interface lo` + 非零 Domain） |
| 遥控器切换守护 | `deploy/remote_switcher.py` | 原厂 `ai` 模式下只读待机；长按 `R1 + Start`（`0.3s`）自动安全检查并拉起 `as2w_control`，按 `Select`/`L1+X` 退出恢复原厂 `ai` 并回待机 |
| Python 部署与仿真 | `deploy/python/sim_to_real.py`、`simulation/sdk_sim_bridge.py` | 共享 `deploy/common/runtime.py`，已同步支持 `--control-mode pd|tau`（默认 `pd`） |
| 实机配置模板 | `deploy/configs/hardware.example.yaml` | 复制为 `deploy/configs/hardware.local.yaml` 使用（已加入 `.gitignore`，不入库） |

策略契约与模型三件套（`policy.onnx`、`policy.yaml`、`policy.json`）必须来自同一次导出，不随 Git 分发；团队平地基线产物可在 GitHub Release `as2w-flat-dr-v1` 获取。

---

## 2. 为什么默认采用电机内环 PD 下发（`--control-mode pd`）

在只读条件下旁听 AS2-W 原厂 `ai` 运控发送给底盘的 `rt/lowcmd`（`500 Hz`），实测证实其底层约定为：

- **消息协议与头字段**：`unitree_hg::msg::dds_::LowCmd_`，`mode_pr = 0`、`mode_machine = 2`、16 路 `motor_cmd[0..15].mode = 1`；
- **原厂控制模式**：
  - 12 个腿关节：`q = target`、`dq = 0`、`kp = 40.0`、`kd = 1.0`、`tau = 0`；
  - 4 个轮关节：`q = 0`、`dq = target_vel`、`kp = 0`、`kd = 1.0`、`tau = 0`。

### 电机内环 PD vs 上位机纯力矩（`--control-mode tau`）

| 对比维度 | 电机内环 PD（默认 `--control-mode pd`） | 上位机纯力矩（`--control-mode tau`） |
|---|---|---|
| PD 闭环位置 | 电机驱动板 FOC 内环（高频直读编码器） | 上位机控制循环（500 Hz，经网卡与主控往返） |
| 实机稳定性 | 静态保持极稳、无高频震荡与异响（实测 `FR_calf` 稳态波动 `< 0.006°`） | 因通信/离散相位滞后，高刚度静态保持易诱发电机啸叫/异响（`fa8ce3a` 调试已发现） |
| 下发字段映射 | 腿：`q = sign * q_des + offset`, `dq = sign * dq_des`, `kp = rl_kp`, `kd = rl_kd`, `tau = 0`<br>轮（`kp == 0`）：`q = 0`, `dq = sign * dq_des`, `kp = 0`, `kd = rl_kd`, `tau = 0` | 全关节：`q = dq = kp = kd = 0`，`tau = sign * clip(pd_torque, -torque_limits, torque_limits)` |

> 注意：`pd` 模式下电机的瞬时输出力矩由驱动端闭环决定，不再受上位机 `hardware.local.yaml` 中 `torque_limits` 的软件硬截断（但仍受策略动作裁剪、滤波器与电机固件自身限幅约束）。因此**每次更换新模型或新参数首次上实机时，必须按第 5 节流程从龙门架悬空开始验收**。

---

## 3. 上位机环境、有线网络与 C++ 编译指南

### 3.1 系统依赖与 Python / SDK 环境（Ubuntu 24.04）

```bash
# 1. 安装基础编译工具与 OpenSSL 头文件（供 C++ 校验 SHA256 与编译 CycloneDDS）
sudo apt update && sudo apt install -y git cmake build-essential python3-dev libssl-dev

# 2. 在仓库根目录同步 Python 3.12 环境与隔离版 CycloneDDS / unitree_sdk2py
uv sync --locked
bash tools/setup/setup_sdk.sh
```

> 重要：安装 SDK 后请始终使用 `.venv/bin/python`（或 `uv run --no-sync python`）。切勿执行 `uv run --locked`，否则会将 `.venv` 重置回 `uv.lock` 并移除 `cyclonedds` 与 `unitree_sdk2py`。

### 3.2 有线网口静态 IP 配置（以 `enp131s0` 为例）

强烈建议笔记本**有线直连**机器人（禁用 Wi-Fi 进行底层 500 Hz 闭环控制）：

1. 在系统“网络 → 有线 → IPv4”中选择 **手动**：
   - **地址**：`192.168.123.222`
   - **子网掩码**：`255.255.255.0`
   - **网关**：**留空不填**（避免抢占默认路由影响 Wi-Fi 上网）
2. 勾选“仅将此连接用于其网络上的资源”并保存、重开有线开关。
3. 验证直连延迟与零丢包：

```bash
ip -brief addr show enp131s0
ping -c 4 -I enp131s0 192.168.123.161
```

正常千兆直连 RTT 应在 `0.1 ~ 0.4 ms` 左右且 `0% packet loss`。

### 3.3 准备 C++ 依赖并编译 `.deps/build-cpp`

`deploy/cpp/CMakeLists.txt` 需要 `unitree_sdk2`、`onnxruntime`（`1.23.2`）、`yaml-cpp`（`0.8.0`）和 `nlohmann/json`（`3.11.3`）。若本机网络访问 `github.com/releases/download` 较慢，可按如下方式先将依赖准备到 `.deps/`（已 gitignored）再离线编译：

```bash
mkdir -p .deps/cpp_downloads
git clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2.git .deps/unitree_sdk2
git clone --depth 1 --branch 0.8.0 https://github.com/jbeder/yaml-cpp.git .deps/cpp_downloads/yaml-cpp
git clone --depth 1 --branch v3.11.3 https://github.com/nlohmann/json.git .deps/cpp_downloads/json
# 将 onnxruntime-linux-x64-1.23.2.tgz（SHA256: 1fa4dcaef22f6f7d5cd81b28c2800414350c10116f5fdd46a2160082551c5f9b）解压到 .deps/onnxruntime-linux-x64-1.23.2

.venv/bin/python deploy/cli.py build
```

生成的 `as2w_shadow`、`as2w_control`、`as2w_control_test` 和 `as2w_sim_bridge` 位于 `.deps/build-cpp/`。支持 `--sdk-root`、`--ort-root`、`--mujoco-root` 和 `--jobs`。若未编译仿真桥，请确认项目虚拟环境已安装 MuJoCo。

### 3.4 单帧与六帧策略验收

把 `policy.onnx`、`policy.yaml` 与 `policy.json` 放在同一目录。也可传 ONNX 文件路径，显式 `--config` 优先。YAML 始终描述 57 维单帧。JSON 决定历史长度，缺省按旧单帧处理。六帧要求 `history_frames=6`、`inputs=342`、`history_order=newest_to_oldest`、`history_initialization=repeat_first_frame`。两种策略均输出 16 维 float32。预热后或重新进入 RL 时清空历史和动作滤波，首帧的上次动作置零，并重复首帧填满历史。

```bash
BUNDLE=policies/cts-v2-step-a1/2026-12-24_07-17-47_smoke_a1/29
.venv/bin/python deploy/cli.py check "$BUNDLE"
.venv/bin/python deploy/cli.py sim-dds "$BUNDLE" --domain-id 17
.venv/bin/python -m pytest tests -q -m "not sdk"
```

`check` 先验证两个 SHA256 和 ONNX 类型、形状。有 C++ 测试程序时，另做状态机回归和 10 步输入加一次重置重放。要求观测、原始动作、目标关节位置和目标轮速的最大绝对误差均小于 `1e-5`。未编译时明确报告跳过 C++。本地双进程仿真默认使用 `lo` 与域 17，检查桥接端 `crc_errors=0`、`finite_state=true`，控制端已启用策略且推理次数大于零。六帧策略应报告 `history_frames=6` 和 `input_size=342`。此处示例仅验证工具链，未取得实机验收结论。

### 3.5 实机命令预览

下面命令均保留 `--dry-run`，不会初始化 DDS。实机使用经过核验的策略目录和本机物理网口。移除预览标志前须完成下文相应阶段的准备。`run` 会请求接管并发送 PD 指令，`switch` 会在遥控触发后启动控制器。默认轨迹目录为 `logs/deploy/`。

```bash
.venv/bin/python deploy/cli.py shadow "$BUNDLE" --interface enp131s0 --dry-run
.venv/bin/python deploy/cli.py run "$BUNDLE" --stage hold --dry-run
.venv/bin/python deploy/cli.py run "$BUNDLE" --stage air --seconds 15 --policy-seconds 5 --dry-run
.venv/bin/python deploy/cli.py run "$BUNDLE" --stage ground --dry-run
.venv/bin/python deploy/cli.py switch "$BUNDLE" --dry-run
```

## 4. 实机硬件配置 `hardware.local.yaml` 核验清单

复制模板 `cp deploy/configs/hardware.example.yaml deploy/configs/hardware.local.yaml`，通过只读订阅 `rt/lowstate`（不建发布器）逐项核实后才能将 `verified` 设为 `true`：

1. **协议与模式**：确认 `state_topic: rt/lowstate`、`command_topic: rt/lowcmd`、`mode_pr: 0`、`mode_machine: 2`、`motor_modes: [1]*16`。
2. **16 路映射与正负号**（按策略顺序：FR/FL/RR/RL 各 3 腿关节 + FR/FL/RR/RL 4 轮）：
   - 确认 `motor_indices`（本机实测为 `[0..15]`）；
   - 手动轻掰关节与向前拨动 4 个轮子，满足 `q_policy = sign * (q_hardware - offset)`（左髋外展 `+`、右髋外展 `-`、大腿后摆 `+`、小腿伸直 `+`、轮子前进滚动 `+`）；
   - 对比趴卧机械限位（`calf ≈ -2.76` vs URDF `-2.7677`）与站立对称度核实 `position_offsets`。
3. **IMU 与遥控器**：
   - 水平静止时 `gravity_in_body` 接近 `[0, 0, -1]`；抬头时 `g_body[0] < 0`，左倾时 `g_body[1] > 0`，逆时针旋转机身时 `gyro[2] > 0`，确认 `imu_frame: base_link` 与 `wxyz` 四元数；
   - 核对遥控器 `Start` / `A` / `Select` / `R1` / `L1` / `X` 与左右摇杆映射方向。
4. **安全与阻尼参数**：
   - 填写 `settle_seconds: 3.0`、`state_timeout: 0.1`、`max_inference_seconds: 0.02`、`damping_kd: [2.0]*12 + [1.0]*4` 及保守的 `torque_limits`。

---

## 5. 标准 5 阶段安全实机验收流程

> 全程遵循：**有线直连 + 龙门架/保护绳悬空兜底 + 专人负责手按急停与提防网线卷入 + 全程开启 `--trace` 黑匣子记录**。

### 阶段 ①：C++ 真机只读影子推理（零发力）

```bash
.deps/build-cpp/as2w_shadow \
  --policy exports/as2w/policy.onnx \
  --config exports/as2w/policy.yaml \
  --hardware deploy/configs/hardware.local.yaml \
  --interface enp131s0 --seconds 15
```

验收标准：`commands_published == 0`、`deadline_overruns == 0`、`tick_regressions == 0`、`reused_state_inferences == 0`、腿/轮目标全部有限收敛。

### 阶段 ②：1.5 秒原地静态姿态保持（验证 PD 无异响与无缝交接）

机器人处于原厂 `ai` 静止站立状态、保护绳挂好：

```bash
.deps/build-cpp/as2w_control \
  --policy exports/as2w/policy.onnx \
  --config exports/as2w/policy.yaml \
  --hardware deploy/configs/hardware.local.yaml \
  --interface enp131s0 --execute --control-mode pd \
  --takeover --hold-current --seconds 1.5 \
  --trace /tmp/as2w_hold_pd.jsonl
```

验收标准：无电机啸叫/高频抖动、1.5 秒后自动阻尼并 `restore_confirmed == true`。

### 阶段 ③：龙门架完全悬空 — 零速 RL 策略首测

将机器人四轮悬空离地 15~20 cm，**先用遥控器 `L2 + B` 切入阻尼态使 4 个轮子彻底静止**（避免悬空 `ai` 模式下轮子空转触发 `--hold-current` 静止检查拒绝接管），再运行：

```bash
.deps/build-cpp/as2w_control \
  --policy exports/as2w/policy.onnx \
  --config exports/as2w/policy.yaml \
  --hardware deploy/configs/hardware.local.yaml \
  --interface enp131s0 --execute --control-mode pd \
  --takeover --hold-current --command-source zero \
  --seconds 15 --policy-seconds 5 \
  --trace /tmp/as2w_air_rl_pd.jsonl
```

在 2 秒内按 `Start` 启动 3 秒姿态插值，插值结束后 2 秒内按 `A` 切入 RL（也可直接加 `--auto-enter` 自动进入）。注：四轮离地无摩擦力时，轮速空转较快属正常物理响应，重点核查 12 腿动作规整、轮速跟踪同向、随时可按 `Select` 停机。

### 阶段 ④：保护绳着地 — 平地零速自主站立

将四轮放回平地（保留顶部保护绳防侧翻），在原厂 `ai` 站稳后运行：

```bash
.deps/build-cpp/as2w_control \
  --policy exports/as2w/policy.onnx \
  --config exports/as2w/policy.yaml \
  --hardware deploy/configs/hardware.local.yaml \
  --interface enp131s0 --execute --control-mode pd \
  --takeover --hold-current --command-source zero \
  --seconds 15 --policy-seconds 5 \
  --trace /tmp/as2w_ground_stand_pd.jsonl
```

### 阶段 ⑤：保护绳跟随 — 平地遥控全向行走

将 `--command-source` 改为 `remote` 并留出足够场地与网线活动余量：

```bash
.deps/build-cpp/as2w_control \
  --policy exports/as2w/policy.onnx \
  --config exports/as2w/policy.yaml \
  --hardware deploy/configs/hardware.local.yaml \
  --interface enp131s0 --execute --control-mode pd \
  --takeover --hold-current --command-source remote \
  --seconds 35 --policy-seconds 25 \
  --trace /tmp/as2w_ground_walk_pd.jsonl
```

---

## 6. 遥控器自由切换“原厂 AI ↔ 自研 RL 运控”（`deploy/remote_switcher.py`）

完成上述 5 阶段验收后，日常实验可通过常驻切换守护 `deploy/remote_switcher.py` 实现**无需敲键盘、不限时长的遥控器往复切换**。

### 6.1 状态流转逻辑

```mermaid
stateDiagram-v2
    [*] --> Standby: "启动 remote_switcher.py (只读订阅 rt/lowstate)"
    Standby --> SafetyCheck: "按住 R1 + Start 满 0.3s"
    SafetyCheck --> Standby: "倾角 >= 15° / 关节未静止 / 模式异常 (拒接)"
    SafetyCheck --> RL_Control: "拉起 as2w_control --takeover --hold-current --auto-enter --seconds 0"
    RL_Control --> DampingRestore: "按 Select 或 L1+X (随时急停退出)"
    DampingRestore --> Standby: "发 5 帧阻尼 + restore_mode(ai) 成功 + 冷却 3s"
    DampingRestore --> FaultStop: "电机反馈故障或未确认恢复 ai (守护退出告警)"
```

### 6.2 启动命令

```bash
.venv/bin/python deploy/remote_switcher.py \
  --policy exports/as2w/policy.onnx \
  --config exports/as2w/policy.yaml \
  --hardware deploy/configs/hardware.local.yaml \
  --interface enp131s0 \
  --trace-dir /tmp/as2w_traces
```

常用可选参数：
- `--trigger`：切换触发组合键，支持 `r1+start`（默认）、`r1+a`、`l1+y`、`f1`；
- `--hold-seconds`：触发键持续按住时间，默认 `0.3` 秒（防误触）；
- `--no-auto-enter`：加上后退回两段式确认（触发后先 3 秒插值，需再手动按 `A` 才进 RL）；
- `--control-mode`：`pd`（默认）或 `tau`；
- `--command-source`：`remote`（默认）或 `zero`；
- `--sim-bridge --interface lo --domain-id 1`：本地 MuJoCo DDS 桥联调开关。

### 6.3 现场操作口诀与物理细节

1. **原厂 `ai` → 自研 RL**：让机器狗在原厂模式下站稳静止 → **按住 `R1 + Start` 约 0.3~0.5 秒** → 自动完成 `ReleaseMode()` 锁姿与 3 秒平滑插值并进入 RL（不设时长上限，左摇杆前后/横移、右摇杆转向）。
2. **自研 RL → 恢复原厂 `ai`**：按一下 **`Select`**（或 **`L1 + X`**）→ 机器人发送 5 帧阻尼保护并重启原厂 `ai` 服务。
   - **重要物理现象**：`restore_mode("ai")` 重新拉起宇树原厂运控服务约需 **3.3 秒**，此空窗期机器人会在阻尼保护下**柔和趴落到地面**；终端提示原厂 `ai` 已恢复后，按一下遥控器 **`L2 + A`** 即可重新在原厂模式下起立行走，之后随时可再次按 `R1 + Start` 切回 RL。
3. **异常安全锁定**：若退出时检测到 `motor_feedback_fault` 或 `restore_confirmed != true`，`remote_switcher.py` 会立即打印 `[ALERT]` 并退出守护进程，防止带故障再次切入。

---

## 7. 常见问题排查（FAQ）

1. **`enp131s0: does not match an available interface` / `ping` 不通**
   - 检查机器人是否开机、网线两头是否插紧（`ip link show enp131s0` 不应出现 `NO-CARRIER`），确认 `enp131s0` 已配置 `192.168.123.222/24` 且不设网关。
2. **悬空测试执行 `--takeover --hold-current` 报 `No state received`（但 `rx_tick_updates > 0`）**
   - 原因是悬空状态下原厂 `ai` 为平衡会驱动轮子空转，未满足所有 16 路电机 `|dq| < 1.0 rad/s` 的静止接管前提。**解法**：挂稳后先按 `L2 + B` 进入阻尼态让四轮静止，再启动命令。
3. **`Operator wait timed out in RLFSMStatePassive` / `RLFSMStateGetUp`**
   - 未使用 `--auto-enter` 时，进入 `Passive` 后 2 秒内未按 `Start`、或 3 秒插值结束后 2 秒内未按 `A` 会触发安全超时退出。改用 `--auto-enter`（或 `remote_switcher.py`）即可自动完成过渡。
4. **运行 Python 脚本提示 `No module named 'unitree_sdk2py'` 或 `cyclonedds`**
   - 误用了 `uv run --locked` 覆盖了 `.venv`。重新运行 `bash tools/setup/setup_sdk.sh`，后续一律使用 `.venv/bin/python` 运行。
