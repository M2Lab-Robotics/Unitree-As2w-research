# AS2W 电机内环 PD 下发与平地 Sim2Real 闭环验收记录（2026-12-12）

## 基本信息

- 负责人：刘鎏果
- 任务分支：`LLG/sim2real-motor-pd`
- 验收日期：2026-12-12
- 实机平台：Unitree AS2-W 轮足机器人
- 上位机与链路：Ubuntu 24.04 笔记本通过原生千兆有线网卡 `enp131s0`（`192.168.123.222/24`）直连主控 `192.168.123.161`；实测 RTT 均值 `0.090 ms`（`mdev = 0.004 ms`），`0%` 丢包。
- 验证策略：`exports/as2w/policy.onnx`（来自 Release `as2w-flat-dr-v1` 的 `flat_dr_sustained_4000` 基线策略）
- ONNX SHA256：`1663fcf95ff6daaed8d47224f4cba700672ac318c8fde55e717a28b83a0ebd58`
- 配套配置 SHA256（`config_sha256`）：`707ced304ddca8fc5813cbe24bdffb3d7a8885878a5418cbc2c112797de1f635`
- 本地实机硬件配置：`deploy/configs/hardware.local.yaml`（已由 `.gitignore` 忽略，不随 Git 分发；`mode_machine=2`、`mode_pr=0`、`motor_modes=[1]*16`、`motor_indices=[0..15]`、`motor_signs=[1]*16`、`position_offsets=[0.0]*16`、`imu_frame=base_link`）。

## 实机底层协议实证与姿态保持异响根因

在只读条件下订阅真机 `rt/lowstate`（约 `1053 Hz`）并旁听原厂 `ai` 运控发送的 `rt/lowcmd`（`500 Hz`），实测确认：

- 协议与头字段：采用 `unitree_hg::msg::dds_::LowState_` / `LowCmd_`，`mode_pr = 0`、`mode_machine = 2`、16 个电机 `motor_cmd[0..15].mode = 1`。
- 原厂 `ai` 发令约定：腿关节发送电机内环 PD（`q = target`、`dq = 0`、`kp = 40.0`、`kd = 1.0`、`tau = 0`），轮关节发送纯阻尼速度（`q = 0`、`dq = target_vel`、`kp = 0`、`kd = 1.0`、`tau = 0`）。
- 根因定位：基线提交 `fa8ce3a` 在上位机以 500 Hz 重算 PD 并发送纯力矩（`kp = kd = 0`），因网络往返与主控离散延迟在静态姿态保持时易激发高频微震荡与电机异响。将上下行默认指令改为电机内环 PD 下发（腿部发送 `q/dq/kp/kd`、`tau = 0`；轮部 `kp == 0` 时固定 `q = 0`、发送 `dq/kd`）后，静态保持震荡与电机异响彻底消除。

## 代码改动

- `deploy/cpp/hg_command.hpp`：新增 `make_pd_command(...)`，按实测映射与正负号打包电机内环 PD 指令（轮部 `kp == 0` 时 `q = 0`），保留 `make_torque_command(...)` 以兼容回退模式。
- `deploy/cpp/control.cpp`：新增 `--control-mode pd|tau`（默认 `pd`），并将 `control_mode` 写入 `[SUMMARY]` 报告。
- `tests/cpp/control_test.cpp`：补充 `make_pd_command` 在非平凡索引、混合正负号与非零零偏下的映射、轮端 `q = 0`、等价力矩以及 `NaN`/负增益拒绝测试。
- `deploy/sim_to_real.py`：新增 `pack_motor_commands(...)` 与 `--control-mode pd|tau`（默认 `pd`），并在退出阻尼阶段同步清零 `q`。
- `tests/test_deployment.py`：新增 `test_pack_motor_commands_pd_and_tau_modes`，并在双进程 DDS 测试中校验 `control_mode == "pd"`。
- `docs/deployment.md`：更新实机控制下发模式说明。

## 离线、仿真与实机验收结果

### 1. 离线回归与本地双进程 DDS 闭环（默认 PD 模式）

- C++ 离线测试（`.deps/build-cpp/as2w_control_test exports/as2w/policy.onnx exports/as2w/policy.yaml deploy/configs/hardware.sim.yaml`）：全部通过（`PASS`）。
- 原生 C++ 双进程 CycloneDDS 闭环（`as2w_sim_bridge` + `as2w_control`，`--domain-id 17`）：`CTRL_RC=0`、`BRIDGE_RC=0`，`control_mode="pd"`，`crc_errors=0`，`max_inference_ms = 0.119 ms`，策略阶段最大机身倾角 `2.91°`，`finite_state = true`。
- Python 全量测试（`.venv/bin/python -m pytest tests -q`）：`24 passed`（含 SDK 闭环测试）。
- Python 双进程 CycloneDDS 闭环（`sdk_sim_bridge.py` + `sim_to_real.py`）：`CTRL_RC=0`、`BRIDGE_RC=0`，`control_mode="pd"`，`crc_errors=0`，策略阶段最大机身倾角 `2.36°`。

### 2. 真机分阶段闭环验收（均经黑匣子 `--trace` 日志核验）

1. **C++ 真机只读影子推理（`as2w_shadow`，15 s，`commands_published = 0`）**：
   - `inferences = 750`，`deadline_overruns = 0`，`tick_regressions = 0`，`reused_state_inferences = 0`；
   - 策略周期中位数 `19.9999 ms`（最大 `20.136 ms`），`state_age_ms_max = 1.718 ms`；
   - 推理耗时中位数 `0.024 ms`，最大 `0.087 ms`。
2. **真机静态姿态保持（1.5 s，`--takeover --hold-current --control-mode pd`）**：
   - `published_cmds = 755`，`max_body_tilt_degrees = 1.20°`，`max_control_interval_ms = 2.080 ms`；
   - 以 `FR_calf` 为例，稳态阶段角度稳定在 `-1.4296 rad`（静态平衡点波动 `< 0.006°`）、输出力矩恒稳 `+7.00 N·m`，无异响无高频抖动；退出后 `restore_confirmed = true` 恢复原厂 `ai`。
3. **龙门架悬空零速 RL 闭环（5 s RL，`--command-source zero`）**：
   - 完整经历 `RLFSMStatePassive → RLFSMStateGetUp → RLFSMStateRLLocomotion`，`inferred_steps = 251`，`max_body_tilt_degrees = 7.81°`，12 腿关节与 4 轮速均同向跟踪，`final_motor_status` 全 `0`，`restore_confirmed = true`。
4. **保护绳平地零速自主站立（5 s RL，`--command-source zero`）**：
   - `inferred_steps = 251`，`published_cmds = 4858`，`max_body_tilt_degrees = 1.71°`；
   - 机身角速度 RMS `[0.0111, 0.0125, 0.0185] rad/s`，`max_inference_ms = 0.093 ms`，`restore_confirmed = true`。
5. **保护绳平地遥控全向行走（25 s RL，`--command-source remote`）**：
   - `inferred_steps = 1251`（`published_cmds = 14531`），`reason = "policy_duration_reached"`；
   - 实测全向指令覆盖：`vx ∈ [-0.79, +0.55] m/s`、`vy ∈ [-0.48, +0.49] m/s`、`wz ∈ [-0.64, +0.61] rad/s`；
   - 整机倾角均值 **`0.98°`**、95% 分位 **`1.77°`**、全程最大 **`7.33°`**；实测最大轮速 `13.39 rad/s`（轮缘线速度约 `1.15 m/s`），偏航角速度范围 `[-0.84, +0.89] rad/s`；
   - `max_inference_ms = 0.169 ms`，`max_control_interval_ms = 2.175 ms`，`max_control_lateness_ms = 0.228 ms`，`tick_regressions = 0`，`final_motor_status` 全 `0`，`restore_confirmed = true`。

## 未完成与下一步

- 复杂地形训练与实机通过率尚待后续专项验收。
- 后续可将 `as2w_control` 与导出产物迁移至 AS2-W 机载计算单元实现脱网线无束缚奔跑，并开展双卡长训新权重的真机对比验收。
