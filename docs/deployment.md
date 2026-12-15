# MuJoCo sim-to-sim 与 Python sim-to-real

当前正式实机入口为 `deploy/remote_switcher.py` → C++ `as2w_control`，操作流程见 [Sim2Real 指南](sim2real.md)。本文中的 `deploy/python/sim_to_real.py` 保留为 Python SDK 参考实现及 DDS 联调入口。目录职责见 [部署目录](../deploy/README.md)。

Python 仿真与 SDK 部署通过 `deploy/common/config.py` 加载并校验同一份契约，通过 `deploy/common/runtime.py` 构建 57 维输入、执行 ONNX 推理与 EMA/IIR 滤波、生成腿位置和轮速目标、计算限幅 PD 力矩。

## MuJoCo

在仓库根目录：

```bash
uv sync --locked
uv run --locked python simulation/sim_to_sim.py --policy exports/as2w/policy.onnx --config exports/as2w/policy.yaml --seconds 10
uv run --locked python simulation/sim_to_sim.py --policy exports/as2w/policy.onnx --config exports/as2w/policy.yaml --headless --seconds 10 --command 0 0 0
```

已有训练与导出产物见 [平地训练记录](experiments/2026-12-03-flat-dr-sustained.md) 与 Release `as2w-flat-dr-v1`（运行前需将同次导出的三件套放到 `exports/as2w/`）。代码通过名称定位 MJCF 关节，每个物理步重新计算反馈力矩，使用 `qfrc_applied` 施加到相应关节，机身自由度不施加控制力。没有伪装成原厂服务或发送 DDS 命令。

可用 `--scene as2w_model/scene_terrain.xml` 切换地形，不修改策略配置或元数据；没有策略时用 `--passive` 做接触测试。初始碰撞形状重叠问题仍见 `docs/simulation.md`。合成 ONNX 测试验证的是接口、数值和接触链路，不能保证站立、速度跟踪或模型物理准确性。

## 实机依赖与本地 SDK 安装

Python SDK 是外部通信依赖，不复制完整 SDK。`tools/setup/requirements-real.txt` 固定官方 Python SDK 提交（`814556d15970dd2ecf1c9984e845ca02ab07e206`）。由于当前环境为 Python 3.12（官方 `unitree_sdk2_python/setup.py` 旧锁定 `cyclonedds==0.10.2`），仓库提供了一键隔离安装脚本 `tools/setup/setup_sdk.sh`，将 CycloneDDS `0.10.x` C 库与 `cyclonedds==0.10.5`、`unitree_sdk2py` 全部安装在本地 `.deps/` 与 `.venv/` 内（不写入系统目录，不污染 Git）：

```bash
bash tools/setup/setup_sdk.sh
```

> 注意：安装可选 SDK 依赖后，运行 SDK 相关脚本请使用 `.venv/bin/python`（或 `uv run --no-sync python`）。直接运行 `uv run --locked` 会把 `.venv` 重置回 `uv.lock` 并移除上述可选 SDK 包。

## 双进程 SDK / DDS 通讯仿真（实机前闭环验证）

在连接物理机器人之前，可以用 `simulation/sdk_sim_bridge.py` 启动一个 500 Hz 的 MuJoCo 虚拟 AS2W 机器人，通过真实的 CycloneDDS（`unitree_hg.LowState_` / `LowCmd_`、CRC32 校验、40 字节 `wireless_remote` 遥控包）与 `deploy/python/sim_to_real.py` 跨进程联调。

为确保与物理机器人彻底隔离，仿真桥接采用双锁保护：
- `deploy/configs/hardware.sim.yaml` 显式标记 `sim_only: true`（不加 `--sim-bridge` 时实机模式会直接拒绝使用该文件）；
- `--sim-bridge` 严格锁定仅允许本地回环 `--interface lo` 与非零 DDS 域（默认 `--domain-id 1`），跳过 `MotionSwitcherClient` 仅用于本地 MuJoCo 桥接，不会向物理网卡或域 0 广播任何指令。

### 1. 影子推理联调（只订阅推理，不发力矩）

终端 1（启动虚拟机器人）：

```bash
.venv/bin/python simulation/sdk_sim_bridge.py
```

终端 2（运行影子推理）：

```bash
.venv/bin/python deploy/python/sim_to_real.py \
  --policy exports/as2w/policy.onnx \
  --config exports/as2w/policy.yaml \
  --hardware deploy/configs/hardware.sim.yaml \
  --interface lo --sim-bridge --seconds 30
```

### 2. 双进程 DDS 闭环控制（含实机状态机 + 虚拟遥控器）

终端 1（启动带 3D 视窗的虚拟机器人）：

```bash
.venv/bin/python simulation/sdk_sim_bridge.py
```

终端 2（启动闭环控制器，运行 120 秒）：

```bash
.venv/bin/python deploy/python/sim_to_real.py \
  --policy exports/as2w/policy.onnx \
  --config exports/as2w/policy.yaml \
  --hardware deploy/configs/hardware.sim.yaml \
  --interface lo --sim-bridge --execute --command-source remote --seconds 120
```

在终端 1 弹出的 MuJoCo 3D 窗口中按顺序操作虚拟遥控器（避开 MuJoCo 自带的 `F1~F5` 面板快捷键）：
- 按 **`,`（逗号）** 或 **`F6`**（虚拟 `Start`）：触发 2 秒腿部姿态平滑插值；
- 待终端 2 打印 `Posture settled -> press A to enable RL policy.` 后，按 **`.`（句号）** 或 **`F7`**（虚拟 `A`）：启用 RL 策略接管；
- 用 **方向键 `↑/↓/←/→`、`Z/X`、`Enter`** 操控虚拟摇杆全向行驶，按 **`9`** 施加随机推搡冲击；
- 按 **`/`（斜杠）** 或 **`F8`**（虚拟 `Select`）：触发安全阻尼急停并退出 `sim_to_real.py`（`'` 或 `F9` 可切换虚拟龙门架吊装）。

无头自动化闭环验收示例：

```bash
.venv/bin/python simulation/sdk_sim_bridge.py --headless --auto-sequence --seconds 11
```

## 实机参数与现场运行

复制 `deploy/configs/hardware.example.yaml` 为 `hardware.local.yaml`，按交付资料和实测填写：电机索引、方向、零位、模式、消息 Topic、力矩限幅、停止阻尼以及状态/推理时限。文件中的关节数组均采用策略顺序；转换定义为 `q_policy = sign * (q_hardware - offset)`，角速度采用相同方向约定。IMU 须确认在 base_link 坐标系、四元数为 wxyz。

这些参数没有提供默认猜测值。只有逐项确认后才能将 `verified` 设为 true，这个字段本身不替代现场验证。

## 实机两种运行方式

默认影子推理：只订阅与推理，不创建命令发布器；仍需真实且确认的映射与模式参数以正确解读状态。

```bash
.venv/bin/python deploy/python/sim_to_real.py --policy exports/as2w/policy.onnx --config exports/as2w/policy.yaml --hardware deploy/configs/hardware.local.yaml --interface ROBOT_INTERFACE
```

电机指令发送额外需要 `--execute`。它会查询原厂运控状态；未按 AS2W 交付流程释放控制权时拒绝执行，不自动调用 ReleaseMode。

进入执行模式后：Start 开始腿部姿态插值，插值时间达到配置值后 A 启用策略，Select 结束。速度指令默认全零；显式指定 `--command-source remote` 后使用遥控器，左摇杆控制前后/横向、右摇杆控制转向。加入死区并限幅至训练指令范围（前后 ±1m/s、横向 ±0.5m/s、转向 ±π/4rad/s）；按键、摇杆方向和现场速度范围仍须实机核实。默认采用电机内环 PD 下发（`--control-mode pd`：向电机发送映射后的 `q/dq/kp/kd`，`tau=0`，与 AS2W 原厂 `rt/lowcmd` 一致）；亦可通过 `--control-mode tau` 切换为上位机限幅力矩模式（`kp=kd=0`）。停止时对已映射电机尝试发送配置中的阻尼指令。

状态过期、模式变化、非有限输入、超时推理和严重周期超期会终止循环。退出阻尼是尽力发送，不是硬实时保证，也不能代替机器人端断流保护和现场停止手段。真实机器人底层验证、C++ 电机内环 PD 闭环以及遥控器一键切换原厂 `ai` 与自研 RL 运控的完整操作说明见 [AS2-W Sim2Real 部署与遥控切换指南](sim2real.md) 与 [平地 Sim2Real 实验记录](experiments/2026-12-12-sim2real-motor-pd.md)。

## C++ 硬实时部署与遥控器切换运控

课题组已补充 `deploy/cpp/` 硬实时部署链路（`as2w_shadow`、`as2w_control`、`as2w_sim_bridge`、`as2w_control_test`），默认采用经实机抓包验证的电机内环 PD 下发（`--control-mode pd`），彻底消除了 PC 侧纯力矩模式在静态保持中的电机异响，并支持 `--auto-enter` 与无限时长运行（`--seconds 0`）。

配合常驻只读切换守护 `deploy/remote_switcher.py`，可直接在手柄上循环切换“原厂 `ai` 运控 ↔ 自研 RL 策略”（默认长按 `R1 + Start` 0.3 秒切入、`Select` 或 `L1 + X` 阻尼退出并恢复原厂 `ai`）：

```bash
.venv/bin/python deploy/remote_switcher.py \
  --policy exports/as2w/policy.onnx \
  --config exports/as2w/policy.yaml \
  --hardware deploy/configs/hardware.local.yaml \
  --interface enp131s0 \
  --trace-dir /tmp/as2w_traces
```

详细编译步骤、五阶段安全实机流程、操作注意事项与故障排查请直接查阅 [AS2-W Sim2Real 部署与遥控切换指南](sim2real.md)。

## 本地测试

```bash
.venv/bin/python -m pytest tests -q
```

测试在临时目录构造明确标记的合成 ONNX 模型，验证配置校验、姿态旋转、输入排列、滤波与轮控制、关节映射、力矩限幅、MuJoCo 闭环、虚拟遥控编码与正反映射、未确认硬件配置及仿真双锁隔离的提前拒绝；若已通过 `tools/setup/setup_sdk.sh` 安装 `unitree_sdk2py`，还会自动执行双进程 CycloneDDS 闭环测试（未安装 SDK 的离线环境用 `uv run --locked python -m pytest tests -q` 时该用例自动跳过）。测试模型不提交、不作为真实运动策略使用。
