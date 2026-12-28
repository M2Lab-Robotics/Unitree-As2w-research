# 部署目录

## 最短验证流程

在仓库根目录执行。下面使用 A1 第 29 轮导出包验证工具链。这个检查点只用于离线和本地仿真，未经实机验收。

```bash
BUNDLE=policies/cts-v2-step-a1/2026-12-24_07-17-47_smoke_a1/29
.venv/bin/python deploy/cli.py build
.venv/bin/python deploy/cli.py check "$BUNDLE"
.venv/bin/python deploy/cli.py sim-dds "$BUNDLE"
```

- `build` 探测本地 SDK、ONNX Runtime 和 CMake 依赖。首次准备见 [编译指南](../docs/sim2real.md)。
- `check` 校验模型与配置摘要、元数据和 ONNX 输入输出。已编译时同时运行 C++ 状态机测试和 Python/C++ 逐帧对照。若输出 `cpp: skipped`，本次仅验证了 Python。
- `sim-dds` 仅使用回环网口 `lo`、非零域和 `hardware.sim.yaml`，默认域 17。自动启动并清理 MuJoCo 桥和控制器，检查策略确实启用、状态有限和 CRC 无错误。

部署命令都支持 `--dry-run`，只预览底层命令。可以传导出目录或 ONNX 文件，默认读取同目录的 `policy.yaml` 和与模型同名的 JSON。显式 `--config` 仍然生效。单帧为 57 维，六帧为 342 维，最新帧在前。进入 RL 时清空上次动作和滤波状态，用首帧填满历史。

## 实机入口

`shadow` 只读推理，`switch` 启动遥控切换守护，`run --stage hold|air|ground` 按阶段接管并写入带时间戳的轨迹。实机命令默认读取 `deploy/configs/hardware.local.yaml`。执行前逐项核验设备与映射，按 [Sim2Real 指南](../docs/sim2real.md) 分阶段验收。

已配置本地启动脚本的机器可沿用以下调用链。该脚本位于被 Git 忽略的 .deps 目录，未配置时可使用 switch 子命令。

```text
.deps/start-sim2real.sh
  → remote_switcher.py（Python 遥控守护）
    → .deps/build-cpp/as2w_control（C++ 策略推理与电机控制）
```

`remote_switcher.py` 在待机时只监听状态，满足遥控触发与状态检查条件后启动 C++ 控制器。正常退出并确认恢复原厂运控后，重新进入待机。Python 守护程序不负责策略推理。

| 路径 | 职责 |
|---|---|
| `cli.py`、`check.py` | 统一命令入口与离线逐帧对照 |
| `common/bundle.py` | 策略路径解析与 DDS 目标校验 |
| `remote_switcher.py` | 正式实机启动入口，管理遥控触发和控制器会话 |
| `cpp/` | C++ 控制器、只读影子推理、策略运行时与状态机 |
| `configs/` | 策略契约、硬件配置模板与仿真硬件配置 |
| `common/config.py` | 训练、导出、仿真和遥控守护共用的配置加载、摘要与硬件校验 |
| `common/runtime.py` | Python 策略推理、观测构建、动作滤波和 PD 计算 |
| `common/remote_controller.py` | 遥控器数据解析与编码 |
| `python/sim_to_real.py` | 保留的 Python SDK 参考实现，可用于 DDS 闭环联调 |

相关工具位于项目根目录的其他模块：

| 路径 | 职责 |
|---|---|
| `simulation/sim_to_sim.py` | 直接在 MuJoCo 中运行策略 |
| `simulation/sdk_sim_bridge.py` | Python MuJoCo / DDS 虚拟机器人 |
| `simulation/cpp/sim_bridge.cpp` | C++ MuJoCo / DDS 虚拟机器人，仍由 `deploy/cpp/CMakeLists.txt` 构建 |
| `tools/setup/setup_sdk.sh` | 本地 Python SDK 与 CycloneDDS 安装 |
| `tools/setup/requirements-real.txt` | Python SDK 依赖记录 |
| `training/loco_rl/modules/actor_critic.py` | 训练与 ONNX 导出共用的网络定义 |

从项目根目录运行，例如：

```bash
# 无策略、无 DDS 的模型接触检查
.venv/bin/python simulation/sim_to_sim.py --passive --headless --seconds 5
# 安装可选 SDK
bash tools/setup/setup_sdk.sh
```

实机参数和操作流程见 [Sim2Real 指南](../docs/sim2real.md)，Python / DDS 联调见 [部署说明](../docs/deployment.md)。本地 `.deps/start-sim2real.sh` 的启动路径和 C++ 可执行文件名保持不变。
