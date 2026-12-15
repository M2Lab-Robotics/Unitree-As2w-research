# 部署目录

当前实机主线为：

```text
.deps/start-sim2real.sh
  → remote_switcher.py（Python 遥控守护）
    → .deps/build-cpp/as2w_control（C++ 策略推理与电机控制）
```

`remote_switcher.py` 在待机时只监听状态，满足遥控触发与状态检查条件后启动 C++ 控制器。正常退出并确认恢复原厂运控后，重新进入待机。Python 守护程序不负责策略推理。

| 路径 | 职责 |
|---|---|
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

此次整理移动了入口文件，旧路径不再提供启动入口；带日期的实验记录保留当时的路径。查阅旧记录时，按上表查找当前文件。
