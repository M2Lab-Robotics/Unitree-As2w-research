# Unitree-As2w-research

M2Lab 的 AS2W 轮足运动控制项目。结合 robot_lab、rl_sar 和 LocoWheeledLegged，将需要的源码直接放入本仓库，维护自己的训练、MuJoCo sim-to-sim 和 Python sim-to-real 模块。

## 当前进展（2026-12-08）

- 新增 `loco_rl_distributed` 双卡同步 PPO，保留原单卡路径；已在双 RTX 3090 上完成每卡 2048 环境、20 次更新，以及检查点恢复和 ONNX 导出短测。见[双卡实验记录](docs/experiments/2026-12-08-dual-gpu-ppo.md)。
- 已修复原厂网格凸包造成的虚假自碰撞；Isaac Lab 与 MuJoCo 使用对应的简化几何碰撞体，训练保留自碰撞检测。
- 已在 RTX 5000 Ada 服务器完成环境安装、引擎契约检查，以及 4096 并行环境、4000 轮平地域随机化训练。当前任务为 `AS2W-Flat-v0`，回放任务为 `AS2W-Flat-Play-v0`。
- 已启用摩擦、机身质量/质心/惯量、电机增益、关节摩擦/转子惯量、执行延迟和观测噪声随机化；保留 1/4 免推环境，其余环境叠加瞬时推扰与随机时长持续外力/力矩。
- 据成员提交的[实验记录](docs/experiments/2026-12-03-flat-dr-sustained.md)，`model_3999.pt` 已完成 ONNX 导出与输出一致性检查，通过 MuJoCo 平地全向运动及持续推拽验收。复杂地形通过率和实机部署尚未验收。

## 三个模块

```text
training/
  as2w_tasks/          从上游适配的 AS2W 资产、任务、观测、动作、奖励与地形
  loco_rl/            从 LocoWheeledLegged 复制的 PPO、网络、存储与 runner
  loco_rl_distributed/ 双卡同步 PPO 与 runner，复用 loco_rl 网络和存储
  run_distributed.sh  双卡训练入口，环境数按每卡指定
  scripts/train.py    强化学习训练
  scripts/play.py     Isaac Lab 策略回放
  scripts/export_policy.py  导出 ONNX、配置和校验元数据
deploy/
  common/             两种部署共用的观测、推理、滤波、PD 和遥控器模块
  configs/as2w.yaml    统一策略契约与仿真参数
  configs/hardware.example.yaml  实机参数模板，默认未验证
  sim_to_sim.py       在 MuJoCo 中运行导出的策略
  sim_to_real.py      Python SDK 状态接收、影子推理与受控指令发送
as2w_model/
  as2w.urdf           厂家原始模型，保留不动
  as2w_sim.urdf       Isaac Lab 使用的简化碰撞模型
  as2w.xml            与仿真 URDF 对应的机器人 MJCF
  plane_terrain.xml   默认平地场景
  scene_terrain.xml   复杂地形场景，尚待专项验收
  meshes/             厂家外观网格
docs/experiments/     训练运行、权重校验值及验收结果记录
licenses/             复制源码对应的上游许可证文本
```

没有 Git 子模块，也不依赖电脑上的相邻 robot_lab、rl_sar 或 LocoWheeledLegged 目录。来源和修改范围见 [框架说明](docs/framework.md) 与 [逐文件来源记录](docs/imported-files.json)。

## 本地环境与 sim-to-sim

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，在仓库根目录执行：

```bash
git clone https://github.com/M2Lab-Robotics/Unitree-As2w-research.git
cd Unitree-As2w-research
uv sync --locked
# 不需要策略：检查重力和接触
uv run --locked python deploy/sim_to_sim.py --passive --headless --seconds 5
# 准备好导出产物后：运行策略
uv run --locked python deploy/sim_to_sim.py --policy exports/as2w/policy.onnx --config exports/as2w/policy.yaml --seconds 10
# 打开 MuJoCo 窗口，使用键盘遥控
uv run --locked python deploy/sim_to_sim.py --policy exports/as2w/policy.onnx --config exports/as2w/policy.yaml --keyboard
```

本地环境使用 Python 3.12。`exports/as2w/` 是导出产物的示例位置，训练权重、日志和导出模型不随 Git 分发；请自行训练导出，或从团队取得配套产物。ONNX、同名 JSON 元数据和 YAML 配置须一起使用，运行时将示例路径替换为实际存放位置。个人也可放在 `export/` 下，并通过 `.git/info/exclude` 添加 `/export/`，仅在本机忽略该目录。

键盘操作：方向键调整前后速度与转向，`Z`/`X` 调整横移，`Enter` 将速度指令归零，`9` 施加随机推搡，`Delete` 复位，`Home` 切换相机跟随。`--keyboard` 需要图形窗口，不能与 `--headless` 同用；无窗口运行可添加 `--headless --seconds 10 --command 0.5 0 0`。场景切换和碰撞修复说明见 [仿真说明](docs/simulation.md)。

## 服务器训练与导出

服务器使用独立 uv 环境 `.venv-train`，固定 Python 3.11、Isaac Lab 2.2.1、Isaac Sim 5.0.0 与 PyTorch 2.7/cu128。从仓库根目录执行：

```bash
bash training/setup_server.sh
bash training/run.sh --check-only           # 8个环境、一次真实Isaac/PPO迭代
bash training/run.sh --num_envs 64 --max_iterations 10
# 检查成功后，按GPU显存扩大规模
bash training/run.sh --num_envs 4096
# 导出；替换实际目录和检查点
.venv-train/bin/python training/scripts/export_policy.py logs/rsl_rl/as2w_flat/RUN_DIRECTORY/CHECKPOINT.pt --output exports/as2w/policy.onnx
```

双卡共同训练同一个策略（从仓库根目录执行，建议在 tmux 会话中运行）：

```bash
bash training/run_distributed.sh --check-only
# 每卡 2048 个环境，总计 4096；先完成短测再正式训练
bash training/run_distributed.sh --num_envs 2048 --max_iterations 20 --run_name dual_gpu_check
bash training/run_distributed.sh --num_envs 2048 --max_iterations 4000 --run_name dual_gpu_flat
```

`--num_envs` 为每张 GPU 的环境数，设备自动分配，无需额外设置 `--device`。双卡权重沿用原回放和导出格式；支持范围、恢复方式与验收命令见[训练说明](docs/training.md#双卡同步训练)。

服务器安装、真实 Isaac/PPO 检查及平地正式训练已由成员在 RTX 5000 Ada 上验收。其他服务器仍应先运行 `--check-only`，再按显存扩大规模。服务器须具备兼容 Isaac Sim 的 NVIDIA GPU 与驱动，完整前提、版本约束和回放命令见 [训练说明](docs/training.md)。本地 `.venv` 用于 MuJoCo/部署，两套环境独立。

策略采用 57 维观测、16 维动作（12 个腿位置偏移 + 4 个轮速），策略周期为 20 ms；关节顺序、动作缩放、裁剪与滤波由 `deploy/configs/as2w.yaml` 统一定义。每次训练在 `params/deploy.yaml` 保存快照，导出读取该快照；使用策略时须加载随模型导出的配置，不能随意替换为当前仓库配置。

## Python 实机部署

先按交付资料填写独立硬件配置并安装 SDK。默认只接收状态与推理，不创建电机指令发布器：

```bash
uv run --locked python deploy/sim_to_real.py --policy exports/as2w/policy.onnx --config exports/as2w/policy.yaml --hardware deploy/configs/hardware.local.yaml --interface ROBOT_INTERFACE
```

当前模板中的电机映射、控制模式等未确认，程序会在 SDK 初始化前拒绝运行。只有硬件参数核实、原厂运控按交付流程释放后，才能使用 `--execute`。具体模式、保护与限制见 [部署说明](docs/deployment.md)。实机 SDK、控制周期与电机指令发送尚未在真实机器人上验收。

## 当前验证范围

- 离线检查：模型资源、关节映射、策略契约、部署数值与 MuJoCo 回归测试；CPU PPO 更新、检查点保存和 ONNX 导出链路。
- 成员训练记录：`flat_dr_sustained_4000` 完成 4000 轮，`time_out = 0.996`、`base_contact = 0.004`、`hip_contact = 0.000`，三轴速度课程均达到 `1.0`。
- 成员 Sim2Sim 记录：完成前进、后退、横移、转向，以及持续横拽 `80 N + 6 N·m`（1.5 s）后松手的平地验收；完整指标、权重路径和 SHA256 见 [实验记录](docs/experiments/2026-12-03-flat-dr-sustained.md)。
- 待验证：复杂地形通过率、实机动力学与硬件映射、真实控制周期及电机控制。当前仿真结果不代表实机验收通过。

运行离线验证：`uv run --locked python -m pytest tests -q`。团队文档的全部相对路径和命令均以仓库根目录为基准，仓库可克隆到任意位置。

与 fan-ziqi 的 robot_lab + rl_sar 中轮足功能的逐项对照见 [AS2W 完整性对照](docs/comparison.md)。范围限定 AS2W，不扩展人形、机械臂或舞蹈任务。
