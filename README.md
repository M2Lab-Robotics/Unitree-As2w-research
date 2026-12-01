# Unitree-As2w-research

M2Lab 的 AS2W 轮足运动控制项目。结合 robot_lab、rl_sar 和 LocoWheeledLegged，将需要的源码直接放入本仓库，维护自己的训练、MuJoCo sim-to-sim 和 Python sim-to-real 模块。

## 三个模块

```text
training/
  as2w_tasks/          从上游适配的 AS2W 资产、任务、观测、动作、奖励与地形
  loco_rl/            从 LocoWheeledLegged 复制的 PPO、网络、存储与 runner
  scripts/train.py    强化学习训练
  scripts/play.py     Isaac Lab 策略回放
  scripts/export_policy.py  导出 ONNX、配置和校验元数据
deploy/
  common/             两种部署共用的观测、推理、滤波、PD 和遥控器模块
  configs/as2w.yaml    统一策略契约与仿真参数
  configs/hardware.example.yaml  实机参数模板，默认未验证
  sim_to_sim.py       在 MuJoCo 中运行导出的策略
  sim_to_real.py      Python SDK 状态接收、影子推理与受控指令发送
as2w_model/            厂家 URDF/STL 及项目 MJCF 场景
licenses/             复制源码对应的上游许可证文本
```

没有 Git 子模块，也不依赖电脑上的相邻 robot_lab、rl_sar 或 LocoWheeledLegged 目录。来源和修改范围见 [框架说明](docs/framework.md) 与 [逐文件来源记录](docs/imported-files.json)。

## 本地环境与 sim-to-sim

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，在仓库根目录执行：

```bash
git clone https://github.com/M2Lab-Robotics/Unitree-As2w-research.git
cd Unitree-As2w-research
uv sync --locked
uv run --locked python deploy/sim_to_sim.py --policy exports/as2w/policy.onnx --config exports/as2w/policy.yaml --seconds 10
```

`exports/as2w/` 是训练完成后导出产物的示例位置，当前没有提供训练好的 AS2W 策略。ONNX、同名 JSON 元数据和 YAML 配置须一起使用。没有策略时，可运行 `uv run --locked python deploy/sim_to_sim.py --passive --seconds 5` 查看重力与接触表现。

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

安装入口与 CPU PPO/导出检查已补齐，服务器 GPU 引擎验收尚未执行。服务器须具备兼容 Isaac Sim 的 NVIDIA GPU 与驱动，完整前提、版本依据和回放命令见 [训练说明](docs/training.md)。本地 `.venv` 用于 MuJoCo/部署，两套环境独立。

## Python 实机部署

先按交付资料填写独立硬件配置并安装 SDK。默认只接收状态与推理，不创建电机指令发布器：

```bash
uv run --locked python deploy/sim_to_real.py --policy exports/as2w/policy.onnx --config exports/as2w/policy.yaml --hardware deploy/configs/hardware.local.yaml --interface ROBOT_INTERFACE
```

当前模板中的电机映射、控制模式等未确认，程序会在 SDK 初始化前拒绝运行。只有硬件参数核实、原厂运控按交付流程释放后，才能使用 `--execute`。具体模式、保护与限制见 [部署说明](docs/deployment.md)。本次没有连接实机或发送电机指令。

## 当前验证范围

- 本地：资源路径、URDF/MJCF 16关节的名称/层级/轴向/原点/腿限位检查通过；部署与MuJoCo测试通过；合成张量环境完成CPU PPO更新、检查点保存和ONNX导出加载。
- 待验证：服务器Isaac训练、AS2W物理训练检查点导出、实际 AS2W 策略效果、实机控制周期与电机控制。
- 模型初始前大腿与机身的碰撞重叠仍存在，见 [接触测试记录](docs/simulation.md)，不能把数值测试通过当作模型或策略验收。

运行离线验证：`uv run --locked python -m pytest tests -q`。团队文档的全部相对路径和命令均以仓库根目录为基准，仓库可克隆到任意位置。

与 fan-ziqi 的 robot_lab + rl_sar 中轮足功能的逐项对照见 [AS2W 完整性对照](docs/comparison.md)。范围限定 AS2W，不扩展人形、机械臂或舞蹈任务。
