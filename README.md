# Unitree AS2W 轮足机器人研究

在 Isaac Lab 中训练策略，导出 ONNX 后用 MuJoCo 验证。实机使用独立的 C++ 控制器和遥控切换入口。

| 我想做什么 | 从哪里开始 |
|---|---|
| 了解历代网络架构、实验结果与训练经验 | [实验完整复盘](RETROSPECTIVE.md) |
| 查看当前实验 / 包含历史策略 | `python as2w.py list` / `python as2w.py list --all` |
| 回放策略、换地形 | [本地仿真](#本地仿真) |
| 复现纯本体盲走、比较主动收腿机制 | [CTS v2 实验入口](experiments/README.md) |
| 查阅旧实验配置 | [归档实验](experiments/archive/README.md) |
| 搭训练服务器、恢复训练 | [训练说明](docs/training.md) |
| 了解电机内环 PD、力矩控制及实机验收 | [Sim2Real 指南](docs/sim2real.md) |
| 查已有结果 | [平地训练与仿真](docs/experiments/2026-12-03-flat-dr-sustained.md) · [双卡训练](docs/experiments/2026-12-08-dual-gpu-ppo.md) · [平地实机](docs/experiments/2026-12-12-sim2real-motor-pd.md) |

## 本地仿真

所有命令都从仓库根目录运行。首次安装用 `uv sync --locked` 创建 Python 3.12 环境。已安装可选 SDK 时直接激活已有环境，重新同步会移除可选包。

```bash
source .venv/bin/activate
python as2w.py list --all
python as2w.py sim --help
```

权重单独分发。把同一次导出的 `policy.onnx`、`policy.yaml` 和 `policy.json` 放在同一目录。以下示例中的目录可换成 `list --all` 打印的路径。

```bash
# 平地基线，打开键盘控制窗口
python as2w.py sim exports/POLICY-10000 --scene flat

# 外部 HIMLoco 策略，在复杂地形前进 10 秒并打印仿真结果
python as2w.py sim exports/himloco/as2w_rough/model_6100 --scene rough --headless --seconds 10 --command 0.4 0 0
```

窗口中用 ↑ / ↓ 前后移动，← / → 转向，Z / X 横移，Enter 归零，Delete 复位。切换场景只影响回放地形。复杂地形策略的实机表现尚待验证。

没有权重也能检查模型和离线测试。

```bash
python training/scripts/preflight.py
python simulation/sim_to_sim.py --passive --headless --seconds 5
python -m pytest tests -q -m "not sdk"
```

## 服务器训练

训练服务器需要支持 Isaac Sim 的 NVIDIA RTX GPU。首次安装执行 `bash training/setup_server.sh`，它创建独立的 Python 3.11 环境。

```bash
source .venv-train/bin/activate
python as2w.py list
python as2w.py --dry-run train --exp cts-v2-step-a0 --gpus 2 --iterations 30
```

以上命令只预览双卡短训。当前研究以 [CTS v2 共识](agent/consensus/cts-v2-gait-v1.md) 的 A0/A1 为起点。完整训练、课程恢复、检查点选择和策略导出见 [实验操作示例](experiments/README.md)。

## 项目结构

| 目录 | 内容 |
|---|---|
| `as2w.py` | 常用命令入口，用 `--help` 查看参数 |
| `experiments/` | 当前实验每个目录一份配置，历史配置位于 `archive/` |
| `logs/rsl_rl/` | 每次训练的检查点和参数快照 |
| `policies/`、`exports/` | 新实验导出的策略、已有及外部策略 |
| `training/as2w_tasks/` | AS2W 资产、平地/单台阶/混合地形/稳定越阶/全地形任务、观测、动作与奖励 |
| `training/loco_rl/` | 单卡和多卡共用的 PPO、Runner、单帧/历史网络与存储 |
| `training/scripts/` | 训练、回放、导出、基准评测（`eval_stable.py` / `eval_allterrain.py`）、资源与算法检查 |
| `as2w_model/` | 厂家原始 `as2w_real.urdf`、仿真 `as2w_sim.urdf`、MJCF 与网格 |
| `deploy/` | C++ 实机控制器、遥控切换守护、共用配置与 Python 参考实现，见 [部署目录](deploy/README.md) |
| `simulation/` | MuJoCo 策略验证、Python / C++ DDS 仿真桥 |
| `tools/setup/` | 本地 SDK 安装脚本与依赖清单 |
| `docs/experiments/` | 训练、仿真与硬件实验记录 |

实机参数、SDK 安装、DDS 仿真与 Python 部署见 [部署说明](docs/deployment.md)；完整的 **C++ 编译、电机内环 PD 五阶段实机流程及遥控器切换原厂 AI/自研 RL 运控** 见 [Sim2Real 实机部署指南](docs/sim2real.md)。实机硬件参数须按交付资料与只读测量核实后写入本地 `hardware.local.yaml`。

模型依据见 [模型记录](docs/model.md)，源码来源与许可证见 [框架说明](docs/framework.md)、[逐文件记录](docs/imported-files.json) 和 `licenses/`。
