# Unitree AS2W

AS2W 轮足机器人的 Isaac Lab 强化学习训练、ONNX 导出、MuJoCo 验证与 Python 实机部署项目。源码和机器人资源均在仓库内，不依赖相邻参考仓库或 Git 子模块。

已完成单卡平地训练、双卡同步 PPO、ONNX 导出、平地 Sim2Sim 与 C++ 电机内环 PD 平地 Sim2Real 全向行走验收，记录见 [单卡与 Sim2Sim](docs/experiments/2026-12-03-flat-dr-sustained.md)、[双卡训练](docs/experiments/2026-12-08-dual-gpu-ppo.md)、[平地 Sim2Real](docs/experiments/2026-12-12-sim2real-motor-pd.md)。复杂地形与机载脱线部署尚待验收。

## 本地仿真

需要 [uv](https://docs.astral.sh/uv/getting-started/installation/)，本地环境使用 Python 3.12。在仓库根目录执行：

```bash
uv sync --locked
# 无需策略或 GPU：检查模型、契约与数值
.venv/bin/python training/scripts/preflight.py
.venv/bin/python -m pytest tests -q -m "not sdk"
# 无策略接触测试；有桌面时去掉 --headless 打开窗口
.venv/bin/python deploy/sim_to_sim.py --passive --headless --seconds 5
```

以上离线检查不启动 DDS。SDK 集成测试使用 `-m sdk` 单独运行，需可用的 SDK / CycloneDDS 环境。

运行已导出的策略：

```bash
.venv/bin/python deploy/sim_to_sim.py \
  --policy exports/as2w/policy.onnx --config exports/as2w/policy.yaml --keyboard
```

权重和导出产物不随 Git 分发，须自行训练或取得团队产物。`policy.onnx`、`policy.yaml`、`policy.json` 必须来自同一次导出；示例路径替换为实际位置。键盘操作、无头运行和地形切换见 [仿真说明](docs/simulation.md)。

## 服务器训练

需要 Linux x86_64、兼容 Isaac Sim 的 NVIDIA RTX GPU 与驱动、git、uv。安装脚本创建独立 Python 3.11 环境 `.venv-train`，固定 Isaac Lab 2.2.1 / Isaac Sim 5.0.0 / PyTorch 2.7 cu128。

```bash
bash training/setup_server.sh
# 单卡：先短测，再按显存扩大环境数
bash training/run.sh --check-only
bash training/run.sh --num_envs 4096 --max_iterations 4000
# 双卡：--num_envs 为每卡环境数
bash training/run_distributed.sh --num_envs 2048 --max_iterations 4000
```

回放与导出（替换运行目录和检查点）：

```bash
.venv-train/bin/python training/scripts/play.py --load_run RUN_DIRECTORY --checkpoint CHECKPOINT.pt
.venv-train/bin/python training/scripts/export_policy.py \
  logs/rsl_rl/as2w_flat/RUN_DIRECTORY/CHECKPOINT.pt --output exports/as2w/policy.onnx
```

恢复训练、版本约束和算法验收见 [训练说明](docs/training.md)。策略为 57 维观测、16 维动作、20 ms 周期；训练保存配置快照，导出后使用随模型生成的配置。

## 项目结构

| 目录 | 内容 |
|---|---|
| `training/as2w_tasks/` | AS2W 资产、平地任务、观测、动作与奖励 |
| `training/loco_rl/`、`training/loco_rl_distributed/` | 单卡 PPO 与已验收的双卡适配 |
| `training/scripts/` | 训练、回放、导出、资源与算法检查 |
| `as2w_model/` | 厂家原始 `as2w_real.urdf`、仿真 `as2w_sim.urdf`、MJCF 与网格 |
| `deploy/` | 共用策略运行时、MuJoCo / SDK 仿真、C++ 硬实时实机控制器、遥控切换守护与配置 |
| `docs/experiments/` | 训练、仿真与硬件实验记录 |

实机参数、SDK 安装、DDS 仿真与 Python 部署见 [部署说明](docs/deployment.md)；完整的 **C++ 编译、电机内环 PD 五阶段实机流程及遥控器切换原厂 AI/自研 RL 运控** 见 [Sim2Real 实机部署指南](docs/sim2real.md)。实机硬件参数须按交付资料与只读测量核实后写入本地 `hardware.local.yaml`。

模型依据见 [模型记录](docs/model.md)，源码来源与许可证见 [框架说明](docs/framework.md)、[逐文件记录](docs/imported-files.json) 和 `licenses/`。
