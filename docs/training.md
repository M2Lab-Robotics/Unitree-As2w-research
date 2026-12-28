# 训练、回放与导出

当前主线是 [CTS v2 单阶与三阶实验](../experiments/README.md)。`python as2w.py list` 只显示当前配置对应的实验、训练和导出记录。使用 `python as2w.py list --all` 查看[归档实验](../experiments/archive/README.md)、历史训练和外部策略。底层训练默认使用 A0，回放默认使用 v2 单阶。复现旧平地模型时显式传入对应的 `--task`。六卡续训脚本和说明已移至归档。

## CTS v2 训练与恢复

先确认 A0 和 A1 的实验名、卡数、每卡环境数和预算，以下命令只预览。

```bash
python as2w.py --dry-run train --exp cts-v2-step-a0 --gpus 2 --iterations 30
python as2w.py --dry-run train --exp cts-v2-step-a1 --gpus 2 --iterations 30
```

从 v2 检查点续训时应保留原来的 GPU 数量、每卡环境数和地形配置。若主动重建课程，在 `--ckpt` 后加 `--reset-curriculum` 并记录原因。课程重建与重置优化器 `--reset-optimizer` 是两个独立选项。恢复课程不恢复旧的物理轨迹。

所有命令从仓库根目录执行。

## 改训练时从哪里入手

| 要改什么 | 文件 |
|---|---|
| 组装平地任务、设定物理步长、配置回放 | [locomotion_env_cfg.py](../training/as2w_tasks/config/as2w/locomotion_env_cfg.py) |
| 混合地形、稳定越阶与全地形任务配置 | [rough_cfg.py](../training/as2w_tasks/config/as2w/rough_cfg.py)、[stable_cfg.py](../training/as2w_tasks/config/as2w/stable_cfg.py)、[all_terrain_cfg.py](../training/as2w_tasks/config/as2w/all_terrain_cfg.py) |
| 地形、机器人和传感器 | [scene_cfg.py](../training/as2w_tasks/config/as2w/scene_cfg.py) |
| 观测顺序与噪声 | [observations_cfg.py](../training/as2w_tasks/config/as2w/observations_cfg.py) |
| 腿位置与轮速度的动作映射 | [actions_cfg.py](../training/as2w_tasks/config/as2w/actions_cfg.py) |
| 奖励项与权重 | [rewards_cfg.py](../training/as2w_tasks/config/as2w/rewards_cfg.py) |
| 域随机化、复位与推扰 | [randomization_cfg.py](../training/as2w_tasks/config/as2w/randomization_cfg.py) |
| 速度指令与课程 | [commands_cfg.py](../training/as2w_tasks/config/as2w/commands_cfg.py)、[curriculum_cfg.py](../training/as2w_tasks/config/as2w/curriculum_cfg.py) |
| 提前结束回合的条件 | [terminations_cfg.py](../training/as2w_tasks/config/as2w/terminations_cfg.py) |
| 网络结构与 PPO 默认参数 | [actor_critic.py](../training/loco_rl/modules/actor_critic.py)、[history_actor_critic.py](../training/loco_rl/modules/history_actor_critic.py)、[rsl_rl_ppo_cfg.py](../training/as2w_tasks/config/as2w/agents/rsl_rl_ppo_cfg.py) |
| rollout、PPO 更新与跨进程同步 | [on_policy_runner.py](../training/loco_rl/runners/on_policy_runner.py)、[ppo.py](../training/loco_rl/algorithms/ppo.py)、[distributed.py](../training/loco_rl/distributed.py) |

`training/as2w_tasks/mdp/` 放的是奖励、观测等函数的实现，`training/as2w_tasks/config/as2w/` 决定任务启用哪些函数以及传什么参数。

## 环境

训练使用独立 `.venv-train`，与本地 MuJoCo / 部署的 `.venv` 分离。

| 组件 | 固定版本 |
|---|---|
| Python / NumPy | 3.11 / 1.26.0 |
| PyTorch / torchvision | 2.7.0 / 0.22.0，cu128 |
| Isaac Sim | 5.0.0，all/extscache |
| Isaac Lab | 2.2.1，提交 `c91a125c73c8b574878419a9583afc0b63b99f0a` |
| rsl-rl-lib | 2.3.3，仅用于 Isaac Lab 包装器 |

需要 Linux x86_64、兼容 Isaac Sim 的 NVIDIA RTX GPU 和驱动、git、uv，以及访问 GitHub、PyTorch 和 NVIDIA 软件源的网络。CUDA 可用不等于支持 Isaac Sim；GPU 还需具备 RT Core。安装不修改系统驱动。

```bash
bash training/setup_server.sh
bash training/run.sh --check-only
```

安装脚本将固定版 Isaac Lab 放在 `.deps/IsaacLab`，按 `training/constraints.txt` 和 `training/requirements.txt` 安装依赖，并把实际包版本保存为 `.deps/training-installed.txt`。这些文件固定核心基线，不是全量传递依赖锁。首次启动 Isaac Sim 需处理 NVIDIA 许可，模型转换和着色器编译可能较慢。

## 单卡

```bash
# 8 个环境、1 次真实 Isaac/PPO 更新
bash training/run.sh --check-only
# 按显存逐步扩大
bash training/run.sh --num_envs 64 --max_iterations 10
bash training/run.sh --num_envs 2048 --max_iterations 1500 --run_name baseline
# 恢复；RUN_DIRECTORY 是 logs/rsl_rl/cts-v2-step-a0/ 下的运行目录名
bash training/run.sh --num_envs 2048 --max_iterations 500 \
  --resume --load_run RUN_DIRECTORY --checkpoint CHECKPOINT.pt
```

日志、检查点和 `params/` 配置快照保存在 `logs/rsl_rl/cts-v2-step-a0/`。`--max_iterations` 表示本次训练轮数；恢复时重建仿真环境，不恢复机器人状态或随机数序列。

## 多卡同步训练

```bash
# 每卡 8 个环境、2 次真实 Isaac/PPO 更新
bash training/run_distributed.sh --check-only
# 每卡 2048，共 4096 个环境（--nproc N 优先于 NPROC_PER_NODE）
bash training/run_distributed.sh --nproc 2 --num_envs 2048 --max_iterations 1500 --run_name baseline
bash training/run_distributed.sh --nproc 2 --num_envs 2048 --max_iterations 500 \
  --resume --load_run RUN_DIRECTORY --checkpoint CHECKPOINT.pt
```

此入口使用 torchrun，默认两个进程，可通过前置 `--nproc N`（推荐，由 `as2w.py --gpus N` 自动传递）或 `NPROC_PER_NODE` 指定 GPU 数量；保留 `CUDA_VISIBLE_DEVICES`，由 `LOCAL_RANK` 分配可见设备。`as2w.py`（`train / play`）、`training/run.sh` 和 `training/run_distributed.sh` 均会自动非重复注入 `.deps/host-libs/usr/lib/x86_64-linux-gnu`（`LD_LIBRARY_PATH`）与 `.deps/runtime`（`XDG_RUNTIME_DIR`），确保 `libGLU.so.1` 等依赖可用。不要额外传 `--device` 或 `agent.device`。`--num_envs` 为每卡数量，比较速度时需保持全局环境数相同。Ctrl+C 终止整个 torchrun 任务。

每卡独立采样，更新前同步初始参数、全局优势统计、自适应 KL 学习率和策略梯度（`RoughActorCritic` 模式下不再对零梯度估计器参数做多余 NCCL 同步）；`PPO` 默认关闭 Critic 价值硬截断（`clip_value_min/max=None`）；仅 rank 0 写日志与检查点，终端会同步打印 `Learning rate`、`Velocity est. loss` 与 `Swap loss`。单卡与多卡续训现已统一从检查点的下一轮（`iter + 1`）开始，且仅在加载优化器（未传 `--reset_optimizer`）时沿用检查点里的自适应学习率。检查点共用回放和导出接口。

当前多卡支持 ActorCritic / HistoryActorCritic / RoughActorCritic / CTSActorCritic、无经验归一化、无 RND / 对称增强及 TensorBoard。旧平地实验在双 RTX 3090 上的通信、训练、恢复、日志与导出已验收，具体结果见 [双卡记录](experiments/2026-12-08-dual-gpu-ppo.md)。

## 回放与导出

```bash
# 默认 AS2W-CTS-V2-Step-Play-v0，1 个环境；关闭窗口退出
.venv-train/bin/python training/scripts/play.py --load_run RUN_DIRECTORY --checkpoint CHECKPOINT.pt
# 无头回放 500 个策略步；录视频使用 --video --video_length 200
.venv-train/bin/python training/scripts/play.py --load_run RUN_DIRECTORY \
  --checkpoint CHECKPOINT.pt --headless --steps 500
.venv-train/bin/python training/scripts/export_policy.py \
  logs/rsl_rl/cts-v2-step-a0/RUN_DIRECTORY/CHECKPOINT.pt --output exports/as2w/policy.onnx
```

导出读取检查点旁的 `params/deploy.yaml`，生成 `policy.onnx`、`policy.yaml` 和含 SHA256 的 `policy.json`，并比较 PyTorch / ONNX 输出。支持无经验归一化的单帧 MLP 和六帧历史编码策略。历史策略的帧数、帧序和复位初始化方式记录在 `policy.json`，三份产物一起使用。

## 策略契约

`deploy/configs/as2w.yaml` 是训练契约来源，每次训练保存快照：

- 关节顺序：FR、FL、RR、RL 各 hip/thigh/calf，之后四个 foot 轮关节。
- 单帧 57 维输入由机身角速度 3、重力方向 3、指令 3、相对关节位置 16（轮位置置零）、关节速度 16、上一步原始动作 16 组成。历史策略按最新到最旧拼接六帧。
- 16 维输出：12 个腿位置偏移、4 个轮速。原始动作先滤波，再缩放并限幅。
- 策略周期 20 ms；训练物理步 5 ms × 4，MuJoCo 物理步 2 ms × 10。

训练与回放会检查引擎解析出的维度、关节/观测顺序、默认姿态和周期。修改观测、动作或滤波定义后需重新训练与导出。平地实验结果见 [平地记录](experiments/2026-12-03-flat-dr-sustained.md)。

## 算法检查（无需 Isaac 引擎）

日常资源和离线回归命令见 [README](../README.md)。以下检查使用完整训练环境，仅在修改 PPO / 导出链路后运行：

```bash
.venv-train/bin/python training/scripts/check_ppo.py
# 两个 CPU 进程；output 使用新的目录
.venv-train/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 \
  training/scripts/check_distributed.py --cpu --output /tmp/as2w-dist-check
```

去掉 `--cpu` 可验收双 GPU / NCCL。这些检查验证算法、同步、恢复与导出，不替代 Isaac 物理训练或实机验收。
