# 训练、回放与导出

日常训练建议从 [实验配置与统一入口](../experiments/README.md) 开始。下文列出底层脚本，适用于旧实验、恢复训练和独立调试。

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
bash training/run.sh --num_envs 4096 --max_iterations 4000 --run_name flat
# 恢复；RUN_DIRECTORY 是 logs/rsl_rl/as2w_flat/ 下的运行目录名
bash training/run.sh --num_envs 4096 --max_iterations 1000 \
  --resume --load_run RUN_DIRECTORY --checkpoint CHECKPOINT.pt
```

日志、检查点和 `params/` 配置快照保存在 `logs/rsl_rl/as2w_flat/`。`--max_iterations` 表示本次训练轮数；恢复时重建仿真环境，不恢复机器人状态或随机数序列。

## 多卡同步训练

```bash
# 每卡 8 个环境、2 次真实 Isaac/PPO 更新
bash training/run_distributed.sh --check-only
# 每卡 2048，共 4096 个环境（--nproc N 优先于 NPROC_PER_NODE）
bash training/run_distributed.sh --nproc 2 --num_envs 2048 --max_iterations 4000 --run_name dual_gpu_flat
bash training/run_distributed.sh --nproc 2 --num_envs 2048 --max_iterations 1000 \
  --resume --load_run RUN_DIRECTORY --checkpoint CHECKPOINT.pt
```

此入口使用 torchrun，默认两个进程，可通过前置 `--nproc N`（推荐，由 `as2w.py --gpus N` 自动传递）或 `NPROC_PER_NODE` 指定 GPU 数量；保留 `CUDA_VISIBLE_DEVICES`，由 `LOCAL_RANK` 分配可见设备。`as2w.py`（`train / play`）、`training/run.sh` 和 `training/run_distributed.sh` 均会自动非重复注入 `.deps/host-libs/usr/lib/x86_64-linux-gnu`（`LD_LIBRARY_PATH`）与 `.deps/runtime`（`XDG_RUNTIME_DIR`），确保 `libGLU.so.1` 等依赖可用。不要额外传 `--device` 或 `agent.device`。`--num_envs` 为每卡数量，比较速度时需保持全局环境数相同。Ctrl+C 终止整个 torchrun 任务。

每卡独立采样，更新前同步初始参数、全局优势统计、自适应 KL 学习率和策略梯度（`RoughActorCritic` 模式下不再对零梯度估计器参数做多余 NCCL 同步）；`PPO` 默认关闭 Critic 价值硬截断（`clip_value_min/max=None`）；仅 rank 0 写日志与检查点，终端会同步打印 `Learning rate`、`Velocity est. loss` 与 `Swap loss`。单卡与多卡续训现已统一从检查点的下一轮（`iter + 1`）开始，且仅在加载优化器（未传 `--reset_optimizer`）时沿用检查点里的自适应学习率。检查点共用回放和导出接口。

当前多卡支持 AS2W 前馈 ActorCritic / HistoryActorCritic / RoughActorCritic、无经验归一化、无 RND / 对称增强及 TensorBoard。双 RTX 3090 的通信、训练、恢复、日志与导出已验收，具体结果见 [双卡记录](experiments/2026-12-08-dual-gpu-ppo.md)。

## 六卡全地形续训

`him-allterrain` 使用独立任务、10×10 m 地形和日志目录；配置、课程与指标说明见 [全地形实验](../experiments/him-allterrain/README.md)。在有可用 NVIDIA 驱动且选定空闲卡后执行：

```bash
tmux new-session -d -s as2w-allterrain -c "$PWD" \
  bash -o pipefail -c 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 bash training/resume_allterrain_6gpu.sh 2>&1 | tee outputs/allterrain_v2_6gpu.log'
tmux set-option -t as2w-allterrain remain-on-exit on
tmux attach -t as2w-allterrain
```

`training/resume_allterrain_6gpu.sh` 统一委托给 `as2w.py train --exp him-allterrain --gpus 6 ... --reset-optimizer`（默认从 `model_6750.pt` 续训，`experiments/him-allterrain/config.yaml` 为唯一超参来源）。共 6144 个环境，每 250 轮保存一次检查点，日志写入 `logs/rsl_rl/him-allterrain/`。恢复仿真时地形课程从最低级重新开始；可通过 `RESUME_EXP`、`RESUME_RUN`、`RESUME_CKPT`、`RUN_NAME` 环境变量或追加 `as2w.py train` 参数覆盖。已有同名 tmux 会话时使用 attach，Ctrl+B、D 脱离会话后训练继续。

约 15% 的环境固定在平地练习站立，30% 固定练习平地移动，55% 练习复杂地形移动；每卡实际分配为 154/307/563。站立、平地姿态奖励分别约束相应分组；课程仅对复杂地形组做升降级，并按地形、角色和每步真实指令模式（含 `tracking/stop`）分项上报。`AS2W-AllTerrain-HIM-Play-v0` 将 `standing_fraction` 设为 `0.0`，保证默认单环境回放也能接收到移动指令。对比新旧检查点时请使用固定难度、固定五组指令与相同种子的 `training/scripts/eval_allterrain.py`。

`--resume_experiment` 可独立选择来源实验；默认 `--resume` 会恢复全部权重、PPO 优化器、估计器优化器和 `iter + 1`；追加 `--reset_optimizer` 时只加载全部模型与估计器权重，重置优化器动量并使用新配置的初始学习率（当前 `0.0005`）和熵系数（`0.005`）。`--pretrained` 仍表示只加载 actor。

## 回放与导出

```bash
# 默认 AS2W-Flat-Play-v0，1 个环境；关闭窗口退出
.venv-train/bin/python training/scripts/play.py --load_run RUN_DIRECTORY --checkpoint CHECKPOINT.pt
# 无头回放 500 个策略步；录视频使用 --video --video_length 200
.venv-train/bin/python training/scripts/play.py --load_run RUN_DIRECTORY \
  --checkpoint CHECKPOINT.pt --headless --steps 500
.venv-train/bin/python training/scripts/export_policy.py \
  logs/rsl_rl/as2w_flat/RUN_DIRECTORY/CHECKPOINT.pt --output exports/as2w/policy.onnx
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
