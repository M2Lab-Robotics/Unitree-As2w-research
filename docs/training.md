# 强化学习训练与导出

## 服务器环境与安装

训练使用本仓库 `training/as2w_tasks` 和 `training/loco_rl` 的实际源码。安装脚本用 uv 创建独立 `.venv-train`，不依赖笔记本环境，也不使用根目录的 Python 3.12 部署环境。

| 组件 | 固定基线 |
| --- | --- |
| Python | 3.11 |
| NumPy | 1.26.0 |
| PyTorch / torchvision | 2.7.0 / 0.22.0，cu128 |
| Isaac Sim | 5.0.0，含 all/extscache |
| Isaac Lab | 2.2.1，提交 `c91a125c73c8b574878419a9583afc0b63b99f0a` |
| rsl-rl-lib | 2.3.3，用于 Isaac Lab 包装器；学习使用本仓库 loco_rl |

版本依据 [Isaac Lab 固定提交的官方安装文档](https://github.com/isaac-sim/IsaacLab/blob/c91a125c73c8b574878419a9583afc0b63b99f0a/docs/source/setup/installation/pip_installation.rst)。上游 LocoWheeledLegged README 的 Sim 版本文字不作为安装依据。`training/constraints.txt` 固定核心兼容版本，`training/requirements.txt` 固定补充依赖；这不是全量传递依赖锁。每次安装会保存 `.deps/training-installed.txt` 供记录服务器实际依赖。

服务器准备 Ubuntu 22.04/24.04、Linux x86_64、NVIDIA 驱动、git、uv，以及可访问 GitHub、PyTorch 和 NVIDIA Python 软件源的网络。GPU 需支持 Isaac Sim 的 RTX/RT Core 要求，不能仅根据 CUDA 可用判断兼容；A100/H100 这类无 RT Core 的 GPU 不在官方支持范围，见 [NVIDIA 系统要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)。驱动需同时满足 Sim 5.0 与 PyTorch cu128；脚本不安装系统驱动，CUDA 内核检查与实际引擎启动共同验收。

在服务器克隆本仓库后执行：

```bash
git clone https://github.com/M2Lab-Robotics/Unitree-As2w-research.git
cd Unitree-As2w-research
bash training/setup_server.sh
bash training/run.sh --check-only
```

脚本会把固定版 Isaac Lab 引擎安装到 `.deps/IsaacLab`，AS2W 训练代码、奖励和策略模块仍全部来自本仓库。首次启动 Isaac Sim 时请阅读并按提示处理 NVIDIA 许可；首次导入 URDF 和编译着色器可能较慢。无图形桌面时使用脚本自带的 `--headless`。

`--check-only` 会实际创建 8 个 AS2W 环境、检查引擎解析出的关节/观测映射，然后完成一次 PPO 迭代，保存检查点到 `logs/rsl_rl/as2w_flat/*_server_check/`。它是服务器训练验收，会更新测试权重；成功后再扩大训练规模：

```bash
bash training/run.sh --num_envs 64 --max_iterations 10
# 确认显存和运行情况后扩大并行数；4096 并非所有GPU都适合
bash training/run.sh --num_envs 4096
```

补充检查与回放（都从仓库根目录执行）：

```bash
# 无GPU也可核对模型资源与关节；需numpy、PyYAML
uv run --locked python training/scripts/preflight.py
# 不启动Isaac的CPU算法/导出检查；使用完整训练环境
.venv-train/bin/python training/scripts/check_ppo.py
# 替换实际运行目录与检查点
.venv-train/bin/python training/scripts/play.py --task AS2W-Flat-Play-v0 --num_envs 1 --load_run RUN_DIRECTORY --checkpoint CHECKPOINT.pt
```

当前任务基于平地 `AS2W-Flat-v0` 并已采用简化几何碰撞体（见 [仿真记录](simulation.md)）；`deploy/configs/as2w.yaml` 中将 `clip_actions` 放宽至 `[-4.0, +4.0]`（解锁轮速上限至 `±20 rad/s`，理论车速 `1.72 m/s`，保持 `5 Hz` 腿部低通滤波不变），奖励端收紧三轴速度跟踪 `std = 0.40`、强化 `y/yaw` 权重与 `joint_deviation_l2 = -0.45` / `hip_deviation_l2 = -0.2`，并新增腿部原始动作正则 `leg_action_l2`、轻度轮速正则 `wheel_joint_vel_l2` 及等长连杆轮轴前后偏置惩罚 `leg_fore_aft_l2 = -0.6`。现已开启完整 6 维平地 Sim2Real 域随机化（轮胎摩擦/低回弹、机身质量/质心/惯量、电机 `Kp/Kd` 增益、关节摩擦/转子惯量、`DelayedPDActuatorCfg` `0~15 ms` 执行延迟、全套观测噪声，以及“1/4 免推纯净子集 + 3/4 混合强扰动”：瞬时速度狠踹叠加 `0.1~2.0 s` 随机时长持续外力/力矩推拽 `Fx ±80 N / Fy ±70 N / Fz ±30 N / Tx,Ty ±6 N·m`）；复杂地形与实机标定将在后续分支逐步推进。

## 双卡同步训练

`training/loco_rl_distributed/` 由本地 `loco_rl` 的 PPO 与 runner 适配，复用原网络和 rollout storage。原单卡算法仍位于 `training/loco_rl/`，`training/run.sh` 继续使用单卡路径。分布式模式由 `torchrun` 为每张 GPU 启动一个进程：各卡独立采样，更新前平均梯度，再进行梯度范数裁剪；同时同步初始参数、全局优势均值/方差和自适应 KL 学习率。

从仓库根目录执行：

```bash
# 每卡 8 个环境、2 次真实 PPO 更新
bash training/run_distributed.sh --check-only
# 每卡 2048 个环境，总共 4096 个；先做短测
bash training/run_distributed.sh --num_envs 2048 --max_iterations 20 --run_name dual_gpu_check
# 正式训练，建议在 tmux 会话中运行
bash training/run_distributed.sh --num_envs 2048 --max_iterations 4000 --run_name dual_gpu_flat
```

`--num_envs` 是**每张卡**的环境数；每卡 4096 意味着总计 8192，PPO 每次更新的全局采样量也会翻倍。比较单卡与双卡速度时，应先保持全局环境数一致。两张卡共享 CPU 和系统内存，双卡不保证线性加速。脚本清除 `CUDA_VISIBLE_DEVICES` 的重编号影响，固定使用物理 GPU 0、1，设备由 `LOCAL_RANK` 自动指定；不要额外传 `--device` 或 `agent.device`。

仅 rank 0 写 TensorBoard、配置快照和检查点；各卡的损失及环境指标汇总，吞吐与采样步数按全局环境数记录。环境种子为基础种子加 rank。正常训练结束前会检查两卡参数完全一致。首次创建不同随机网络后，由 rank 0 广播同一初始参数。

恢复原单卡或双卡检查点：

```bash
bash training/run_distributed.sh --num_envs 2048 --max_iterations 1000 \
  --resume --load_run RUN_DIRECTORY --checkpoint CHECKPOINT.pt --run_name dual_gpu_resume
```

恢复从检查点记录的下一轮开始；`--max_iterations` 表示本次额外训练的轮数。保留模型、优化器和学习率，恢复仿真时会重建环境，并不恢复机器人状态或随机数序列。多卡检查点仍可由原 `play.py` 和 `export_policy.py` 读取，导出命令与单卡一致。多卡与单卡 runner 的迭代恢复行为不同：原单卡 runner 仍从检查点中的迭代号开始。

当前分布式支持范围为 AS2W 的前馈 ActorCritic、无经验归一化、无 RND/对称增强及 TensorBoard；不支持的配置会明确报错。各进程必须使用相同环境数量、rollout 长度与更新配置。任一进程异常时由 torchrun 终止同一训练的其他进程；在 tmux 中对 torchrun 按 Ctrl+C 可结束双卡训练。启动时的旧 GLU/Warp 告警需另行排查，本适配不改变系统依赖。

可重复的算法与通信验收（不启动 Isaac）：

```bash
# 两个 CPU 进程，检查梯度参考值、全局归一化、非有限梯度、PPO 同步、恢复及导出
.venv-train/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 \
  training/scripts/check_distributed.py --cpu --output /tmp/as2w-dist-cpu-check
# 两张 GPU / NCCL；每次使用新的输出目录
.venv-train/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 \
  training/scripts/check_distributed.py --output /tmp/as2w-dist-gpu-check
```

2026-12-08 本机双 RTX 3090 验收：CPU/Gloo 与双卡/NCCL 的梯度参考值、全局归一化、非有限梯度保护、模型/优化器/学习率同步、恢复训练、单一日志写入及 ONNX 导出均通过。真实 Isaac 任务每卡 2048 环境，共 4096 环境完成 20 次更新，累计 1,966,080 步，排除前 5 次更新的全局平均吞吐约 70,761 步/秒；随后从 `model_19.pt` 成功恢复并完成第 20、21 轮。测试仅验证运行与同步正确性，不代表策略收敛或双卡线性加速。当前主机生成的详细结果位于 `logs/distributed_validation_20261208/results.json`，日志与模型属于本机产物，不随 Git 分发。原有 18 项离线回归测试全部通过。

## 统一策略契约

`deploy/configs/as2w.yaml` 定义策略顺序：

- 关节：FR、FL、RR、RL，每腿 hip/thigh/calf；之后 FR、FL、RR、RL 的四个 foot 轮关节。
- 输入：机身角速度 3、重力方向 3、速度指令 3、相对关节位置 16、关节速度 16、上一步原始动作 16，合计 57；轮位置输入置零。
- 输出：12 个腿位置偏移 + 4 个轮速动作，合计 16。
- 周期：策略 0.02s；训练物理 0.005s × 4；MuJoCo 物理 0.002s × 10。
- EMA 低通先处理原始动作，再进行缩放和目标限幅；上一步动作观测使用原始网络输出。
- 本基线关闭经验归一化和多帧历史。服务器运行时需核对引擎实际解析的关节/观测顺序。

训练会在每次运行的 `params/deploy.yaml` 保存配置快照。算法、观测、滤波或动作定义改变后，需要新训练并重新导出，不能继续复用原有策略。

## 导出

```bash
.venv-train/bin/python training/scripts/export_policy.py logs/rsl_rl/as2w_flat/RUN_DIRECTORY/CHECKPOINT.pt --output exports/as2w/policy.onnx
```

导出器读取该检查点对应的 `params/deploy.yaml`，复用上游 actor 定义加载 `model_state_dict` 中的 actor 权重；只支持本项目无经验归一化的前馈 MLP。导出后比较 PyTorch 与 ONNX 的输出。

产物：`policy.onnx`、`policy.yaml`、`policy.json`。JSON 包含模型、配置和源检查点校验值。两种部署都需要与模型配套的配置，配置不匹配时拒绝加载。

已在 RTX 5000 Ada 服务器完成 4096 并行环境、4000 轮带 6 维域随机化与“1/4 免推子集 + 瞬时狠踹 + `0.1~2.0 s` 持续外力推拽”的平地正式训练（`flat_dr_sustained_4000`，`time_out = 0.996`、`base_contact = 0.004`、`hip_contact = 0.000`、三轴速度课程全部达到 `1.0`、`Train/mean_reward = 39.29`），并完成 `model_3999.pt` 至 ONNX 导出（PyTorch/ONNX 输出一致）与 MuJoCo 全向及持续硬拽 Sim2Sim 验收。复杂地形与实机硬件部署仍待后续验收。

## 训练与回放的一致性检查

环境创建后，程序检查引擎实际解析出的 57 维输入、观测项顺序、腿轮动作分组、关节排列、默认姿态和策略周期，发现与共享配置不一致会在学习或回放前报错。回放还检查运行目录中的 `params/deploy.yaml` 是否与当前配置一致，避免修改配置后静默加载旧策略。上述引擎一致性检查已在 RTX 5000 Ada 的实际 Isaac Lab 2.2.1 环境中验收通过。
