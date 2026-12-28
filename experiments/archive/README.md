# 归档实验操作记录

**命名规则**　以后的实验各种名称要简洁易懂，不要太复杂。实验、运行、指标和导出目录优先使用能说明用途的短名称，例如 `cts-vanilla`、`smoke`。参数、日期和硬件细节写入配置或运行记录。

**实验名**标识一组参数，**运行目录**标识一次训练，**检查点编号**标识这次训练保存到哪一轮。两次训练都可能生成 `model_500.pt`，导出目录因此保留运行目录名。

```text
experiments/archive/v1_flat_mlp/config.yaml                 训练前选择的参数
logs/rsl_rl/v1_flat_mlp/<运行目录>/                 每次启动训练生成
    params/agent.yaml                              实际使用的 PPO 和网络参数
    params/env.yaml                                实际使用的环境配置
    params/deploy.yaml                             本次训练对应的部署参数
    model_500.pt                                   模型和优化器状态
policies/v1_flat_mlp/<运行目录>/500/                导出后生成
    policy.onnx                                    推理模型
    policy.yaml                                    观测、动作、关节顺序与控制参数
    policy.json                                    校验摘要和输入输出维度
```

## 1. 从平地基线开始

在仓库根目录激活训练环境。以下单卡、双卡或多卡命令任选一条。双卡配置中每张卡有 2048 个环境，合计 4096 个。`--dual` 等价于 `--gpus 2`，任意多卡数量用 `--gpus N`（会自动向 `run_distributed.sh` 显式传 `--nproc N`，避免被环境变量 `NPROC_PER_NODE` 覆盖）。续训与微调统一使用 `--ckpt`、`--run`、`--resume-exp`、`--reset-optimizer`、`--pretrained` 和 `--run-name`。

```bash
source .venv-train/bin/activate
python as2w.py train --exp v1_flat_mlp
python as2w.py train --exp v1_flat_mlp --dual --num-envs 2048
python as2w.py train --exp him-allterrain --gpus 6 --ckpt 6750 --run <RUN> --reset-optimizer
```

[基线配置](v1_flat_mlp/config.yaml) 对应现有 AS2W 平地任务、单帧 MLP 和 PPO。默认 4000 轮用于新实验。历史权重的训练条件以各次记录和参数快照为准。命令行的 `--iterations` 和 `--num-envs` 优先于 YAML。省略的 PPO 参数取自 [算法默认配置](../../training/as2w_tasks/config/as2w/agents/rsl_rl_ppo_cfg.py)。

## 2. 回放、导出和复查

以下假定训练已保存 `model_500.pt`。短测时先查看实际保存的编号。

```bash
python as2w.py list --all
python as2w.py play --exp v1_flat_mlp --ckpt 500
python as2w.py export --exp v1_flat_mlp --ckpt 500
```

如果多个运行目录都有第 500 轮，命令会列出候选。给 `play` 或 `export` 加上 `--run 运行目录名` 选择其中一次。导出脚本自动读取旁边的 `params/deploy.yaml`。本地回放时将输出目录整体复制到本地项目，并用 `list` 查看路径。

```bash
source .venv/bin/activate
python as2w.py list --all
python as2w.py sim policies/v1_flat_mlp/运行目录名/500 --scene flat
```

旧训练记录仍按 [原训练脚本的路径和参数](../../docs/training.md) 回放和导出。已有的 `exports/` 策略目录可以直接传给 `sim`。

## 3. 只改一个变量

例如研究学习率时，复制一份实验目录，编辑新文件里的 `ppo.learning_rate`，再预览启动命令。

```bash
cp -r experiments/archive/v1_flat_mlp experiments/v1_low_lr
# 将 experiments/v1_low_lr/config.yaml 中的 learning_rate 改为 0.0005
python as2w.py --dry-run train --exp v1_low_lr
```

目录名可使用英文字母、数字、下划线和连字符。提交实验配置时记录对照组、修改项以及评估命令，结果写到 [实验记录](../../docs/experiments/)。

### 平地对照实验 `v2_flat_him`

[实验配置](v2_flat_him/config.yaml) 以 `v1_flat_mlp` 为对照，沿用平地任务的奖励、域随机化、动作映射、PPO 参数和训练轮数。六帧各 57 维的观测按最新到最旧排列。历史编码器用 `342 → 128 → 64 → 19` MLP 输出三维机身线速度估计和 16 维归一化隐变量。Actor 用最新帧、速度估计和隐变量输出 16 维动作，critic 用当前无噪声观测和仿真机身线速度。

速度估计由当前仿真真值监督，均方误差以权重 1 加入 PPO 总损失。编码器与 actor 联合优化，隐变量的梯度来自 PPO。TensorBoard 的 `Loss/velocity_estimation` 记录速度估计误差。此实验对照的是 HIMLoco 风格的历史编码与速度监督。

```bash
source .venv-train/bin/activate
python as2w.py train --exp v2_flat_him
# 双卡与基线使用相同的全局环境数
python as2w.py train --exp v2_flat_him --dual --num-envs 2048

python as2w.py play --exp v2_flat_him --ckpt 500
python as2w.py export --exp v2_flat_him --ckpt 500

source .venv/bin/activate
python as2w.py sim policies/v2_flat_him/运行目录名/500 --scene flat --headless --seconds 10 --command 0.4 0 0
```

评估时给基线策略用同样的平地场景、回放时长和速度指令。新策略的 ONNX 签名为 `[1,342] → [1,16]`，支持 Isaac Lab 检查点回放和 MuJoCo ONNX 回放。复位时首帧填满历史，随后每个策略步推进一帧。

### Isaac Lab 楼梯实验 `him-stairs`

[实验配置](him-stairs/config.yaml) 复用 `v2_flat_him` 的六帧网络、速度估计监督和 PPO 参数。Isaac Lab 生成四类楼梯，分别是宽、窄踏面的正金字塔和倒金字塔。从中央平台出发，正金字塔先下台阶，倒金字塔先上台阶。宽踏面进深 0.42 m、台阶高 0.04–0.16 m，窄踏面进深 0.28 m、台阶高 0.04–0.14 m。

训练地形采用八级难度，机器人从最低两级开始，按现有地形课程根据行进距离升降级。Isaac Lab 回放把四类楼梯固定在中等难度，使用四个环境可让每类楼梯各分配一台机器人。

```bash
source .venv-train/bin/activate
python as2w.py train --exp him-stairs
python as2w.py train --exp him-stairs --dual --num-envs 2048

# 将 500 替换为实际保存的检查点编号
python as2w.py play --exp him-stairs --ckpt 500 --num-envs 4
python as2w.py export --exp him-stairs --ckpt 500
```

### 低台阶上楼实验 `him-step`

[实验配置](him-step/config.yaml) 使用 `him-stairs` 的六帧本体观测和 Actor–Critic。机器人从距单级台阶 0.65 m 的位置出发，朝台阶以 0.20–0.35 m/s 直行。初始台阶高 4 cm，通过后逐级提高到 6、8、10 和 12 cm。每个车轮首次越过立面并在上层接地时获得奖励。四轮越阶且至少三轮接地时结束回合并升级，失败时退一级。

机身高度奖励使用机身到当地地面的相对高度，忽略无效射线。TensorBoard 的 `Curriculum/single_step/front_wheels_pass_rate` 和 `Curriculum/single_step/pass_rate` 分别记录已结束回合的累计前轮和四轮通过率。看通过率时一起看 `Curriculum/single_step/terrain_level`，区分首级学会与更高台阶通过。Isaac Lab 回放固定在 4 cm 台阶、0.30 m/s 的前进指令。

```bash
source .venv-train/bin/activate
python as2w.py train --exp him-step --num-envs 2048
python as2w.py play --exp him-step --ckpt 500 --num-envs 4
```

## 4. 需要改代码时从哪里读起

| 要改的内容 | 入口 |
|---|---|
| 任务名和对应的环境类 | [任务注册](../../training/as2w_tasks/config/as2w/__init__.py) |
| 速度指令、奖励、地形、域随机化 | [训练配置文件索引](../../docs/training.md#改训练时从哪里入手) |
| 单帧观测、关节顺序、动作缩放 | [部署参数](../../deploy/configs/as2w.yaml) 和 [训练校验](../../training/as2w_tasks/validation.py) |
| 网络和导出 | [单帧 ActorCritic](../../training/loco_rl/modules/actor_critic.py)、[历史 ActorCritic](../../training/loco_rl/modules/history_actor_critic.py) 和 [导出器](../../training/scripts/export_policy.py) |
| MuJoCo 主循环、接触与键盘 | [仿真主循环](../../simulation/runner.py) |
| 本地单帧、六帧推理与外部 HIMLoco 回放 | [AS2W 运行时](../../deploy/common/runtime.py) 和 [HIMLoco 回放](../../simulation/sim_himloco.py) |
| 实机控制与 SDK 仿真 | [部署目录](../../deploy/README.md) |

本地 AS2W 历史策略沿用本仓库的观测顺序和动作滤波。外部 HIMLoco 策略由其原有清单选择回放方式。实机控制器支持 57 维单帧策略。

### 混合地形直行实验 `him-rough` 和对照组 `mlp-rough`

[六帧盲控](him-rough/config.yaml) 与 [单帧 PPO](mlp-rough/config.yaml) 使用相同的 255 维特权 Critic、动作、奖励、地形和训练预算。六帧策略独立训练速度预测和 32 个原型的双向匹配，跨回合样本不参与估计器更新。导出只需历史编码器和 Actor。

每张卡默认 2048 个环境，双卡共 4096 个。指定物理卡时按服务器的 GPU UUID 选择，双卡脚本继承 CUDA_VISIBLE_DEVICES。

```bash
source .venv-train/bin/activate
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 0,4 --query-gpu=uuid --format=csv,noheader | paste -sd, -)
python as2w.py train --exp him-rough --dual
# 对照实验单独运行
python as2w.py train --exp mlp-rough --dual
python as2w.py play --exp him-rough --ckpt 500
```

地形按平地 15%、粗糙地面 15%、正负坡 10%、离散障碍 10%、宽上阶 20%、窄上阶 15%、下阶 15% 分配。指令为 0.4–0.75 m/s 直行。三级楼梯从 1 cm 升至 16 cm，四轮过末级至少 12 cm 后需要连续 8 个控制步保持稳定并至少三轮支撑。成功升一级，失败降一级。

查看 `Curriculum/lane/up_pass`、`down_pass` 及各高度累计通过率与尝试数，例如 `up_4cm` 和 `up_4cm_attempts`。没有尝试时记录为零。比较策略时使用相同高度和速度，区分上行与下行。估计器损失见 `Loss/velocity_estimation` 和 `Loss/swap`。

### 稳定直行、越阶和停车

[mlp-stable](mlp-stable/config.yaml) 使用现有 C++ 推理入口要求的单帧 57 维输入。[him-stable](him-stable/config.yaml) 使用 342 维历史输入，可在 Isaac Lab 和 Python MuJoCo 回放。两者共享地形、奖励、动作映射和训练用特权 Critic。每卡默认 1024 个环境。

```bash
source .venv-train/bin/activate
python as2w.py train --exp mlp-stable
python as2w.py play --exp mlp-stable --ckpt 500 --num-envs 20
python training/scripts/eval_stable.py "logs/rsl_rl/mlp-stable/${RUN:?请设置训练目录名 RUN}/model_500.pt" --height-cm 4 --num-envs 80
```

任务覆盖平地、粗糙面、双向坡面、离散障碍、宽窄上阶及下阶。起步前静置 0.45 秒，巡航指令 0.30–0.50 m/s，在前进 2.45 m 后发出减速停车指令。成功要求连续 0.5 秒姿态、方向、速度、支撑和停车位置达标。连续三次成功才升级，台阶高度 1、2、3、4、6、8 cm，最高级通过后重新采样难度。

TensorBoard 中查看 `Episode_Termination/unstable` 及 `Curriculum/lane/flat/`、`wide_up/`、`narrow_up/` 等各类地形的累计次数、通过率和每回合峰值的均值。固定高度评测脚本每个环境只统计第一回合，输出 `STABLE_EVAL`，记录各地形终止原因和实测最大值。默认速度 0.4 m/s、种子 42。不同高度对应同一课程中各自的坡面和障碍难度。

这些值是仿真训练参数。正式实机验证前还需对具体权重做跨仿真、控制器和硬件验证。任务只训练前进和停车，未覆盖倒退、横移或转弯指令。

### CTS 教师学生基线

[cts-vanilla](cts-vanilla/README.md) 使用双卡 4096 环境，按 3:1 分配教师和学生，导出纯学生策略。

### 全地形全向移动续训 `him-allterrain`

[实验配置](him-allterrain/config.yaml) 与 [详细说明](him-allterrain/README.md) 覆盖平地（15% 站立 + 30% 平地移动）、随机起伏、正/反坡面、离散障碍及宽/窄连续楼梯（10×10 m 地形块，8 级难度）。课程只对复杂地形组做升降级，按每步真实 `command_mode` 累计前进、倒退、横移、转向、混合和停稳六个模式的跟踪分。

`AS2W-AllTerrain-HIM-Play-v0` 将 `standing_fraction` 设为 `0.0`，避免默认单环境回放停在站立组。对比新旧检查点时使用固定地形、固定五组指令与相同种子的基准评估脚本：

```bash
source .venv-train/bin/activate
python as2w.py --dry-run train --exp him-allterrain --gpus 6 \
  --ckpt 6750 --run <RUN> --reset-optimizer --run-name v2_from6750
python as2w.py play --exp him-allterrain --ckpt 6750 --run <RUN>
CUDA_VISIBLE_DEVICES=<空闲卡号> .venv-train/bin/python training/scripts/eval_allterrain.py \
  logs/rsl_rl/him-allterrain/<RUN>/model_6750.pt --level 2 --num-envs 40 --seed 42
```

注：六帧 HIM 策略目前仅支持 Isaac Lab 与 Python MuJoCo 回放；实机 `deploy/` 链路保持 57 维单帧 MLP 契约，避免探索期反复改动部署代码。

## 归档示例：六卡全地形续训

`him-allterrain` 使用独立任务、10×10 m 地形和日志目录；配置、课程与指标说明见 [全地形实验](him-allterrain/README.md)。在有可用 NVIDIA 驱动且选定空闲卡后执行：

```bash
tmux new-session -d -s as2w-allterrain -c "$PWD" \
  bash -o pipefail -c 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 bash experiments/archive/him-allterrain/resume_allterrain_6gpu.sh 2>&1 | tee outputs/allterrain_v2_6gpu.log'
tmux set-option -t as2w-allterrain remain-on-exit on
tmux attach -t as2w-allterrain
```

`experiments/archive/him-allterrain/resume_allterrain_6gpu.sh` 统一委托给 `as2w.py train --exp him-allterrain --gpus 6 ... --reset-optimizer`（默认从 `model_6750.pt` 续训，`experiments/archive/him-allterrain/config.yaml` 为唯一超参来源）。共 6144 个环境，每 250 轮保存一次检查点，日志写入 `logs/rsl_rl/him-allterrain/`。恢复仿真时地形课程从最低级重新开始；可通过 `RESUME_EXP`、`RESUME_RUN`、`RESUME_CKPT`、`RUN_NAME` 环境变量或追加 `as2w.py train` 参数覆盖。已有同名 tmux 会话时使用 attach，Ctrl+B、D 脱离会话后训练继续。

约 15% 的环境固定在平地练习站立，30% 固定练习平地移动，55% 练习复杂地形移动；每卡实际分配为 154/307/563。站立、平地姿态奖励分别约束相应分组；课程仅对复杂地形组做升降级，并按地形、角色和每步真实指令模式（含 `tracking/stop`）分项上报。`AS2W-AllTerrain-HIM-Play-v0` 将 `standing_fraction` 设为 `0.0`，保证默认单环境回放也能接收到移动指令。对比新旧检查点时请使用固定难度、固定五组指令与相同种子的 `training/scripts/eval_allterrain.py`。

`--resume_experiment` 可独立选择来源实验；默认 `--resume` 会恢复全部权重、PPO 优化器、估计器优化器和 `iter + 1`；追加 `--reset_optimizer` 时只加载全部模型与估计器权重，重置优化器动量并使用新配置的初始学习率（当前 `0.0005`）和熵系数（`0.005`）。`--pretrained` 仍表示只加载 actor。
