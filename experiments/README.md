# 如何做一次 AS2W 对照实验

**实验名**标识一组参数，**运行目录**标识一次训练，**检查点编号**标识这次训练保存到哪一轮。两次训练都可能生成 `model_500.pt`，导出目录因此保留运行目录名。

```text
experiments/v1_flat_mlp/config.yaml                 训练前选择的参数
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

在仓库根目录激活训练环境。以下单卡、双卡命令任选一条。双卡配置中每张卡有 2048 个环境，合计 4096 个。

```bash
source .venv-train/bin/activate
python as2w.py train --exp v1_flat_mlp
python as2w.py train --exp v1_flat_mlp --dual --num-envs 2048
```

[基线配置](v1_flat_mlp/config.yaml) 对应现有 AS2W 平地任务、单帧 MLP 和 PPO。默认 4000 轮用于新实验。历史权重的训练条件以各次记录和参数快照为准。命令行的 `--iterations` 和 `--num-envs` 优先于 YAML。省略的 PPO 参数取自 [算法默认配置](../training/as2w_tasks/config/as2w/agents/rsl_rl_ppo_cfg.py)。

## 2. 回放、导出和复查

以下假定训练已保存 `model_500.pt`。短测时先查看实际保存的编号。

```bash
python as2w.py list
python as2w.py play --exp v1_flat_mlp --ckpt 500
python as2w.py export --exp v1_flat_mlp --ckpt 500
```

如果多个运行目录都有第 500 轮，命令会列出候选。给 `play` 或 `export` 加上 `--run 运行目录名` 选择其中一次。导出脚本自动读取旁边的 `params/deploy.yaml`。本地回放时将输出目录整体复制到本地项目，并用 `list` 查看路径。

```bash
source .venv/bin/activate
python as2w.py list
python as2w.py sim policies/v1_flat_mlp/运行目录名/500 --scene flat
```

旧训练记录仍按 [原训练脚本的路径和参数](../docs/training.md) 回放和导出。已有的 `exports/` 策略目录可以直接传给 `sim`。

## 3. 只改一个变量

例如研究学习率时，复制一份实验目录，编辑新文件里的 `ppo.learning_rate`，再预览启动命令。

```bash
cp -r experiments/v1_flat_mlp experiments/v1_low_lr
# 将 experiments/v1_low_lr/config.yaml 中的 learning_rate 改为 0.0005
python as2w.py --dry-run train --exp v1_low_lr
```

目录名可使用英文字母、数字、下划线和连字符。提交实验配置时记录对照组、修改项以及评估命令，结果写到 [实验记录](../docs/experiments/)。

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
# 按 nvidia-smi 编号选择双卡
python as2w.py train --exp him-stairs --dual --gpus 0,4 --num-envs 2048

# 将 500 替换为实际保存的检查点编号
python as2w.py play --exp him-stairs --ckpt 500 --num-envs 4
python as2w.py export --exp him-stairs --ckpt 500
```

## 4. 需要改代码时从哪里读起

| 要改的内容 | 入口 |
|---|---|
| 任务名和对应的环境类 | [任务注册](../training/as2w_tasks/config/as2w/__init__.py) |
| 速度指令、奖励、地形、域随机化 | [训练配置文件索引](../docs/training.md#改训练时从哪里入手) |
| 单帧观测、关节顺序、动作缩放 | [部署参数](../deploy/configs/as2w.yaml) 和 [训练校验](../training/as2w_tasks/validation.py) |
| 网络和导出 | [单帧 ActorCritic](../training/loco_rl/modules/actor_critic.py)、[历史 ActorCritic](../training/loco_rl/modules/history_actor_critic.py) 和 [导出器](../training/scripts/export_policy.py) |
| MuJoCo 主循环、接触与键盘 | [仿真主循环](../simulation/runner.py) |
| 本地单帧、六帧推理与外部 HIMLoco 回放 | [AS2W 运行时](../deploy/common/runtime.py) 和 [HIMLoco 回放](../simulation/sim_himloco.py) |
| 实机控制与 SDK 仿真 | [部署目录](../deploy/README.md) |

本地 AS2W 历史策略沿用本仓库的观测顺序和动作滤波。外部 HIMLoco 策略由其原有清单选择回放方式。实机控制器支持 57 维单帧策略。
