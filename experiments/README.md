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

## 4. 需要改代码时从哪里读起

| 要改的内容 | 入口 |
|---|---|
| 任务名和对应的环境类 | [任务注册](../training/as2w_tasks/config/as2w/__init__.py) |
| 速度指令、奖励、地形、域随机化 | [环境配置](../training/as2w_tasks/config/as2w/locomotion_env_cfg.py) |
| 单帧观测、关节顺序、动作缩放 | [部署参数](../deploy/configs/as2w.yaml) 和 [训练校验](../training/as2w_tasks/validation.py) |
| 网络和导出 | [ActorCritic](../training/loco_rl/modules/actor_critic.py) 和 [导出器](../training/scripts/export_policy.py) |
| MuJoCo 主循环、接触与键盘 | [仿真主循环](../simulation/runner.py) |
| 本地单帧推理与外部六帧推理 | [AS2W 运行时](../deploy/common/runtime.py) 和 [HIMLoco 回放](../simulation/sim_himloco.py) |
| 实机控制与 SDK 仿真 | [部署目录](../deploy/README.md) |

当前本仓库的训练和导出支持 57 维单帧平地 MLP。外部 HIMLoco 的 342 维模型可用 MuJoCo 回放。新增网络架构需要配套训练、导出和推理实现。实机控制器仍按单帧 AS2W 配置加载。
