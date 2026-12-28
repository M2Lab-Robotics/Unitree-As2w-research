# CTS v2 纯本体盲走实验

第一轮比较直道越阶时关节偏离默认站姿的软惩罚是否限制主动收腿。两支都从零训练，使用相同初始化种子、采样规模、课程和预算。完整判据见[双方签字方案](../agent/consensus/cts-v2-gait-v1.md)。

| 实验 | 与对照的差异 |
|---|---|
| [cts-v2-step-a0](cts-v2-step-a0/config.yaml) | 新直道、按真实通过升级，保留原奖励 |
| [cts-v2-step-a1](cts-v2-step-a1/config.yaml) | 仅在上阶环境取消关节偏离默认姿态 0.55 rad 的软惩罚，保留关节限位保护 |

## 列出和预览

命令均在仓库根目录运行。训练、Isaac 回放和导出使用 `.venv-train`，MuJoCo 使用 `.venv`。

```bash
python as2w.py list
python as2w.py --dry-run train --exp cts-v2-step-a0 --gpus 2 --iterations 30 --run-name smoke
python as2w.py --dry-run train --exp cts-v2-step-a1 --gpus 2 --iterations 30 --run-name smoke
```

`--dry-run` 仅打印命令。确认 CPU 单测通过后，移除此参数才会启动短训。双卡实验按支依次运行。每卡 2048 个环境、每轮 24 步，30 轮共 2,949,120 个环境步。检查显存、同步、数值、事件计数和吞吐后再分别从零启动正式训练。

```bash
python as2w.py --dry-run train --exp cts-v2-step-a0 --gpus 2 --iterations 1500 --run-name baseline
python as2w.py --dry-run train --exp cts-v2-step-a1 --gpus 2 --iterations 1500 --run-name relaxed
```

1500 轮为每支首次诊断点，共 147,456,000 个环境步。若继续至 2000 轮，每支累计 196,608,000 步。500 轮是从 1500 轮之后追加的预算。检查点编号从 0 起，实际编号以训练目录为准。

## 检查点、恢复和导出

配置位于 `experiments/<实验名>/config.yaml`。必填字段为 `task`、`play_task`、`num_envs`、`max_iterations` 和 `seed`。可选的 `ppo` 字段覆盖算法默认参数。CLI 的 `--num-envs` 和 `--iterations` 优先于 YAML。配置目录名就是日志和导出目录使用的实验名，新增实验须避开归档重名。

每次运行将检查点和 `params/` 快照写入 `logs/rsl_rl/<实验名>/<运行目录>/`。先用 `list` 查看运行目录，再把示例的 `RUN_DIRECTORY` 和编号替换为真实值。

```bash
python as2w.py --dry-run train --exp cts-v2-step-a0 --gpus 2 --run RUN_DIRECTORY --ckpt 1499 --iterations 500
python as2w.py --dry-run play --exp cts-v2-step-a0 --run RUN_DIRECTORY --ckpt 1499
python as2w.py --dry-run export --exp cts-v2-step-a0 --run RUN_DIRECTORY --ckpt 1499
```

续训默认读取原优化器。需要单独重建课程时使用 `--reset-curriculum`，优化器重置使用 `--reset-optimizer`。跨实验指定 `--resume-exp` 时要核对模型与任务兼容性。回放和导出若只有一个运行目录含目标编号，可省略 `--run`。

导出的纯 Student 目录 `policies/<实验名>/<运行目录>/<轮数>/` 包含 `policy.onnx`、`policy.yaml` 和 `policy.json`。在 MuJoCo 中可用以下命令回放。

```bash
.venv/bin/python as2w.py sim policies/cts-v2-step-a0/RUN_DIRECTORY/1499 --scene flat
```

## 历史配置

[归档目录](archive/README.md) 保存旧平地、HIM、MLP、CTS v1 和 5100 轮分支配置。日志、检查点、导出权重均保留原路径。默认列表只显示当前实验及其训练和策略。显式指定旧实验名仍可使用原命令，无需添加 `archive/` 前缀。

```bash
python as2w.py list --all
python as2w.py --dry-run export --exp cts-vanilla --run 2026-12-24_01-39-21_oom_fix --ckpt 5100
```

## 直道任务与离线检查

[任务配置](../training/as2w_tasks/config/as2w/step_v2_cfg.py)与[阶高表](../training/as2w_tasks/terrains/step_v2.py)独立于旧全地形课程。地形列按 20% 空道、40% 近阶、40% 远阶布置。当前先单阶、后三阶，每组依次使用 2、4、6、8、9、10、11、12 cm。每回合抽取 0.25 至 0.75 m/s 的前进速度。四轮和机身通过末阶后指令归零，至少三轮在平台支撑、低速且姿态稳定满 1 秒才算完成。连续两次成功升级，跌倒或出界降级，其他超时清空连胜。

下面的 Isaac Lab 检查使用 10 个环境和零动作，核对两组配置、观测与动作、课程恢复、超时重置以及 Teacher 和 Student 指标。运行时需要 GPU，不加载检查点，不执行优化。

```bash
XDG_RUNTIME_DIR="$PWD/.deps/runtime" .venv-train/bin/python training/scripts/check_step_v2.py
```

日志的 `Teacher/step/` 和 `Student/step/` 分开记录本次进程内已结束的上阶回合，空道不进入过阶分母。`3x12cm/attempts` 与 `3x12cm/pass_rate` 对应三阶 12 cm 的尝试次数与通过率。没有尝试时省略通过率。`contact_count` 统计阶沿附近受载的轮与阶沿组合数，单次回合内去重。主动收腿和落地分别统计，同一回合可有多次。续训延续课程等级和连胜，统计窗口重新开始。

取得新检查点后可做同种子配对评测。默认每个角色 3 个种子各 50 个环境。将 `--count` 改为 0 或 3 可切换到空道或三阶。

```bash
.venv-train/bin/python training/scripts/eval_step_v2.py logs/rsl_rl/cts-v2-step-a0/RUN_DIRECTORY/model_1499.pt --count 1 --height 0.12 --tread 0.28 --speed 0.5 --paired
```
