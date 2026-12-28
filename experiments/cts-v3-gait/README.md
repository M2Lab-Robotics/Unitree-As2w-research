# CTS V3 停车与上阶

[签字方案](../../agent/consensus/cts-v3-gait-v1.md) · [训练任务](../../training/as2w_tasks/config/as2w/gait_v3_cfg.py) · [状态与奖励](../../training/as2w_tasks/mdp/gait_v3.py) · [事件](../../training/as2w_tasks/mdp/gait_v3_rules.py) · [配对评测](../../simulation/eval_gait_v3.py) · [选模](../../simulation/gait_selection.py)

## 2026-12-25 实施和验证记录

从现有 14999 载入，不改变 342/255/16 契约、滤波器、PD 或部署策略。平地每次重置重新选择四轮共用的材料，静摩擦 0.20–0.80、动摩擦 0.18–0.70，非平地沿用原范围。运动转停车总概率 25%。平地连续零指令 20 步且受推后至少 100 步才启用停车增量，姿态、目标轮速和接触点横滑分别记录。训练端法向接触力仅用于判断支撑和立面碰撞。真实切向剪力来自 MuJoCo。

上楼列一半回合进入 6 s 正交上阶窗口。两阶各 +0.6，首碰后失速惩罚至多 0.6，持续受阻时另计空转。侧出与失败锁存至重置。V2→V3 仅迁移相同布局，保留两卡等级与优化器，清除上楼连胜次数。新增奖励从 it=15000 起用 20 次更新渐入。

### 已实测的 14999 基线

[本地 51 条原始记录](../../logs/cts-v3-gait/baseline.jsonl)位于忽略的 logs 目录。MuJoCo 3.3.6，默认求解器，0.60 m 起始高度，纯 Student。各梯档 2 个速度 × 3 个起点；通过要求 6 s 内完成两阶，且 10 s 内无跌倒或侧出。不同失败可发生在同一条轨迹。

| μ | 静置前轮距峰峰值 | 静置剪力比 P95 | 12 cm 通过 | 16 cm 通过 |
|---|---:|---:|---:|---:|
| 0.4 | 9.86 cm | 0.309 | 0/6 | 0/6 |
| 0.6 | 11.25 cm | 0.312 | 3/6 | 1/6 |
| 1.0 | 10.65 cm | 0.315 | 3/6 | 0/6 |

低摩擦静置侧滑中位数 0.007523 m/s，三方向停车漂移中位数 0.14008 m。μ=1 静置第 5 秒，按 FR、FL、RR、RL 顺序合成的世界系 (Fy,Fz) N 为 (23.430,73.901)、(−18.568,63.289)、(14.408,55.335)、(−19.264,62.457)。新场景均为独立直梯，不能把通过数直接套用到旧 rough 混合场景。

### 自检范围

- Isaac Lab 单卡 100 环境，Hydra 加载、材料回读、64 条射线、首帧指令、抽样最小首沿间隙 0.0495 m、302 步原 Student 推理和强制超时重置通过。自检强制 24 个上楼环境均走专项，初始低等级全部检测到两阶事件。这仅验证事件可到达。启动日志有可选渲染库 libGLU 和 Warp CUDA 驱动提示，实际 GPU 射线与物理步骤通过。
- 双进程 CPU Gloo 验证单卡非有限值同步、STOP、保存与恢复。真实 14999 的两卡上楼列各 491 环境，7–9 级共 515 个。检查主优化器和估计器学习率、连胜迁移、恢复 Student 与 ONNX 输出。
- 训练环境 88 passed、4 skipped，部署环境 90 passed、11 skipped。训练环境缺 MuJoCo，直接依赖该包的 test_deployment.py 在部署环境运行。两组包含重叠用例。
- 尚未执行双卡 NCCL 实际参数更新、长训期间监督进程与训练器联动、候选留出集或实机验证。CPU 测试和零更新回放不证明训练会改善。正式训练前交叉检查本次实现和自检记录。

## 复现命令

从仓库根目录执行。以下只导出和检查，未调用训练入口。

```bash
.venv-train/bin/python -m pytest -q tests --ignore=tests/test_deployment.py
.venv/bin/python -m pytest -q tests
XDG_RUNTIME_DIR="$PWD/.deps/runtime" .venv-train/bin/python training/scripts/check_gait_v3.py
src=logs/rsl_rl/cts-v2-gait/2026-12-24_09-31-25_deploy_15k/model_14999.pt
out=$(mktemp -d)
.venv-train/bin/python training/scripts/export_policy.py "$src" --output "$out/policy.onnx"
.venv/bin/python -m simulation.eval_gait_v3 "$out/policy.onnx" > "$out/baseline.jsonl"
```

### 正式入口预览

以下命令含 `--dry-run`，只打印计划。正式运行时去掉此参数。使用顶层入口以启用独立 CPU 评测和外层超时。

```bash
.venv/bin/python as2w.py --dry-run train --exp cts-v3-gait --dual \
  --resume-exp cts-v2-gait --run 2026-12-24_09-31-25_deploy_15k --ckpt 14999
```

[监督进程](../../simulation/manage_gait_v3.py)先在 CPU 重跑基线，再启动双卡任务。最多新增 4000 次更新，训练进程 295 分钟请求同步收尾，300 分钟硬上限。基线与训练结束后的选模另计。运行中可在本次运行目录创建 STOP 文件，双卡在更新边界保存；请勿只杀一个 rank。

快评查看本次目录的 evaluation、decision_16000.json 和 decision_17000.json。两次均无收益或连续严重回退会请求提前结束。候选按通过数、低摩擦漂移、静置侧滑排序。仅首选候选与原基线各跑 165 条留出轨迹，查看 selection.json 的 eligible 和 gates。20 cm 仅作压力测试。任何结论均不会自动替换部署策略。
