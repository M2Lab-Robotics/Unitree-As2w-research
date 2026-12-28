# CTS 双卡基线

[设计共识](../../../agent/consensus/cts-v1.md) · [训练配置](config.yaml) · [实验命名规则](../README.md)

目标是验证纯学生策略的盲走能力。保持 HIM 全地形任务的动作、奖励、课程、扰动和 50 Hz 控制频率。教师只在训练和诊断时使用。

| 项目 | 第一版 |
|---|---|
| 训练规模 | 双卡，每卡 2048 个环境，24 步采样，每次更新 98,304 个环境步 |
| 角色 | 每卡 1536 个教师、512 个学生，按静止、平地运动、复杂地形及地形列分层 |
| 教师 | 198 维特权信息，含线速度、地形扫描、接触、离地高度 |
| 学生 | 6 × 57 维本体观测，最新帧在前 |
| 共享控制 | 57 维当前帧与 32 维归一化隐变量拼接，输出 12 个腿关节位置和 4 个轮速目标 |
| 更新 | 教师和共享网络执行 PPO，再用全部同帧样本蒸馏学生。两个优化器独立保存 |
| 预算 | 从零 6000 次更新，约 5.90 亿环境步。每 100 轮及结束时保存，编号从 0 开始 |

## 运行

在仓库根目录使用训练环境。首次先做短测，正式训练单独启动。运行名保持简短，配置保留在运行目录内。

```bash
.venv-train/bin/python as2w.py train --exp cts-vanilla --gpus 2 --iterations 20 --run-name smoke
```

正式训练使用下列命令。建议在 tmux 内运行并保留日志。

```bash
mkdir -p logs
set -o pipefail
PYTHONUNBUFFERED=1 TORCH_NCCL_TRACE_BUFFER_SIZE=4096 TORCH_NCCL_DUMP_ON_TIMEOUT=1 \
  .venv-train/bin/python as2w.py train --exp cts-vanilla --gpus 2 --run-name base 2>&1 | tee -a logs/cts.log
```

续训时传入 `--run`、`--ckpt` 和 `--iterations`。最后一个参数表示追加次数。从编号 19 追加 3 次会保存编号 22。保留优化器时不要传 `--reset-optimizer`。仿真状态与地形课程重新初始化。

## 验证

将 RUN 和 STEP 替换为实际目录名和编号。单地形评测固定朝向，关闭推扰和观测噪声。按相同种子、地形、等级和时长比较两个模型。

```bash
RUN=2026-12-23_13-43-38_resume
STEP=22
MODEL=logs/rsl_rl/cts-vanilla/$RUN/model_$STEP.pt
.venv-train/bin/python training/scripts/eval_benchmark.py "$MODEL" --terrain flat --duration-s 10 --modes standing,forward,reverse,lateral,turning
.venv-train/bin/python training/scripts/eval_benchmark.py "$MODEL" --terrain wide_stairs_inv --level 2 --num-envs 50
.venv-train/bin/python as2w.py export --exp cts-vanilla --run "$RUN" --ckpt "$STEP"
```

- 楼梯从中心向外走，`wide_stairs_inv`、`narrow_stairs_inv` 上行，去掉 `_inv` 下行。专项场景外缘延长 2 m，保持原阶宽和阶高范围。机身与四轮越过末阶后停车保持 1 秒才算成功。横向超出中心线 1 m 记为越界。超时与摔倒分列。
- `Teacher/` 和 `Student/` 分列样本量、课程、跟踪、跌倒、优势与 KL。跌倒率按该轮已结束回合统计，无结束回合时跳过。跟踪使用各环境最近完成回合。触地前后动作差使用任一轮从无接触到接触的相邻帧，排除重置。
- `CTS/` 记录隐变量统计和同状态动作差。有效秩由各卡学生隐变量子样本估计。评测与 ONNX 只使用学生。六帧模型适用于现有 MuJoCo 历史接口，真机接口限制保持不变。
- 短测只验证执行路径。正式对照应使用同预算从零训练的 HIM，分开汇报等级 2、4、6。现有评测覆盖速度跟踪、动作变化、位移和楼梯完成情况，未测量滑移、能耗、抗冲击极限。
