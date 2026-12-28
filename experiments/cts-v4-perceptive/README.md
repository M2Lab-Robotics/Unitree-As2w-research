# CTS V4.0a 感知运动控制配对实验（Group A 盲走 vs Group B 理想高程图）

依据已签字共识 [cts-v4-perceptive-v3.md](../../agent/consensus/cts-v4-perceptive-v3.md)，保持 50 Hz 控制、最新帧在前 `6 × 57 = 342` 维本体历史，扩展独立单帧 `[height(187), valid(187)]` 组成 `as2w-perceptive-716-v1` 契约，并修复双向专项窗、下楼正阶高与 MuJoCo 射线防自碰问题。旧 342 维部署入口保持不变并自动拒收 V4 包。

## 训练命令（双卡 RTX 3090，每卡 2048 环境）

```bash
# 50 轮 Smoke Test（各 4,915,200 转换）
.venv/bin/python as2w.py train --exp cts-v4-blind --dual --iterations 50 --run-name smoke50
.venv/bin/python as2w.py train --exp cts-v4-perceptive --dual --iterations 50 --run-name smoke50

# 1,500 轮中检或 15,000 轮正式对照（从头同种子，禁止交叉续训）
.venv/bin/python as2w.py train --exp cts-v4-blind --dual --run-name full15k
.venv/bin/python as2w.py train --exp cts-v4-perceptive --dual --run-name full15k
```

## 评测与反事实核验

```bash
.venv/bin/python -m simulation.eval_gait_v4 <policy.onnx> --dev
.venv/bin/python -m simulation.eval_gait_v4 <policy.onnx> --sealed
.venv/bin/python -m simulation.eval_gait_v4 <policy.onnx> --map-mode rear_masked --dev
```
