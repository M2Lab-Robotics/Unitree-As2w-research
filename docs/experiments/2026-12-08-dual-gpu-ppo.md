# AS2W 双卡同步 PPO 验收记录（2026-12-08）

## 基本信息

- 任务分支：`feature/distributed-ppo`
- 任务：`AS2W-Flat-v0`
- 硬件：两张 RTX 3090，各 24 GB 显存
- 训练规模：每卡 2048 个环境，总计 4096 个环境，20 次同步 PPO 更新
- 训练运行目录：`logs/rsl_rl/as2w_flat/2026-12-08_04-17-26_distributed_smoke_2048x2/`
- 主要权重：`logs/rsl_rl/as2w_flat/2026-12-08_04-17-26_distributed_smoke_2048x2/model_19.pt`
- 权重 SHA256：`b9f9c896e0d1f4692258a3aaa40c1a472c03f3e2d64d78d33fd091323bba47f5`
- 验证导出：`logs/distributed_validation_20261208/export/policy.onnx`
- ONNX SHA256：`f1d70214fa68205e5f03799d47423c215bfefa83c8233fa64324924bc1640bc0`
- 配套配置：同目录 `policy.yaml`、`policy.json`
- 本机结构化结果：`logs/distributed_validation_20261208/results.json`

沿用仓库实验记录方式，仅提交说明、相对路径和校验值；训练权重、日志及 ONNX 产物不随 Git 分发。运行目录的 `params/` 保存部署与 PPO 配置。所有命令从仓库根目录执行。

## 代码改动

- 新增 `training/loco_rl_distributed/`：从本地 PPO 与 runner 适配，复用 `loco_rl` 网络、存储和工具，保留原文件版权声明。
- 每卡独立采样并使用不同种子；同步初始参数、全局优势统计、KL 自适应学习率，并在梯度范数裁剪之前平均梯度。
- 仅主进程写训练日志、配置与检查点；两卡环境指标汇总，全局吞吐和采样步数统一计数，结束前检查两卡参数一致。
- 新增 `training/run_distributed.sh` 和算法/通信验收脚本 `training/scripts/check_distributed.py`。
- `training/scripts/train.py` 通过 `--distributed` 选择新 runner；保留原单卡算法、固定依赖、57/16 维策略契约和原导出接口。

## 训练与验收结果

- 真实双卡 Isaac 训练完成 20 次更新，累计 1,966,080 步；去掉前 5 次更新后，全局平均吞吐约 70,761 步/秒。
- 模型、优化器和 TensorBoard 标量均未发现 NaN/Inf；两卡参数一致，运行目录只有一个 TensorBoard 事件文件。
- 从 `model_19.pt` 恢复后接着完成第 20、21 轮，最终累计 1,966,848 步；恢复运行目录为 `logs/rsl_rl/as2w_flat/2026-12-08_04-19-34_distributed_resume_check/`。
- CPU/Gloo 与双卡/NCCL 验收通过：梯度参考值、全局归一化、非有限梯度保护、模型/优化器/学习率一致性、恢复训练、单一日志写入和 ONNX 导出。
- 真实双卡检查点由原 `export_policy.py` 成功导出，并通过 PyTorch/ONNX 输出一致性检查。
- 同步最新主线后，离线回归为 22 项通过、1 项跳过；跳过项依赖本机 SDK，具体原因由 pytest 报告。

## 复现

```bash
bash training/run_distributed.sh --check-only
bash training/run_distributed.sh --num_envs 2048 --max_iterations 20 --run_name dual_gpu_check
```

`--num_envs` 是每张卡的环境数。启动、恢复、停止及不启动 Isaac 的验收命令见 [训练说明](../training.md#双卡同步训练)。

## 验证边界

- 支持项目当前前馈 ActorCritic、无经验归一化、无 RND/对称增强及 TensorBoard 配置。
- 本次为运行与同步验收，不代表长期策略收敛，也没有完成同条件单卡/双卡加速比测试。
- 复杂地形及实机仍需专项验收；现有 GLU/Warp 启动告警不在本次系统依赖修改范围内。
