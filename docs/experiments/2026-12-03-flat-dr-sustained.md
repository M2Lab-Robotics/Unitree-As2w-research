# AS2W 平地域随机化与持续推拽训练记录（2026-12-03）

## 基本信息

- 负责人：刘鎏果
- 任务分支：`LLG/enable-flat-domain-randomization`
- 训练日期：2026-12-03
- 训练硬件：RTX 5000 Ada 服务器，4096 并行环境
- 训练运行目录：`logs/rsl_rl/as2w_flat/2026-12-03_14-20-42_flat_dr_sustained_4000/`
- 主要权重：`logs/rsl_rl/as2w_flat/2026-12-03_14-20-42_flat_dr_sustained_4000/model_3999.pt`
- 权重 SHA256：`002e20aed6e970b16eb09ad68e75ec5443a3b3f5efe72db0fb52d639fcdffcc5`
- 部署导出：`exports/as2w/policy.onnx`
- ONNX SHA256：`1663fcf95ff6daaed8d47224f4cba700672ac318c8fde55e717a28b83a0ebd58`
- 配套配置：`exports/as2w/policy.yaml`、`exports/as2w/policy.json`

按照团队协作手册，训练权重、日志和大批实验数据不直接提交进仓库；本文件记录权重路径、校验值、配置入口、结果和下一步。训练运行目录中的 `params/` 保存本次环境与 PPO 配置快照，`git/Unitree-As2w-research.diff` 保存启动训练时的源码差异快照。

## 代码改动

- `training/as2w_tasks/config/as2w/locomotion_env_cfg.py`：启用平地 6 维 Sim2Real 域随机化，包括轮胎摩擦/低回弹、机身质量/质心/惯量、电机增益、关节摩擦/转子惯量、执行延迟和观测噪声；推扰改为“1/4 免推纯净子集 + 3/4 瞬时狠踹与持续外力/力矩推拽”。
- `training/as2w_tasks/mdp/events.py`：新增免推子集瞬时推扰和随机时长持续外力/力矩事件实现。
- `training/as2w_tasks/assets/as2w.py`：执行器延迟上限调整为 3 个控制步（约 15 ms）。
- `deploy/sim_to_sim.py`：新增 MuJoCo 键盘交互遥控、随机推搡、复位和相机跟随，便于人工验收抗扰表现。
- `tests/test_deployment.py`：补充键盘遥控限幅、推搡和复位状态回归。
- `docs/training.md`、`docs/simulation.md`：更新训练配置、验收边界和实测结果。

## 训练与验收结果

- 训练预算：4000 轮；最终权重 `model_3999.pt` 的 checkpoint 内部迭代号为 3999。
- 训练摘要：`Train/mean_reward = 39.29`，`mean_episode_length = 990.8`，`time_out = 0.996`，`base_contact = 0.004`，`hip_contact = 0.000`，三轴速度课程全部达到 1.0。
- MuJoCo Sim2Sim 验收：全向运动稳定；原地站立倾角约 0.7°，前进 1.0 m/s 倾角约 1.6°，后退 -0.8 m/s 倾角约 0.6°，横移 ±0.4 m/s 倾角约 1.3°-1.6°，转向 0.8 rad/s 倾角约 1.8°。
- 抗扰验收：持续横拽 80 N + 6 N·m（1.5 s）后突然松手可稳定通过；暴力侧翻冲击下最大倾角由旧版 12.6° 降至 3.7°。
- 本次离线检查：`.venv/bin/python -m pytest -q` 18/18 通过；`.venv/bin/python deploy/sim_to_sim.py --passive --headless --seconds 1` 正常完成。

## 未完成与下一步

- 复杂地形通过率尚未验收。
- 实机硬件动力学部署尚未验收；当前结果不能视为实机通过。
- 后续合入前请同伴按 PR 差异重点检查域随机化范围、持续推拽实现和部署输入契约是否一致。
