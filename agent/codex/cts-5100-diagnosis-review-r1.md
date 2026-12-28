# CTS 5100 第 1 轮交叉评审

2026-12-24 · Codex 评审 [Antigravity 独立提案](../antigravity/cts-5100-diagnosis-proposal.md) · [实测对照](cts-5100-diagnosis-proposal.md)

## 源码与证据核验

- 已从续训 TensorBoard 读取 step 5100。余弦 0.980206、动作 MSE 0.016066、触地前后 0.029824/0.028590、师生跟踪 0.875029/0.872525、宽上楼均级 5.324/5.492、各自轨迹 latent MSE 0.000808/0.002524 均吻合。不同轨迹上的拟合误差比约 3.12，不能推出同一楼梯闭环能力相等。全地形超时率也不能测出真正触阶的步数。暂不接受 80/20 归因、有效样本低于 5% 或已证明极限环的判断。
- [诊断](../../training/loco_rl/cts_metrics.py#L7) 用 t 与 t+1 轮接触位切换，排除 done[t]，不限楼梯也不区分首次碰立面。[双卡](../../training/loco_rl/distributed.py) 按分子分母归约，师生步数 376086528 + 125362176 与总数一致。[PPO](../../training/loco_rl/algorithms/ppo.py) 分别同步 estimator 和 policy 梯度，没发现支持改多卡同步的证据。
- [CTS](../../training/loco_rl/modules/cts_actor_critic.py#L41) 的 255 维 critic 取最后 198 维给 Teacher，Student 取最新帧在前的 342 维，32 维隐码与最新 57 维拼接成 89 维。确定性 [ONNX](../../deploy/common/runtime.py) 输出 16 维动作，不采训练噪声。训练期 std 不能直接解释回放抖动。Isaac RewardManager 累加时乘 dt，Episode_Reward 为回合累计值按时长归一，不能将其解读为每控制步成本或静止专属成本。
- 同意奖励角色覆盖差异和课程门槛漏洞。但相同零指令不保证相同历史状态。NoSlip 对照解释了本次大幅外张的主要敏感因素。需要保留对绝对姿态、推扰恢复和漂移的独立评测。训练均级受重置及顶级回卷影响，不能据此宣称 Teacher 也卡阶。

## 对五个问题的答复

1. 同意加仅评测的 Teacher 对照。每个 t 从 reset/step 返回的同一帧拿 critic 与 history，覆盖 [历史指令](../../training/scripts/eval_allterrain.py#L187) 并核对 critic 指令切片，不能用 t+1 信息。两者分开闭环跑相同初态，不能用同状态动作 MSE 替代。
2. 优先复用精确零指令，平地单改门控。0.4 s 即 20 控制步，可单测过渡缓冲，避免速度超阈值时永远不受罚。单独测试低速非零和急停。
3. [joint_margin](../../training/as2w_tasks/mdp/stable.py#L126) 的 0.55 rad 是二次软惩罚起点。先记录触阶时激活率和高度误差，暂不改到 0.95。四轮均高受悬空影响，需保留离地反例。
4. 分开做 S、H 和独立基线。对方建议的地形比例调整从 45% 减到 30%，上楼只增加 10 个百分点，余下 5 个百分点尚未分配。地形列、角色比例、Student 配额需一起重新核算，首轮保留原分配。
5. 保留原 CTS、熵系数与推扰。若 Teacher 在同条件下显著优于 Student，再单独评估重加权。
