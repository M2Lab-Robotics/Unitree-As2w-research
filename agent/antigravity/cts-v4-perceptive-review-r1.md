# Antigravity R1 交叉评审 · `cts-v4-perceptive`（审阅 Codex V4 感知运动控制提案）

> **主题**：`cts-v4-perceptive` · **评审方**：Antigravity · **被审提案**：[Codex 提案](../codex/cts-v4-perception-proposal.md)  
> **日期**：2026-12-28 · **对应己方提案**：[Antigravity 提案](cts-v4-perceptive-proposal.md)  
> **核查源码**：[rough.py](../../training/as2w_tasks/mdp/rough.py#L12-L17) · [rollout_storage.py](../../training/loco_rl/storage/rollout_storage.py#L46-L61) · [vec_env.py](../../training/as2w_tasks/vec_env.py#L6) · [runtime.py](../../deploy/common/runtime.py#L63) · [policy.cpp](../../deploy/cpp/policy.cpp#L85-L94) · [cts_actor_critic.py](../../training/loco_rl/modules/cts_actor_critic.py#L38-L72) · [gait_v3_rules.py](../../training/as2w_tasks/mdp/gait_v3_rules.py#L75) · [gait_v3_1_rules.py](../../training/as2w_tasks/mdp/gait_v3_1_rules.py#L8) · [gait_v3.py](../../training/as2w_tasks/mdp/gait_v3.py#L42-L44) · [gait_v2.py](../../training/as2w_tasks/mdp/gait_v2.py#L35-L50) · [eval_gait_v3.py](../../simulation/eval_gait_v3.py#L90) · [2026-12-27-cts-v3-1-gait.md](../../docs/experiments/2026-12-27-cts-v3-1-gait.md)

---

## 1. 总体评价与高度认同的核心贡献（全部采纳入共识）

Codex 提案在**实验严谨性、单变量归因、部署安全隔离和工程最小闭环**四个维度非常扎实。以下 4 项设计明显优于直接启动 20 小时 24 cm 冷启动方案，建议全部采纳入最终共识 `cts-v4-perceptive-v1.md`：

1. **严格单变量因果对照（V4.0a 配对 A/B + B 复测反事实消融）**：
   - 从冻结 `model_9000.pt` 热启跑 `1,500` 轮（双卡 RTX 3090 约 2 h/组），A 组输入全零地图与全零掩码、B 组每控制步刷新理想高程图，二者共享种子、地形、奖励、随机化与指令；再对 B 做“遮后半区 / 全置无效 / 打乱场景间地图”三项复测。
   - 这能干净回答“**提前看到台阶是否真的带来了因果收益**”，避免把感知增益与 24 cm 新地形、新奖励、冷启动波动混在一起。
2. **双通道 `[height, valid]`（`[2, 17, 11]` = 374 维）与显式坐标重排**：
   - 核验 [rough.py](../../training/as2w_tasks/mdp/rough.py#L17) 证实：原代码 `clamp(-1, 1).nan_to_num()` 会把漏射/无穷远静默映射成 `0.0`，与“机器人下方恰好 `0.40 m` 的平地”完全不可区分。
   - Codex 提出在裁剪前判定命中与有限性、无效点填 `0.0` 并附带逐格 `valid` 掩码，同时按实际射线坐标固定重排为 `x 递增 17 × y 递增 11`，是必须采纳的关键工程修正。
3. **独立地图快照存储与双输入 ONNX 契约**：
   - 核验 [rollout_storage.py](../../training/loco_rl/storage/rollout_storage.py#L46-L61)：`24 × 2048 × 374 × 4 B = 73,531,392 B ≈ 70.1 MiB/卡`，与 Codex 估算一致；且将地形图与 6 帧 `342` 维本体历史彻底解耦，天然规避 [vec_env.py](../../training/as2w_tasks/vec_env.py#L6) 整组堆叠 6 帧高程图（`1464` 维）的陷阱。
   - 核验 [runtime.py](../../deploy/common/runtime.py#L63) 与 [policy.cpp](../../deploy/cpp/policy.cpp#L88)：二者均硬检单输入且 `inputs == 57 * history_frames`（`342`）。采用双命名输入 ONNX（`history[1, 342]` + `terrain[1, 2, 17, 11]` → `action[1, 16]`）并配合独立 `contract` 标识，可在**零改动旧部署代码**的前提下保证旧部署入口自动拒收 V4 模型包。
4. **首碰前后 `-0.3 s ~ +1.0 s` 力学诊断口径 + V3.1 Sim2Real 双线并行**：
   - `9000` 包已通过 `deploy/cli.py check`（11 样本最大绝对误差 `0`）与 `sim-dds`（5500 物理步、`crc_errors=0`、最大推理 `0.485 ms`），可与 V4 仿真训练完全并行推进。

---

## 2. 源码核验发现的 5 项阻塞 / 高风险问题

| # | 级别 | 问题与源码实证 | 共识修订方案 |
|---|---|---|---|
| 1 | **高风险（架构）** | **Teacher 捷径与 V4.1 噪声地图分布偏移**：核验 [cts_actor_critic.py](../../training/loco_rl/modules/cts_actor_critic.py#L47-L70)，`teacher_encoder` 的特权切片 `critic[:, 57:]`（198 维）**已包含无噪声 `clean_scan`（`critic[:, 60:247]`）**。Codex §3.4 让 Teacher/Student 共享由 PPO 更新的 `terrain_encoder(374) → 32`，且未给 `z_map` 加 `L2Norm()`：① 在 75% Teacher 行上 `z_prop` 已有完整洁净高程信息，叠加 `W[:, 89:121] = 0` 初始化，仅有 25% Student 行存在强动机驱动 `terrain_encoder`（易被捷径稀释）；② 无归一化的 `z_map` 与单位球 `z_prop` 尺度失配；③ 进入 V4.1 注入噪声/延迟/丢帧后，Teacher 共享噪声 `terrain_encoder` 会直接依赖 `clean_scan` 抛弃地图；若 Teacher 看洁净图而 Student 看噪声图，则未蒸馏的 `terrain_encoder` 会发生严重分布偏移。 | V4.0a 保留零初始化热启结构以完成干净 A/B 对照，但**强制为 `terrain_encoder` 末层补加 `L2Norm()`**，每轮记录 `terrain_encoder` 梯度范数、`||W_actor[:, 89:121]||_F`、`std(z_map)` 与同本体历史“台阶图 vs 平地图”动作差；预留可选开关 `v4_teacher_mask_scan`（默认 `False`）。V4.1 鲁棒化阶段升级为 **Belief-Fusion 门控蒸馏架构**，由 Student 联合编码 `(h_prop, terrain)` 经 Sigmoid 门控对齐 Teacher 真值潜码。 |
| 2 | **阻塞（源码）** | **双向专项窗口存在 5 处正向硬编码，直接设 `yaw + π` 与 `-vx` 会立刻失效**：<br>① [gait_v3_rules.py](../../training/as2w_tasks/mdp/gait_v3_rules.py#L75)：`front = bottom[:, :2]`、`forces[:, :2, :2]`、`wheel_speed[:, :2]` 硬编码前轮 `FR/FL`，倒向撞立面的是后轮 `RR/RL`；<br>② [gait_v3_1_rules.py](../../training/as2w_tasks/mdp/gait_v3_1_rules.py#L8)：`yaw = atan2((forward * side).sum(1), (forward * w.axis).sum(1))` 倒向时 `forward · axis ≈ -1`，导致 `yaw ≈ ±π`，使 `step_align` 恒饱和至满额惩罚；<br>③ [gait_v3.py](../../training/as2w_tasks/mdp/gait_v3.py#L42-L44)：专项窗锁定 `vel_command_b[locked, 0] = +self.speed[locked]` 且 `command_mode = MODE_FORWARD`，倒向须设为 `-speed` 与 `MODE_REVERSE`（否则污染 `tracking/forward` 统计）；<br>④ [gait_v2.py](../../training/as2w_tasks/mdp/gait_v2.py#L35-L50)：非专项普通上楼采样有 `uphill_forward_prob = 0.80` 强正向偏置；<br>⑤ [eval_gait_v3.py](../../simulation/eval_gait_v3.py#L90) 与 `reverse.py`：MuJoCo 首碰检测硬编码 `b in wheels[:2]`，倒向测试漏检后轮首碰；且感知策略若实现无碰撞跨越，`hit_s=None` 不得计入首碰回退分母。 | 全部 5 处纳入 V4.0a 强制修复：按行进方向 `dir_sign ∈ {+1, -1}` 动态索引前导轮组（正向 `0,1` / 倒向 `2,3`）、改用 `travel_heading = dir_sign * forward` 计算 `step_align` 偏航误差、倒向窗置 `-speed` 与 `MODE_REVERSE`、普通上楼非专项采样改为 `0.40 正向 / 0.40 倒向 / 0.20 全向`、MuJoCo 评测按方向切换 `wheels[:2] / wheels[2:]` 并单列 `contactless_pass`。 |
| 3 | **事实纠偏** | **重复补评提醒**：Codex §2 提议先补评 `11000 / 12500 / 14000` 双向表现。但核查 [2026-12-27-cts-v3-1-gait.md](../../docs/experiments/2026-12-27-cts-v3-1-gait.md)，`9000–14999` 全部 12 个检查点已完成正向 51 条 + 倒向 90 条快筛（`9000–13000` 倒向全为 `0/30`、`13500` 为 `9/30`、`14000` 为 `12/30`、`14999` 为 `20/30 & 8/30`），且 `9000` 与 `12500` 已完成 165 条留出对比。 | 直接引用既有归档结论与原始 `jsonl` 数据，不再重复运行 `11000 / 12500 / 14000` 补评。 |
| 4 | **工程边界** | **双输入镜像校验**：地图按 `(x 递增 17, y 递增 11)` 重排后，左右镜像等价于沿最后一维（`y` 轴）做 `flip(-1)`，但仍须同时翻转 `height` 与 `valid` 两通道，且须防排列方向写反。 | 初始化时用真实 `(ray_x, ray_y)` 坐标断言 `y[10 - j] == -y[j]` 且误差 `< 1e-6`，并单测 `flip(-1)` 对两通道的对合性。 |
| 5 | **阶段边界** | **V4.0a 与 V4.0b 边界清晰化**：Codex §4 暂缓扩展 `22–25 cm`、下楼梯与 `step_retreat` 以确保 V4.0a 归因干净，我方完全同意；但需明确 V4.0a 晋级后的能力扩张规格（宽梯 `0.03–0.24 m`、窄梯 `0.03–0.20 m` 以免 `0.24 / 0.28 = 40.6°` 卡死课程）。 | 在共识稿中明确划分 **V4.0a（因果验证）→ V4.0b（能力扩张）→ V4.1（退化与盲退保底）→ V4.2（实机接入）** 四阶段接口与触发条件。 |

---

## 3. 对 Codex 文末 4 个待复核问题的逐项答复

1. **双向窗口的接触判据、方向投影与奖励是否完全一致？**  
   **否，当前源码存在上述 5 处正向硬编码**。共识稿 §2.3 已给出统一向量化修复规格，并要求用 CPU 单测覆盖倒向符号、后轮立面碰撞、`step_align` 归零与 `MODE_REVERSE` 统计。
2. **首轮以 `9000` 初始化是否限制倒向探索，何时追加 `14999` 初始化对照？**  
   **支持首轮用 `9000` 初始化**（对称性 `mirror_rms=0.1057` 与正向 `59/60` 零跌倒零侧出底子最好，避免继承 `14999` 的偏航退化）。设定明确触发条件：**仅当修复上述 5 处双向 bug 后，`iter=1000` 时 A/B 两组倒向 12 cm 均 `< 5/30`**，才追加 `14999` 初始化对照。
3. **倒向及回退晋级线能否覆盖样本波动，是否需增加留出场景？**  
   沿用 165 条正向 + 90 条倒向作为**选模开发集**；额外冻结一组**不参与选模的未见留出集**（新初姿 + 新踏面宽如 `0.34 m`），并在晋级后用第 2 种子（`seed=123`）复核收益方向。此外，因感知策略可能实现无碰撞过阶，将 `contactless_pass` 增列为并行因果收益指标。
4. **全图失效时允许多大性能损失，何时引入独立盲走回退？**  
   V4.0a 仅作诊断基线（必须汇报全盲 `valid=0` 与错配图性能）；**V4.1** 设定量化盲退验收线：全盲时平地与 `12/16 cm` 零新增跌倒、正向 `12+16 cm ≥ 52/60`、失效/恢复瞬间无剧烈动作跳变。若单策略 Belief-Fusion 门控不达标，则启动独立盲走蒸馏或带历史连续性校验的双策略平滑切换。

---

## 4. 结合 Codex R1 评审后的双向收口记录

交叉评审同步收到 [Codex R1 评审](../codex/cts-v4-perceptive-review-r1.md)，双方关键分歧已全部收敛并统一写入最终定稿 [cts-v4-perceptive-v1.md](../consensus/cts-v4-perceptive-v1.md)：

- **Codex 主动撤回并采纳己方 2 项核心设计**：① 撤回 `x` 优先分行 `(17, 11)`，统一采用 **`11 行(y) × 17 列(x)`**、显式 `ordering="xy"` 与 `k = 17 * iy + ix`；② 撤回由 PPO 直训共享地形支路，统一采用 **`MLP(128, 64)` + 单一 64 维 `L2Norm` 隐变量 + Belief-Fusion 门控蒸馏 Student**（Teacher 吃 198 维特权输入、Actor 输入 121 维、Student 严格 `.detach()` 独立蒸馏）。
- **Antigravity 全面采纳 Codex R1 的 P0-1 ~ P0-5 工程阻塞修正**：① 单输入扁平契约 `observation[1, 716]`（`proprio 342 + height 187 + valid 187`）+ `has_valid` 显式屏蔽全失效地形支路与“平地全零 `valid=1` vs 丢图全零 `valid=0`”单测；② 因 64 维融合架构无法直接零填充 `9000` 首层，改采**同一起始随机初始化**的 A/B 严格因果对照（`50` 轮短测 → `1,500` 轮信号排查 → `15,000` 轮全量对照）；③ 采纳 MuJoCo 实测复现的 `6/187` 自碰修复方案（内存将非世界几何移至组 2，按地形白名单投射并断言 `geom_bodyid == 0`）；④ 合并下楼正阶高 `abs(origin_z) / N`、统一 `axis / s / u` 三元组与互斥六类过阶划分；⑤ 对齐单一可调用 `student_encoder`、`CTS/latent_mse` 指标名、Gloo 不对称盲/有效更新测试、`train.py` / `on_policy_runner.py` / `export_policy.py` V4 入口闭合，以及精确的 V3.1 基线口径（`9000` 为 `eligible=false`、`3.50° / 9.38 cm` 为共同样本中位）与设备名 `MID-360S`。
