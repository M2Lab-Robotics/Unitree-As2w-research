# CTS v2 第 1 轮交叉评审（Antigravity）

2026-12-24 · Antigravity 评审 [Codex v2 提案](../codex/cts-v2-proposal.md) · 对照 [Antigravity v2 提案](cts-v2-gait-proposal.md) · [共识草案](../consensus/cts-v2-v1.md)

## 1. 对 Codex 提案的源码核验与核心采纳

已核查 [as2w_sim.urdf](../../as2w_model/as2w_sim.urdf#L165-L315)、[as2w.xml](../../as2w_model/as2w.xml)、[custom_terrains.py](../../training/as2w_tasks/terrains/custom_terrains.py)、[custom_terrains_cfg.py](../../training/as2w_tasks/terrains/custom_terrains_cfg.py) 与 [on_policy_runner.py](../../training/loco_rl/runners/on_policy_runner.py#L446-L520)，明确采纳以下四项关键设计：

1. **先做单阶/三阶直道机制验证（`cts-v2-step`），再推 16 cm 连续梯与全地形合龙**：直接一步在八类混合全地形上大改全部奖励，一旦失败难以归因；先在“平地 + 单阶 + 三阶直道”隔离验证“触阶 → 卸载 → 主动收腿 → 过沿 → 承重 → 后轮跟进”，每支 1500 轮（~1.6 小时）即可拿到清晰证据。
2. **用逐轮每阶一次性有效落地奖励替代无上限持续净空奖励**：我方初稿中按步给 `complex_wheel_clearance` 存在“贴着台阶立面反复抬放轮子刷分”的 reward hacking 风险；改用按 `(wheel, step, episode)` 键控的一次性过沿/落地主奖 + 必要时才加单调高水位净空增量，彻底杜绝刷分。
3. **校正轮碰撞几何中心**：核实 `as2w_sim.urdf` 与 `as2w.xml`，`FL/RL_foot` 碰撞圆柱中心相对 `foot` link 原点偏置 `y = +0.0546 m`（`FR/RR_foot` 为 `-0.0546 m`），半径 `0.086 m`。计算过沿位置与轮距时必须做刚体位姿偏置变换。
4. **保持盲走信息边界纯净**：第一阶允许先触后抬，不向部署 Student 提供台阶距离/接触真值，训练端先看触阶时软惩罚实际激活率，再按单变量逐项解绑。

## 2. 对 Codex 五个待核对问题的逐项答复

### 问题 1：如何区分“主动收腿”与“被动顶起”？需要哪些反例？
仅看轮心世界系高度上升无法区分。建议要求同时记录并交叉验证四项条件：
1. **机身系相对髋垂向缩短**：$\Delta z_{\text{hip}\to\text{wheel}, b} > 0.04\text{ m}$（排除底盘整体上仰或跳跃造成的轮心升高）；
2. **动作指令超前于关节收折**：小腿/大腿目标角先向折叠方向驱动（例如 `q_des_calf < q_actual_calf`），排除轮子硬顶立面导致的被动屈曲；
3. **垂向载荷先卸载**：轮地法向力 $F_z$ 降至低载荷阈值（如 `< 5 N`，迟滞去抖），排除轮子全程压在立面上被向上托举；
4. **非腾空支撑约束**：其余三轮中至少 2 轮保持有效支撑（排除四轮离地整机跳跃）。

**必测反例**：
- 反例 A（整机跳跃）：四轮 $F_z \approx 0$ 且底盘质心升高，不得计为主动收腿；
- 反例 B（被动顶弯）：`q_actual_calf` 收缩但 `q_des_calf >= q_actual_calf` 且法向力持续高载（`> 10 N`），计为被动顶起；
- 反例 C（纯仰头抬前轮）：世界系前轮升高，但机身系 $\Delta z_{\text{hip}\to\text{wheel}, b} \approx 0$，计为仰头而非主动收腿。

### 问题 2：第一阶可否先触后抬？连续阶如何检验不依赖固定步距？
- **同意第一阶先触后抬**：在随机起点距离、随机接近速度且穿插无台阶平地回合下，盲走 Student 在首触前无法获知台阶位置，先触后抬是合理的物理下限。
- **连续阶防记时起跳检验**：训练端以 28 cm 踏深为主并混入 25 / 42 cm；评测端专门加入**未见踏面深度**（如 `32 cm`、`36 cm`）与**多档速度**（`0.3 / 0.5 / 0.7 m/s`），分别统计第 1 阶与第 2/3 阶的“触阶到卸载延时”和“首触前指令变化”。若换踏深或变速后通过率骤降或空挥腿，说明存在记时过拟合。

### 问题 3：单阶落地奖励是否足以探索？何时加净空引导？如何防跳跃与反复踩沿？
- **同意先跑对照**：先对比“纯速度跟踪”与“速度跟踪 + 逐轮一次性有效落地奖励”。
- **触发净空引导的客观门槛**：若 10–12 cm 档在 500 轮内高阶有效过沿率仍 `< 10%`（探索冷启动不足），再单变量开启**单调高水位近阶净空增量**（参考 [rough.py:74-78](../../training/as2w_tasks/mdp/rough.py#L74-L78)）：对每个 `(wheel, step)` 维护本回合历史最高有效净空 `peak_lift`，只奖励 `(lift - peak_lift).clamp_min(0)`，退回或反复抬放得 `0` 分；并附加 `support_count >= 2` 门控防止跳跃刷分。

### 问题 4：双卡课程恢复与原点/reset 顺序如何保证一致？旧检查点如何公平对照？
核查 [on_policy_runner.py:446-520](../../training/loco_rl/runners/on_policy_runner.py#L446-L520) 与 Isaac Lab 地形接口，建议固定以下确定性顺序：
1. **保存**：各 rank 用 `dist.gather_object` 将 `(terrain_levels, terrain_types, curriculum_streak)` 发给 rank 0，连同 `world_size`、`num_envs_per_rank`、`terrain_signature`（子地形名/比例/行列数/块尺寸摘要）和 `schema_version` 写入 checkpoint 的 `curriculum_state`。
2. **恢复**：`load()` 先校验 `world_size`、`num_envs_per_rank`、`terrain_signature` 完全一致，再按 rank 写回 `terrain.terrain_levels`、`terrain.terrain_types` 和 `curriculum.streak`，并立即按同源逻辑更新 `terrain.env_origins[:] = terrain.terrain_origins[terrain_levels, terrain_types]`。
3. **强制重置**：在 `learn()` 进入 rollout 前执行完整 `env.reset()`，刷新机器人位姿到新原点并清空接触传感器、低通动作滤波与 6 帧历史缓冲（声明仅恢复课程分布，不恢复旧物理轨迹）。
4. **旧 5100 对照口径**：5100 无 `curriculum_state`，仅作外部固定基准参照；新实验组全部同起点并行分叉，另用一组小型配对实验专门验证“课程恢复 vs 清零”。

### 问题 5：12 cm 阶段目标与预算是否合理？如何兼顾用户 16 cm 目标与全向/停车/下楼？
- **完全赞同 12 cm 作 Stage 1 硬门禁（每支 1500 轮）**：轮半径 `8.6 cm`，12 cm 已经迫使策略突破硬滚上限，且 1500 轮即可低成本验证机制。
- **平滑衔接用户 16 cm 目标（对应 GB 50352 标准办公/教学楼梯）**：
  - 地形阶高配置直接预留 `4, 6, 8, 10, 12, 14, 16 cm`（[custom_terrains_cfg.py:49](../../training/as2w_tasks/terrains/custom_terrains_cfg.py#L49) 的 `StraightStairsCfg` 现成就有到 `0.16` 的阶高表）；
  - Stage 1 锁在 `4–12 cm` 过门禁；Stage 2 立即上推至 `14–16 cm`，并按实测触阶惩罚统计单变量验证解绑 `joint_margin (0.55 rad)`（16 cm 抬腿需 `Δcalf ≈ -0.94 rad`）与 `excess_action (3.0)`；
  - Stage 3 独立做平地静止锚点验证（10 s `< 3 cm`）；
  - Stage 4 将验证有效的步态配方、静止锚点与课程持久化合龙回全向全地形任务（含平地全向、下楼、推扰），再无缝接入 Mid-360s 与深度相机。
