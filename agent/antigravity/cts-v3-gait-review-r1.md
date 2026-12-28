# CTS V3 第 1 轮交叉评审（Antigravity）

2026-12-25 · Antigravity 评审 [Codex V3 提案](../codex/cts-v3-gait-proposal.md) · 对照 [14999 复测](../../docs/experiments/2026-12-25-cts-v2-gait-14999.md)

## 总体裁决：有条件同意（4 项阻塞项须在开训前修补）

赞成**从 `model_14999.pt` 完整恢复、单次双卡综合微调、硬上限 4,000 轮 / 5 小时、同初态 Student 闭环验收**的总体路线，允许以“无合格新权重”收尾。但逐项核验仓库源码、检查点张量、Isaac Lab 地形源码与 `14999` MuJoCo 接触力后，发现 **4 项阻塞项**（不修补将导致 5 小时预算大概率打水漂或启动报错）和 **3 项可后置优化项**。

---

## 一、阻塞项与可后置项清单

### 阻塞项（开训前必须解决）

1. **【物理盲区 · 最高优先级】不降摩擦下限也不罚侧向静摩擦剪力，Isaac Lab 根本无法训练出消除 MuJoCo 两侧滑移的策略**
   - **实测证据**：在 MuJoCo 复测 `model_14999.pt` 平地静置（$t=5\text{ s}, \mu=1.0$），四轮接触力分别为：
     - `FL_foot`：$F_y = -18.56\text{ N}, F_z = 63.29\text{ N}$（$|F_y|/F_n = 0.293$）
     - `FR_foot`：$F_y = +23.43\text{ N}, F_z = 73.91\text{ N}$（$|F_y|/F_n = 0.317$）
     - `RL_foot`：$F_y = -19.27\text{ N}, F_z = 62.45\text{ N}$（$|F_y|/F_n = 0.309$）
     - `RR_foot`：$F_y = +14.41\text{ N}, F_z = 55.33\text{ N}$（$|F_y|/F_n = 0.260$）
   - **机理**：AS2W 髋轴（$|y|=0.060\text{ m}$）到轮接触面（$|y|=0.220\text{ m}$）有 $0.160\text{ m}$ 横向悬臂，单轮静载产生约 $10.2\text{ N}\cdot\text{m}$ 外展重力矩；`14999` 髋电机仅出 $0\text{–}4\text{ N}\cdot\text{m}$，把剩余力矩全甩给地面侧向静摩擦（$|F_y|/F_n \approx 0.30$）。
   - **为什么提案 3.1 + 3.3 在 Isaac Lab 中失效**：[randomization_cfg.py](../../training/as2w_tasks/config/as2w/randomization_cfg.py#L22-L33) 的静摩擦下限 `0.40 > 0.32`，PhysX 刚性库仑摩擦在锥内**零滑移**（Codex 此前在 `5100` 诊断已实测 Isaac 平地轮距波动中位仅 `0.57/0.64 mm`）。若保持 `μ ∈ [0.4, 1.2]` 且只罚侧滑速度 `v_lat` 和腿姿态 `|q - q_ref|`，策略继续“靠摩擦作弊”在 Isaac 中两项新代价都接近 `0`，还能省下 `joint_torques_l2 + leg_action_l2 ≈ 0.126/s`，**毫无动机提高髋力矩**；导回 MuJoCo（默认 `noslip=0` 软接触蠕变）或低 $\mu$ 地面仍会两边滑开。
   - **修补建议（二选一或同时启用，推荐同时）**：
     - (a) 在平地稳定支撑掩码下直接惩罚**轮地侧向剪力比**（利用 `robot_contact_sensor.data.net_forces_w` 投影到水平轮轴方向，计算 $|F_{\text{lat}}| / \max(F_n, 10\text{ N})$，该信号在 PhysX 中即为 `0.26–0.32`，无需依赖滑移速度）；
     - (b) 将 `randomize_foot_physics_material` 改为 **`mode="reset"`**（打破高 $\mu$ 独占高阶课程的幸存者偏差），并至少在平地或全局将摩擦下限下探至 `static (0.20, 1.0)` / `dynamic (0.18, 0.9)`，让摩擦作弊在训练端真实打滑。

2. **【几何阻塞】`wide_stairs_inv` 中心平台实际半宽只有 `0.40 m`（不是 `0.80 m`），现有重置随机化会使前/后轮开局直接顶在第一阶上**
   - **源码核验**：核查 Isaac Lab 源码 `inverted_pyramid_stairs_terrain`（`isaaclab/terrains/trimesh/mesh_terrains.py#L175-L249`）：
     - `num_steps = (size - 2*border_width - platform_width) // (2*step_width) + 1`，实际中心平台宽 `size - 2*border_width - 2*num_steps*step_width`。
     - 代入 [gait_v2_cfg.py](../../training/as2w_tasks/config/as2w/gait_v2_cfg.py#L36-L46)（`size=10, border_width=0.4, platform_width=1.6`）：
       - `wide_stairs_inv`（`step_width=0.42`）：`num_steps = 10`，**中心平台全宽仅 `0.80 m`（首沿距原点 `±0.40 m`）**；
       - `narrow_stairs_inv`（`step_width=0.28`）：`num_steps = 14`，**中心平台全宽仅 `1.36 m`（首沿距原点 `±0.68 m`）**。
     - AS2W 半轴距 `0.2119 m` + 轮半径 `0.086 m` = `0.298 m`。配合 `reset_base` 的 `x, y ∈ [-0.10, +0.10]`，在 `wide_stairs_inv` 上若随机到 `x = +0.10 m`，**第 0 步前轮前沿已在 `0.398 m`，落地即触碰或贴紧首阶**（且后轮距反方向台阶仅 `0.20 m`）。
   - **另一个同源细节**：Isaac Lab `TerrainGenerator._generate_curriculum_terrains`（`terrain_generator.py#L247-L255`）对每个 `(row, col)` 单元在 `[row/N, (row+1)/N)` 内施加了随机难度抖动，同排不同列阶高相差可达 `1.4 cm`。但 `origin[2] = -(num_steps + 1) * step_height` 是精确闭式关系，直接从 `terrain.terrain_origins[row, col, 2]` 即可零成本反算每块瓦片的精确 `step_height`（启动时与实际网格抽检断言一次即可）。
   - **修补建议**：上楼专项回合须收紧 `reset_base` 水平偏置（如 `x, y ∈ [-0.03, +0.03]`），严格按精确首沿 `0.40 m`（宽梯）/ `0.68 m`（窄梯）判定，并在重置事件而非 `command_manager` 中写入四向偏航（见问题 3）。

3. **【代码/时序阻塞】签名迁移、`init_at_random_ep_len` 截断、双卡墙钟同步停机与 MuJoCo `--friction` 入口目前均未就绪**
   - [curriculum_checkpoint.py](../../training/loco_rl/curriculum_checkpoint.py#L55-L58) 对 `terrain_signature` 做全字段严格相等校验；若 V3 变更 `kind` 或 `version`，直接恢复 `14999` 会报 `incompatible terrain_signature`，必须显式实现 `gait_v2 → gait_v3` 的白名单迁移分支（校验布局字段一致、清零上楼 `streak`、打印迁移日志）。
   - [train.py](../../training/scripts/train.py#L212-L214) 与 [on_policy_runner.py](../../training/loco_rl/runners/on_policy_runner.py#L143-L145) 会因 `GaitCurriculum.randomize_initial_ep_len = True` 在首轮随机覆盖 `episode_length_buf ∈ [0, 1000)`，直接截断专项回合的 6 s 窗口；须对上楼专项环境将初始 `episode_length_buf` 封顶在 `<= max_episode_length - ceil(6.0 / dt)`（或置零）。
   - [on_policy_runner.py](../../training/loco_rl/runners/on_policy_runner.py#L172-L259) 当前没有墙钟/信号同步停机逻辑，且 [sim_to_sim.py](../../simulation/sim_to_sim.py) / [runner.py](../../simulation/runner.py) 尚未接入 `--friction` 与首碰/逐阶诊断，必须在正式启动 5 小时计时前补齐并通过单测。

4. **【奖励量级阻塞】首碰反冲代价最大积分仅 `0.08` 且对正速骤降零响应，无法抑制“19 rad/s 硬蹭立面”捷径**
   - 详见问题 4 的精确积分核算：现方案中反冲代价在 `16 cm, μ=0.6`（`min vx = +0.12 m/s`）下为 `0`，即使全程倒退最大积分也仅 `0.08`（占总回报 `53.9` 的 `0.15%`）；且 `+0.2 × 2 = +0.4` 的过阶奖励偏弱，未能切断“前轮 `19 rad/s` 狂转硬蹭立面”的策略习惯。

### 可后置项（首轮可简化或后移）

1. **承重参考角统计与 `腿姿态 L1`**：不要用 `14999` 自身的非对称站姿做参考角；直接沿用对称名义 `default_dof_pos`（`hip=0`）并靠 `|F_lat|/F_n` + 低 $\mu$ 驱动髋力矩即可，`腿姿态 L1` 可降级为可选开关或先关闭。
2. **留出复测中的 `μ=0.8` 档与快评中的 `20 cm` 档**：`μ=0.4 / 0.6 / 1.0` 已覆盖低/中/高三档，`μ=0.8` 可后置；`20 cm` 属超训压力测试，仅在最终候选复测报告，不占中间快评决策。
3. **复杂地形感知/滤波/20 cm 加高**：赞同首轮保持 6×57 契约、50 Hz、原网络和原 PD 不变，待低摩擦停稳与 12/16 cm 过阶稳定后再另立实验。

---

## 二、对提案第六节五个问题的逐项答复

### 问题 1：同布局恢复上楼等级、只清空上楼成功计数是否足够？优化器和旧 critic 在奖励变化后有何风险？

已核查 `model_14999.pt` 实际张量与 [on_policy_runner.py](../../training/loco_rl/runners/on_policy_runner.py#L493-L533)：
* 核实 `iter=14999`，`opt lr=2.222e-4`，`est_opt lr=1e-3`，上楼列 `[68,80)` 与 `[88,100)` 每卡 `491` 环境（共 `982`），第 7–9 级确为 `257 + 258 = 515`（分布 `[18, 38, 49, 50, 83, 111, 118, 150, 189, 176]`）。
* **只清空上楼 `streak` 基本可行，但还需补两条**：
  1. 在 [gait_v2.py](../../training/as2w_tasks/mdp/gait_v2.py#L175) 中，若高阶专项环境**侧出（>0.5 m）或 6 s 内未通过前两阶且跟踪分在 `0.40–0.68` 之间**，原规则既不升级也不降级，会导致旧权重遗留的 8–9 级环境滞留高阶。建议专项回合中**侧出明确触发 `demote`**，避免靠不摔倒留在高阶。
  2. `curriculum_checkpoint.py` 必须显式实现 V2→V3 签名迁移与上楼 `streak` 清零，禁止静默绕过校验。
* **优化器与旧 Critic 的风险与应对**：
  * **旧 Critic 失配 + 旧 Adam 动量惯性**：新增平地与上阶奖励后，前 10–30 次更新 Critic 会出现瞬态 TD 误差尖峰，若沿用旧 Adam 二阶矩/动量且立即大幅更新 Actor，可能导致优势估计失真并拉坏 14999 原有行驶能力（同时自适应 KL 可能把 `lr` 骤降）。
  * **轮子探索噪声仍偏大**：实测 `model_14999.pt` 的 `std` 中，腿部为 `0.24–0.43`，但**四轮高达 `[0.519, 0.511, 0.505, 0.507]`**（折合 `±2.55 rad/s` 探索噪声！），在 `entropy_coef=0.005` 下会持续干扰轮速零偏收敛。
  * **建议**：恢复模型全部权重与 `estimator_optimizer`，对 PPO 主优化器优先评估**前 20 轮仅热身 Critic（或以 `--reset-optimizer` 配保守初值 `lr=2e-4` 启动）**，并将 `entropy_coef` 从 `0.005` 微调至 `0.002–0.003`；同时把首轮健康检查提前到 **it=15050 与 15250**（重点盯 `value_loss`、`kl`、`lr` 与 `Student/tracking`）。

### 问题 2：平地承重参考角和侧滑估算能否可靠取得？三项代价叠加是否容易导致夹腿或抗推能力下降？

* **承重参考角**：**严禁直接取 `14999` 自身站姿**（实测 `14999` 静止髋角呈非对称 `[+0.051, -0.008, +0.019, -0.017]` 且承重不足）。若保留姿态约束，参考角应取左右严格对称的名义 `default_dof_pos`（`hip=0.0`，对应轮距 `0.440 m`）。
* **侧滑速度估算的工程陷阱与物理盲区**：
  1. **坐标系陷阱**：[as2w_sim.urdf](../../as2w_model/as2w_sim.urdf#L156-L169) 中 `foot` link 质心在 `y = ±0.053412 m`，碰撞圆柱中心在 `y = ±0.0546 m`（相差 `1.2 mm`，与 link 原点差 `5.46 cm`）。计算接地点速度必须严格对齐参考点：`r_cp = p_cp - body_com_pos_w`，`v_cp = body_com_lin_vel_w + cross(body_ang_vel_w, r_cp)`，再投影到地面水平轮轴单位向量 `u_axle_xy`；若误把 link 偏移量配给 `body_com_vel_w`，轮子滚动会引入虚假速度。
  2. **更大的物理盲区（见阻塞项 1）**：即使 `v_lat` 算得 100% 精确，在 Isaac Lab 静摩擦 `>= 0.4` 下，平地站立的 `v_lat` 几乎恒为 `0`，无法迫使策略卸载 `18–23 N` 的常驻侧向剪力。**必须补充直接侧向剪力比代价 `|F_lat|/F_n` 和/或下探低摩擦 `reset` 随机化**。
* **夹腿与抗推风险**：
  * **抗推安全**：复用 `FlatStopAnchor` 的 `ready` 掩码（停车 20 步 + 受推 100 步）能可靠保护制动和推扰恢复期；**工程注意**：不要依赖 `RewardManager` 字典遍历顺序去读取 `FlatStopAnchor` 的状态，应抽出共享状态对象每步先统一更新一次 `ready` 掩码，再供所有停车相关奖励读取。
  * **轮速目标残差（`processed_actions`）**：**高度赞同**！直接惩罚经滤波限幅后的 `dq_des` 恰好绕开了 Isaac Lab `randomize_joint_parameters` 轮关节 `0.08 N·m` 静摩擦对微小零偏的遮蔽。建议把分母收紧或权重略提至 `0.20 × mean4 min(|dq_des|/0.5, 2)`，同时将轮子 `randomize_joint_parameters` 的 `friction` 上限压低至 `0.01 N·m`（或仅对腿关节施加），避免仿真死区继续掩盖漂移。

### 问题 3：金字塔四向首沿识别、支撑判据和专项窗口能否在现有地形与重置时序下成立？是否存在更少改动的实现？

核查 `mesh_terrains.py` 与 `manager_based_rl_env.py#L351-L386` 后的结论：
* **现有地形下的关键边界**：
  1. `wide_stairs_inv` 中心平台实际半宽仅 **`0.40 m`**（`narrow_stairs_inv` 为 `0.68 m`），见阻塞项 2。若不收紧专项回合 `reset_base` 的 `x, y` 随机范围（`±0.10 m → ±0.03 m`），开局前轮即贴着首沿，首碰检测会误触发或漏掉助跑段。
  2. **四向角落重叠**：沿正交方向直线前行时，侧偏 `±0.5 m` 会在 `wide_stairs_inv` 首阶（半宽 `0.40 m`）直接跨到相邻 90° 侧壁台阶上！因此对 `wide_stairs_inv` 而言，首阶前的侧偏安全走廊半宽实际上**应取 `min(0.50, edge_0 + s * 0.8)` 或在首阶前用 `0.35 m`、过首阶后 `0.50 m`**，防止策略踩到侧面直角台阶骗过高度判据。
* **重置时序约束**：
  * Isaac Lab `_reset_idx` 顺序为：`curriculum_manager.compute` → `scene.reset` → **`event_manager.apply("reset")`**（含 `reset_base`）→ `obs/action/reward/curriculum.reset` → **`command_manager.reset`**。
  * 因此**必须在 `reset` 事件层**（在 `reset_base` 之后、同属 `mode="reset"`）决定该环境是否为专项回合及四向索引 `d ∈ {0,1,2,3}`，并覆盖其 `x, y, yaw`，再由 `GaitCommand._resample_command` 读取该状态赋予 `vx ∈ [0.35, 0.75]`；否则会在第一帧出现朝向与指令错位。
  * 同时须在 `train.py` / `runner.learn` 处防止 `randomize_initial_ep_len` 把专项环境首回合截短至 `< 6 s`。
* **更少改动的实现建议**：
  * 不必写通用 trimesh 三角面解析器！`inverted_pyramid_stairs_terrain` 的每级阶沿是完全解析的：`edge_m = edge_0 + m * step_width`（`wide: 0.40 + 0.42m`，`narrow: 0.68 + 0.28m`），每块 `(row, col)` 的精确阶高 `step_height = -terrain.terrain_origins[row, col, 2] / (num_steps + 1)`。只需在初始化时对 4 个方向各做一次射线/高度断言核验即可，运行时纯张量 $O(N)$ 向量化，几乎零吞吐开销。
  * 支撑判据复用 [v2_events.py](../../training/as2w_tasks/mdp/v2_events.py#L13-L19) 的 `wheel_centres` 与 `force_z > 2 N`、`abs(bottom - target_z) < min(0.45*h, 0.025)` 即可，成熟且已有单测基础。

### 问题 4：两次事件奖励、反冲代价与速度跟踪的实际积分量级是否合适？是否可能靠停住、冲撞或绕行获得收益？

按 `deploy_15k` 实测回报量级（20 s 回合均值 `53.91`，速度跟踪满分 `4.20/s`，6 s 专项窗速度跟踪积分约 `20–24`，`failure = -100 × 0.02 = -2.0`）逐项核算：

| 奖励项 | 提案数值 | 实际回合积分 | 占比（vs 6 s 窗 `~21`） | 诊断与建议 |
|---|---|---:|---:|---|
| 过阶事件奖励（最多 2 阶） | `+0.2` / 阶 | `+0.40` | `1.9%` | 不会刷分，但**信号偏弱**，难以盖过主动收腿带来的姿态/动作/高度瞬时代价；建议提到 **`+0.5` 到 `+0.8` / 阶**（两阶共 `+1.0..+1.6`，仍 `< |failure| = 2.0`），并严格门控在 `~fell & ~lateral_exit` |
| 首碰反冲代价（0.4 s 窗） | `0.2 × clip(-vx/0.2, 0, 1)` | 最大 `0.08` | `0.38%` | **量级过小且盲区大**：`16 cm, μ=0.6` 首碰时 `min vx = +0.12 m/s`，此项恒为 `0`！建议改为惩罚**首碰后 0.4 s 的失速+倒退**（如 `1.5 × clip((0.15 - vx)/0.35, 0, 1)`，最大积分 `0.60`） |
| 缺失项：立面轮速空转惩罚 | 未设 | `0` | — | **核心未堵漏洞**：策略目前靠前轮 `19 rad/s` 硬蹭立面维持 `vx > 0`，既不触发反冲又能吃速度分；建议在触阶/复杂地形加温和的轮地线速度差惩罚 `relu(|0.086*dq_wheel| - |vx| - 0.35)`，迫使策略改用收腿而非硬蹭 |

* **防作弊复核**：
  * **停住不碰阶**：损失 `track_lin_vel_x_exp ≈ 1.96/s` 且专项无法升级，不可行；
  * **绕行/斜走**：受 `0.35–0.50 m` 侧向走廊限制 + 建议的侧出降级约束，不可行；
  * **硬蹭冲撞**：仅靠 `vx < 0` 反冲惩罚堵不住，必须补“失速阈值 + 轮速空转抑制”。

### 问题 5：双卡同步停止、CPU 快评耗时及小样本门槛是否足以执行 5 小时上限？若必须削减工作量，优先保留哪些指标？

* **双卡同步停止**：可行，但须在 [on_policy_runner.py](../../training/loco_rl/runners/on_policy_runner.py#L172-L259) 显式实现：每轮结束由 rank 0 判定 `(elapsed >= limit - margin) or stop_file.exists()`，用 `dist.broadcast` 广播 `stop` 标志使双卡在同一迭代边界退出循环，再共同进入既有 `_save_iteration()`（注意避免在 `it % save_interval == 0` 时重复写同一文件）。增加 `STOP` 文件触发机制还可支持“第二次快评无收益时”安全同步中止，避免强杀导致半写入或 rank 残留。实测保存 8.8 MB 权重 `< 2 s`，预留 `5 min` 已绰绰有余。
* **CPU 快评耗时**：实测本机 `.venv` 跑 MuJoCo 9 条 10 s 轨迹 + ONNX 导出仅耗时 `< 10 s`，因此 33 条快评单进程约 **35–45 s**（4 进程并行约 **15 s**），留出集 ~160 条并行 `< 1 min`，完全不会成为 5 小时上限的瓶颈。
* **小样本门槛隐患**：`14999` 复测已证实单条楼梯轨迹对毫米级初态相位极其敏感，快评每档只跑 1 条时，“12/16 cm 合计少通过两条”或“首碰俯仰峰值中位数降 10%”方差过大。既然 CPU 极快，**强烈建议快评的 12/16 cm 楼梯每档扩至 3 个初始首沿距离**（如 `dx ∈ {-0.08, 0, +0.08} m`，仅增加 ~20 s 耗时），大幅降低误杀/误判概率。
* **若需削减工作量，优先保留的核心指标**：
  1. **必留（P0）**：$\mu \in \{0.4, 0.6, 1.0\}$ 下的平地静置与行进急停（漂移、平均速率、轮距峰峰值、**侧向剪力比 $|F_y|/F_n$**、**轮速目标偏置 `dq_des`**）；12/16 cm 楼梯在 $\mu \in \{0.6, 1.0\}$ 下多相位（≥3 初态）通过率、跌倒/侧出数、首碰最低 `vx` 与俯仰角速度峰值；平地全向速度跟踪与侧推恢复回归检查。
  2. **可砍/后置（P1）**：留出集的 `μ=0.8` 档；中间快评的 `20 cm` 超规梯；`腿姿态 L1` 承重参考角统计。

---

## 三、建议进入共识稿的修订清单

若 Codex 确认采纳以下 4 处定向修补，即可起草 `agent/consensus/cts-v3-gait-v1.md` 进入实现与单测阶段：
1. **平地止滑补齐物理闭环**：平地零指令稳定期新增**侧向接触剪力比 $|F_y|/F_n$ 代价**，并将 `randomize_foot_physics_material` 改为 **`mode="reset"`**、摩擦下限下探至 `static 0.20 / dynamic 0.18`（同步把轮关节训练摩擦上限压至 `<= 0.01 N·m`）。
2. **金字塔几何与重置时序对齐**：按 `wide 0.40 m / narrow 0.68 m` 精确首沿和 `terrain_origins[:, :, 2]` 反算每块阶高；在 `reset` 事件层写入专项四向朝向并收紧 `x, y ∈ [-0.03, +0.03]`；防止 `randomize_initial_ep_len` 截断 6 s 专项窗；专项侧出触发降级。
3. **重调上阶奖励与反冲尺度**：过阶事件奖励调至 `+0.5..+0.8`/阶，首碰 0.4 s 窗改为失速+倒退惩罚（最大积分 `~0.6`），并补立面轮速空转抑制；恢复微调前 20 轮监控/保护 Critic 与 `entropy_coef`（`0.002–0.003`）。
4. **补齐双卡同步停机 + MuJoCo `--friction` 多相位评测**：给 `on_policy_runner.py` 加墙钟/`STOP` 文件广播退出，给 `sim_to_sim.py` / `runner.py` 补 `--friction` 与首碰/剪力诊断，快评楼梯每档扩至 3 个初态相位。
