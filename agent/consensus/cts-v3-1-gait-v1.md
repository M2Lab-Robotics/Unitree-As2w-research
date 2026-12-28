# CTS V3.1 左右对称防跑偏、稳态停车与 16 cm 全地形从头训练执行方案

> **主题**：cts-v3-1-gait · **版本**：v1 · **状态**：In Progress（用户确认取消两组短跑，执行单次组合验证）
> **日期**：2026-12-26
> **来源**：[Antigravity 提案](../antigravity/cts-v3-1-gait-proposal.md) · [Codex R1 评审](../codex/cts-v3-1-gait-review-r1.md) · [V3 共识](cts-v3-gait-v1.md) · [V3 选模记录](../../logs/rsl_rl/cts-v3-gait/2026-12-25_17-02-17/selection.json)
> **签字记录**：Antigravity（已确认起草，已逐项核验并合入 R1 四项阻塞修订） · Codex（2026-12-26 完成技术复核，执行范围见第五节）

---

## 一、R1 四项阻塞项裁决与归因实验设计

已逐项核验 Codex R1 指出的源码位置与事实，全部属实并按如下口径合入本共识：

| 阻塞项 | 源码核实 | v1 裁决 |
|---|---|---|
| 1. 双卡 CTS 无法直接启用现有镜像分支 | [ppo.py](../../training/loco_rl/algorithms/ppo.py#L61) 在 `distributed` 与 `CTS` 两处拒绝 `symmetry_cfg`；[通用分支](../../training/loco_rl/algorithms/ppo.py#L446) 只传 `history`、单侧 `detach`、键名为 `mirror_loss_coeff` | **保持原有两处拒绝不变**，新增仅面向 `CTSActorCritic` 的 `cts_mirror_coef: float = 0.0` 与 `cts_mirror_distill: bool = False`。在 `PPO.update()` 复用当前 minibatch `mu_batch`，镜像侧直接调用 [`_actor_mean((M_hist(obs_batch), M_critic(critic_obs_batch), roles[0]))`](../../training/loco_rl/modules/cts_actor_critic.py#L66)（不调 `act_inference`、不重采样分布），双侧均值均保留梯度：`F.mse_loss(mu_mirror, M_act(mu_batch))`；Student 行在原侧与镜像侧均经 `_actor_mean` 内部 `.detach()` 严格阻断梯度。在 [`_fit_student()`](../../training/loco_rl/algorithms/ppo.py#L219) 将原样本与镜像样本等权合并为单次反传与梯度平均：`0.5 * MSE(z_s(h), sg(z_t(c))) + 0.5 * MSE(z_s(M_hist(h)), sg(z_t(M_critic(c))))`。镜像蒸馏不假定隐空间等变，最终以导出纯 Student 在成对镜像历史上的动作残差验收 |
| 2. 从头训练与旧预算绑定冲突 | [train.py](../../training/scripts/train.py#L176) 仅对 V3 挂载 `Budget` 并硬检 `19000/4000`；[runner](../../training/loco_rl/runners/on_policy_runner.py#L149) 将首窗清零绑在 `Budget` 内；[gait_budget.py](../../training/loco_rl/gait_budget.py#L12) 硬编码 `295 min` 与 `ramp(it)`（在 `0–14999` 恒为 `0.05`） | **将首窗清零与预算解耦**：凡命令项含 `window.special` 均在随机初始回合长度后执行 `episode_length_buf[cmd.window.special] = 0`。保留 `AS2W-CTS-V3-Gait-v0` 原 `19000/4000/295min` 分支不动。为 `AS2W-CTS-V3-1-Gait-v0` 独立定义 `V31Budget`：① 支持 `it=0` 冷启动（全量 `0..14999` 共 `15,000` 次更新、`1,474,560,000` 转换）及同签名 `gait_v3_1/version=1` 双卡完整恢复（恢复模型、两套优化器与课程，不回放物理轨迹；按 `remaining = min(max_iterations, target_iterations - current_learning_iteration)` 计算剩余轮数，当 `loaded_iter == target_iterations - 1` 时零更新干净退出、不重跑末轮）；② 独立定义增量渐入 `v31_ramp(it, warmup=1000) = 1.0 if warmup <= 0 else min(1.0, max(1 / warmup, (it + 1) / warmup))`，V3 基础项从 `it=0` 即满权重 `1.0`，仅 V3.1 新增惩罚与 `stop_slip` 增量按全局 `it` 在前 `1,000` 轮线性渐入（断点恢复按全局 `it` 续接；50 轮 Smoke Test 设 `warmup=0` 强制满权重）；③ 全量长训软收尾 `23h 45m`（`1425 min`）、外层 `timeout --signal=KILL` 硬上限 `24h 00m`（`86400 s`），50 轮双卡实测 `s/iter` 后复核，超时触发同步保存并如实报告实际步数 |
| 3. 新选模计划不会由旧监督器执行 | [manage_gait_v3.py](../../simulation/manage_gait_v3.py#L50) 硬编码 `16000/17000/18000` 且严重回退时读 `it - 250`（与 `save_interval=500` 冲突）；[gait_selection.py](../../simulation/gait_selection.py#L43) 仅支持单基线 | 新建独立监督器 `simulation/manage_gait_v3_1.py`（不改 `manage_gait_v3.py`），`save_interval=500`，监控快照 `(3000, 6000, 9000, 11000, 12500, 14000)` 加实际末轮检查点。当 `it >= 6000` 检出相对 V2 `14999` 为 `severe` 时，动态查找磁盘已落盘的最近前序 `model_<prev>.pt` 复核（兼容 500 间隔、缺档与断点续训），连续两次已评快照 `severe` 则写 `STOP` 同步退出。扩展 `gait_selection.py` 支持双基线（V2 `14999` + V3 `16000`）对照、预注册排序与无合格候选处理 |
| 4. 组合改动无法单独归因 | 仅靠 V3 曲线不能单独证伪“缺乏镜像”或“从头训练”哪个是主因；按[协作规范](../README.md)需先区分单变量归因与组合验证 | 用户决定取消两次 1500 轮短跑，保留镜像开关，单次长训仅评价组合效果。 |

---

## 二、默认配置规格与可选消融开关

### 2.1 契约锁定与任务命名

- 新建 `experiments/cts-v3-1-gait/`，注册任务 `AS2W-CTS-V3-1-Gait-v0` 与 `AS2W-CTS-V3-1-Gait-Play-v0`；**V2、V3 代码、配置与检查点完全保留不动**。
- 保持 50 Hz 控制、最新帧在前的 `6 × 57 = 342` 维 Student 输入、`255` 维 Critic 输入、`32` 维 `L2Norm` 隐变量、`16` 维动作、原 5 Hz/15 Hz 一阶低通滤波、限位与 PD 增益。部署端无需镜像逻辑。
- 保留[课程签名与拓扑校验](../../training/loco_rl/curriculum_checkpoint.py#L54)，V3.1 独立使用 `kind="gait_v3_1", version=1`（含完整地形参数与阶梯几何）。

### 2.2 左右镜像变换与扫描网格表

依据 [robot_config.py](../../training/as2w_tasks/config/as2w/robot_config.py#L10)、[as2w.xml](../../as2w_model/as2w.xml)、[observations_cfg.py](../../training/as2w_tasks/config/as2w/observations_cfg.py)、[vec_env.py](../../training/as2w_tasks/vec_env.py#L17)、[rough_cfg.py](../../training/as2w_tasks/config/as2w/rough_cfg.py#L15)、[rough.py](../../training/as2w_tasks/mdp/rough.py#L6) 与 [scene_cfg.py](../../training/as2w_tasks/config/as2w/scene_cfg.py#L123) 核验的精确对合变换（$M^2 = I$）：

- **动作 $M_{\text{act}}$（16 维）**：置换 `FR(0,1,2)↔FL(3,4,5)`、`RR(6,7,8)↔RL(9,10,11)`、`FR_foot(12)↔FL_foot(13)`、`RR_foot(14)↔RL_foot(15)`；**仅髋关节 `0,3,6,9` 取 `-1`**，大腿/小腿/轮子保持 `+1`。
- **单帧 $M_{57}$（57 维）**：`ang_vel[0:3]` `(-wx,+wy,-wz)`；`gravity[3:6]` `(+gx,-gy,+gz)`；`commands[6:9]` `(+vx,-vy,-wz)`；`dof_pos[9:25]`、`dof_vel[25:41]`、`actions[41:57]` 均按 $M_{\text{act}}$。
- **历史 $M_{\text{hist}}$（342 维）**：按 `(B, 6, 57)` 对 6 帧各自施加 $M_{57}$（保持最新帧在前）。
- **Critic $M_{\text{critic}}$（255 维）**：`[0:57]` 按 $M_{57}$；`base_lin_vel[57:60]` `(+vx,-vy,+vz)`；`scan[60:247]`（`187 = 11×17`，`ordering="xy"`）局部索引满足 `17*r + c → 17*(10 - r) + c`（`0↔170`、`16↔186`、`85` 固定），**运行时仍由原始 `grid_pattern` `(x, y)` 坐标建表**并断言 $M^2 = I$ 且坐标误差 `< 1e-6`；`loaded[247:251]`、`clearance[251:255]` 置换 `0↔1, 2↔3`。默认 privileged Teacher 从第 57 维开始切片。
- **默认值与诊断**：`cts_mirror_coef = 0.5`（16 维原始动作均值等权 MSE），`cts_mirror_distill = True`；`cts_metrics.py` 按样本数跨卡汇总分报腿、轮及 Teacher/Student 角色镜像误差。

### 2.3 上阶专项防跑偏、失速与首碰俯仰

- 沿用 V3 正交 6 s 上阶专项窗（上楼列 50%、`0.35–0.75 m/s`、窗内无推扰、`+0.6 × 2` 过阶积分、[`wall0 | wall1`](../../training/as2w_tasks/mdp/gait_v3_rules.py#L77) 立面检测、宽踏面首阶前走廊限 [0.35 m](../../training/as2w_tasks/mdp/gait_v3_rules.py#L63)、失败降级清 streak、两阶通过且全回合无跌倒才允许窗后 `oob` 计存活）。
- 所有依赖窗口的奖励（包括角速度跟踪）共用按 `common_step_counter` 缓存的当前步状态。在首次读取时保存更新前的 `was_active`，每步只推进一次 [窗口](../../training/as2w_tasks/mdp/gait_v3.py#L157)。角速度奖励可能先执行，仅在 update 内保存会读到上一帧。首步、侧出当步、两阶完成当步均使用专项 std，下一步恢复 0.28。

| 项 | 默认公式与门控（每秒率，由环境乘 `dt`） | 渐入 |
|---|---|---|
| `track_ang_vel_z_exp` | **仅 `was_active` 为真时**改用 `std = 0.20`，其余场景保持 `0.28`；`GaitCommandCfg.tracking_std` 维持 `0.28` | 基础项（`1.0`） |
| 新增 `step_align` | 权重 **`-0.10`**，掩码 `was_active & ~fell`；`yaw_err = atan2((fwd_xy * side).sum(-1), (fwd_xy * axis).sum(-1))`，`lat_err = (body_xy * side).sum(-1)`，单步率 `(yaw_err/0.15)^2.clamp_max(4) + (lat_err/0.20)^2.clamp_max(4)`（饱和 `-0.80/s`）。记录每窗累计成本与提前侧出率 | 乘 `v31_ramp` |
| 修正 `step_stall` | 权重 **`-1.50`**，阈值由固定 `0.15` 改为相对指令 `((0.4 * cmd_speed - vx_axis) / 0.35).clamp(0, 1)`，掩码 `valid & (first > 0) & (ticks - first < 20)`；`first` 仅由 `wall0` 触发 | 基础项（`1.0`） |
| 保留 `step_spin` | 权重 **`-0.20`**，保留 `wall0 | wall1` 阻塞检测；新增报告有效专项窗数、首碰率、首碰后条件失速率、`blocked >= 3` 比例 | 基础项（`1.0`） |
| 新增 `step_pitch` | 权重 **`-0.30`**，严格掩码 `valid & (first > 0) & (ticks - first < 25)`（首碰当步差值 `0`，退出后 `valid` 置假防 `ticks` 冻结持续扣分）；单步率 `((root_ang_vel_b[:, 1].abs() - 0.6) / 0.8).clamp(0, 1)^2` | 乘 `v31_ramp` |

### 2.4 轮地摩擦与平地稳定期强化

- **轮地摩擦（启动缓存 CPU 缓冲，总 4,000 桶，回合 `reset` 四轮同桶）**：
  - 平地 2,000 桶：维持静摩擦 `[0.20, 0.80]`、动摩擦 `[0.18, 0.70]`（`μ_d ≤ μ_s`）。
  - 复杂地形 2,000 桶：下探至静摩擦 **`[0.30, 1.20]`**、动摩擦 **`[0.26, 1.10]`**（`μ_d ≤ μ_s`，期望 `μ_s ≤ 0.45` 占比 `1/6 ≈ 16.7%`）。
  - 超出原有 [分桶](../../training/as2w_tasks/mdp/gait_v3.py#L116) 粒度，新增单独统计高等级（`level >= 7`）上楼专项窗中 `μ_s ≤ 0.45` 的实际占比、通过率与跌倒率。
  - 轮轴关节摩擦 `(0.0, 0.01)`，腿关节摩擦 `(0.0, 0.08)`。
- **平地稳定期（沿用 25% 运动转停车与 `zero_ticks ≥ 20 & since_push ≥ 100` 门控）**：
  - `stop_slip`：权重 **`-0.40 * (1.0 + v31_ramp)`**（由 `-0.40` 线性渐入至 **`-0.80`**），保留 `ready` 门控。
  - 新增 `stop_leg_vel`：权重 **`-0.15`**（乘 `v31_ramp` 与 `ready`），`dq_leg.square().sum(1).clamp_max(4.0)`（满幅封顶 `-0.60/s`，避免 12 关节各 `2 rad/s` 时达 `-7.2/s` 盖过跟踪回报上限 `4.2/s`）；另报饱和率与稳定期腿速 RMS（区分抖腿与慢漂）。

### 2.5 PPO 超参与后置消融开关

默认配置对齐 [GaitV2RunnerCfg](../../training/as2w_tasks/config/as2w/agents/rsl_rl_ppo_cfg.py#L88)：`learning_rate = 5e-4`（adaptive, `desired_kl = 0.01`）、`entropy_coef = 0.005`（固定）、`num_learning_epochs = 5`、`num_mini_batches = 4`、`gamma = 0.99`、`lam = 0.95`、`save_interval = 500`、`seed = 42`、`num_envs = 2048/rank`（双卡共 `4,096`）。

**留作后续单变量消融的可选开关（默认关闭）**：2× 镜像数据扩增、腿/轮不等权 Mirror MSE、后期熵退火（`0.005 → 0.003`）、直行非专项段 `std = 0.20`（须用正向 `vx` 且 `vy/wz` 近零门控）、后期 `save_interval = 250` 加密保存。

---

## 三、预注册评测、选模与双基线验收规则

现有 51 条快评与 165 条留出网格已参与问题诊断，显式标注为**历史回归集**。

1. **51 条快评排序（每快照一次）**：排除相对 V2 `14999` 判为 `severe=True` 的快照后，按 `(-passes_12_16, +stair_lateral_exits_12_16, +low_mu_stop_drift_median, +iteration)` 字典序选出唯一候选；无合格候选则输出 `{"candidate": null, "eligible": false}` 结束。
2. **165 条单次双基线复测**：在同一评测器重跑 **V2 `14999`**、**V3 `16000`** 与首选候选三份纯 Student，跨策略校验同序 `case`、场景 XML 摘要与 MuJoCo 版本一致。每个网格内的 model 摘要应唯一并与本次 ONNX 文件匹配，不要求三个策略的模型摘要相同。
3. **`eligible` 硬门控（须同时满足 A、B、C）**：
   - **A. 对 V2 `14999`**：保留 V3 全部原 `eligible` 门槛（低摩擦停车漂移与静置侧滑中位数均降 ≥30%，平地无新增跌倒，三轴归一化跟踪误差中位数各自增量 ≤0.10（绝对差，沿用旧选择器），稳态 `speed/yaw/shear_p95/push/span0/span1` 不恶化，12/16 cm 各 `h×μ` 组通过不降、跌倒与侧出不增，共同通过且首碰样本 `n ≥ 5` 且 `peak_pitch_rate` 中位数降 ≥15%）。
   - **B. 对 V3 `16000`**：`12 + 16 cm` 总通过数 `>= 37 / 60`；每个 `12/16 cm × μ` 分组跌倒数与侧出数均不增加；低摩擦停车漂移中位数不高于 V3（严格使用本次同网格复算的 V3 中位数，不四舍五入）。
   - **C. 防跑偏硬门控（对 V3 `16000`）**：在 `12/16 cm` 与 V3 `16000` 的共同成功样本（`n ≥ 5`，不足则判不通过）上，以楼梯 `+X` 轴与 `y=0` 中线为零点（保留初始位姿偏置，逐控制步采 `atan2(xmat[3], xmat[0])` 基座航向角与 `xpos[1]` 横坐标），10 s 峰值绝对航向误差 `peak_abs_yaw_deg` 与 10 s 峰值绝对横偏 `peak_abs_y_m` 中位数**均不增加，且至少一项严格下降**。
4. **必报诊断项（不作硬门控）**：`20 cm` 压力测试（单列报告）、二阶通过时刻（`pass2`）与 `10 s` 的偏航/横偏及全组 P95 与失败数、首碰后 `0–0.5 s` 与 `0.5–1.0 s` 分段俯仰峰值（对应 [eval_gait_v3.py](../../simulation/eval_gait_v3.py#L126) 的 50 步窗）、稳定期腿速 RMS、冻结 6 帧对称输入 `policy_lr_asym`，以及在真实留出历史镜像对上的纯 Student 动作残差 `||π_s(M_hist(h)) - M_act(π_s(h))||`。

---

## 四、分阶段实施清单、文件所有权与放行门禁

### 4.1 原拟分工（本轮执行安排见第五节）

| 范围 | 负责方 | 文件清单 |
|---|---|---|
| 训练端与实验配置 | 主实现方（提议 Codex） | `training/as2w_tasks/mdp/symmetry.py`、`training/as2w_tasks/mdp/gait_v3_1.py`、`training/as2w_tasks/config/as2w/gait_v3_1_cfg.py`、`training/as2w_tasks/config/as2w/__init__.py`、`training/as2w_tasks/config/as2w/agents/rsl_rl_ppo_cfg.py`、`training/loco_rl/algorithms/ppo.py`、`training/loco_rl/runners/on_policy_runner.py`、`training/loco_rl/gait_budget.py`、`training/loco_rl/curriculum_checkpoint.py`、`training/loco_rl/cts_metrics.py`、`training/scripts/train.py`、`experiments/cts-v3-1-gait/*`、`as2w.py` |
| 评测、监督与独立单测 | 评测/复核方（提议 Antigravity） | `simulation/eval_gait_v3.py`（仅追加诊断字段，不改旧场景网格）、`simulation/gait_selection.py`、`simulation/manage_gait_v3_1.py`、`tests/test_gait_v3_1.py`、`tests/test_gait_v3_1_selection.py`、以及训练端代码交叉审查 |

### 4.2 三道顺序放行门禁

1. **CPU 单测与双进程 Gloo**：
   - `M_act / M_57 / M_hist / M_critic` 对合性 $M^2 = I$ 及与真实 `grid_pattern` 坐标误差 `< 1e-6`；
   - 非对称输入下分别用全 Teacher、全 Student、混合掩码隔离 `mirror_loss.backward()` 并**立即检查 `.grad`**（未清零前）：Actor 应有梯度、Teacher 仅在含 Teacher 行时有梯度、Student `.grad` 必须为 `None` 或全零；蒸馏单独反传仅 Student 有梯度；双卡更新后参数一致；
   - 奖励正反例：`was_active` 覆盖侧出退出当步；窗口退出后 `ticks` 冻结时 `step_pitch` 为零；`stop_leg_vel` 封顶 `4.0`；`step_stall` 相对阈值与 `wall0/wall1` 计数；
   - 生命周期：冷启 `it=0`、中途续训 `15000 - (iter + 1)`、末轮 `14999` 零更新退出；监督器 500 间隔前序快照动态回查与缺档模拟。
2. **Isaac 无更新小环境自检 + 双卡 50 轮 Smoke Test（`warmup=0` 满权重）**：
   - 关闭观测噪声，在 Isaac 中将真实机器人状态与地形同步左右翻转（含非零横移与转向，防止恒等映射蒙混过关），核对实采观测与 `M_hist / M_critic` 一致；
   - 双卡 50 轮实测显存峰值、`s/iter`（据此复核 24 h 上限是否充裕）、`Loss/symmetry`、leg/wheel 分组镜像误差及条件事件命中计数。
3. **`0 → 14,999` 双卡正式长训与三策略留出归档**：
   - 保留 V2 `14999` 与 V3 `16000` 检查点与部署包不动；任何结果均不自动覆盖部署策略。

---

## 五、Step 4 技术复核与执行记录

**Codex · 2026-12-26**。认可第一节的专用 CTS 分支、基础奖励与增量分离、独立预算和双基线选择。以下细节优先于前文简写。

1. **执行预算**。用户明确取消两组对照，节省 294,912,000 转换。单测、Isaac 自检及双卡 50 轮满权重验证通过后，由 tmux 从零启动 15000 轮，禁止加载 smoke 权重。
2. **结论边界**。保留镜像诊断，不能单独归因。
3. **停车与防偏**。沿用 V3 实测漂移严格门槛。2 cm 相对历史 0.01656 m 会放宽约 21%，目前没有重复评测证据支持此容差。共同成功集按 case 配对，防偏无需首碰条件，俯仰保留首碰条件。缺失峰值不补零。MuJoCo 观察器在控制步末采姿态，镜像输入取 [runtime](../../deploy/common/runtime.py#L93) 实际送入 ONNX 的历史，额外推理不得推进滤波器或写回上次动作。
4. **实现分工**。本轮由 Codex 负责训练、评测、监督与测试。保留原拟分工记录，不假设另一方同步实现。V2/V3 旧任务行为保持不变。新增镜像统计通过 [aggregate_pairs](../../training/loco_rl/cts_metrics.py) 汇总分子分母，不依赖通用 symmetry 日志。原始跟踪奖励保留重力投影因子。[课程](../../training/as2w_tasks/mdp/gait_v2.py) 读取三项奖励的最小归一化回报，专项 std 收紧也会改变晋级，须分别观察上楼列等级与通过率。
5. **监督与恢复**。正式训练与短跑按运行目录隔离。仅消费原子发布的完整检查点。恢复时检查角色配置、镜像开关、渐入长度、签名和拓扑，禁止跨组误恢复。已达目标时在进入 learn 前退出，不新建虚假末轮检查点。快评复核只取严格早于当前轮的已存档，缺档不可当成第二次 severe。评测进程失败须显式报错。24 h 硬上限仅覆盖正式训练进程，软期限折合 5.70 s/轮，还须预留初始化和落盘时间。预算停止、回退停止、异常与正常跑满分开记录。
6. **双卡一致性和反例**。在 [分布式启动校验](../../training/loco_rl/distributed.py#L72) 中比对两卡镜像系数、蒸馏开关、渐入长度和目标轮数。统计量按固定顺序集体汇总，某卡零命中也参与。对调角速度项和专项项的执行顺序，确认相同动作轨迹下奖励、首碰计数和窗口 ticks 逐步一致。分别测试首碰后第 19/20、24/25 步，及退出后冻结计数。

## 六、启动记录

2026-12-26 已通过 [CPU、Isaac 及 50 轮双卡验证](../../experiments/cts-v3-1-gait/README.md)。正式运行目录为 [2026-12-26_17-46-31_full15k](../../logs/rsl_rl/cts-v3-1-gait/2026-12-26_17-46-31_full15k/)，tmux 会话为 `cts-v3-1`。首轮双卡均从 0.001 渐入，独立 CPU 监督器已启动。尚未完成正式训练或最终双基线验收。
