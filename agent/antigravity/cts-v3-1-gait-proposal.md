# Antigravity 独立提案 · `cts-v3-1-gait`（左右对称防跑偏、稳态停车与 16 cm 全地形从头训练）

> **主题**：`cts-v3-1-gait` · **撰写方**：Antigravity · **阶段**：Step 1（独立提案，待 Codex 交叉评审）  
> **日期**：2026-12-26  
> **前置实证**：[cts-v3-gait-v1.md](../consensus/cts-v3-gait-v1.md) · [cts-v3-gait README](../../experiments/cts-v3-gait/README.md) · [V3 selection.json](../../logs/rsl_rl/cts-v3-gait/2026-12-25_17-02-17/selection.json)  
> **核查源码**：[as2w.xml](../../as2w_model/as2w.xml) · [gait_v2_cfg.py](../../training/as2w_tasks/config/as2w/gait_v2_cfg.py) · [gait_v3_cfg.py](../../training/as2w_tasks/config/as2w/gait_v3_cfg.py) · [observations_cfg.py](../../training/as2w_tasks/config/as2w/observations_cfg.py) · [scene_cfg.py](../../training/as2w_tasks/config/as2w/scene_cfg.py) · [gait_v3.py](../../training/as2w_tasks/mdp/gait_v3.py) · [gait_v3_rules.py](../../training/as2w_tasks/mdp/gait_v3_rules.py) · [rough.py](../../training/as2w_tasks/mdp/rough.py) · [cts_actor_critic.py](../../training/loco_rl/modules/cts_actor_critic.py) · [ppo.py](../../training/loco_rl/algorithms/ppo.py) · [eval_gait_v3.py](../../simulation/eval_gait_v3.py) · [gait_selection.py](../../simulation/gait_selection.py)

---

## 1. V3 实证复盘与 V3.1 要解决的 5 个具体缺陷

V3 微调（[2026-12-25_17-02-17](../../logs/rsl_rl/cts-v3-gait/2026-12-25_17-02-17)，`15000 → 18800`，新增 3,801 次更新，`wall_clock` 约 4h 57m）已验证综合改进方向成立。首选候选 `model_16000.pt` 在 165 条留出集（相对 V2 `14999`）上：
- `12+16 cm` 通过数 **`14/60 → 37/60`**（μ=0.6/1.0 跌倒数 `14 → 0`）；
- 未见过的 `20 cm` 压力测试 **`3/30 → 21/30`**（μ=0.6、μ=1.0 均 **`10/10`**）；
- 低摩擦停车漂移 **`0.1361 → 0.0166 m`**（−87.8%），推扰余漂 **`0.0433 → 0.0098 m`**（−77.5%），静置剪力比 P95 **`0.310 → 0.260`**（−16.4%）。

但 V3 留出集门控仍为 `eligible = false`，且 MuJoCo 实跑与 TensorBoard 共同暴露了 **5 个明确缺陷**：

| # | 缺陷 | 实测证据（来自 V3 评测与对称性诊断） | 根因判断 |
|---|---|---|---|
| 1 | **爬楼持续跑偏 + 后期左右对称性崩塌** | 对称前进输入 `cmd=(0.6,0,0)` 下：`14999` 髋 `FR+FL=-0.045`、轮速差 `R-L=+1.44 rad/s`；`16000` 髋 `FR+FL=+0.001`、轮速差 `-0.44 rad/s`，但 10 s 直梯仍系统偏航 `-3.7°~-9.2°`（快评 13 次侧出中 `12` 次偏 `-Y`）；`18800` 恶化为髋 `FR+FL=+0.417 rad`、前小腿差 `FR-FL=+0.763 rad`、后小腿差 `RR-RL=-0.728 rad`、轮速差 **`-9.24 rad/s`**，10 s 直梯偏航扩大到 **`-21.0°` / `+33.6°`**（快评通过数由 `21/36` 跌至 `15/36`） | ① CTS PPO 未启用左右镜像正则，单侧局部解在长训中被正反馈放大；② 盲走无全局航向，`track_ang_vel_z_exp` 的 `std=0.28 rad/s` 对 `0.05 rad/s` 慢偏航仅扣 ~3%；③ 专项窗 `|y|≤0.50 m` 内无连续居中/对正惩罚 |
| 2 | **`μ=0.4` 湿滑楼梯覆盖不足** | V3 留出集中仅有两个楼梯分组未达标：`12cm_mu0.4`（`3/10`，跌倒 `1→2`，侧出 `5→6`）与 `16cm_mu0.4`（`4/10`，跌倒 `0→1`，侧出 `2→3`）；`20cm_mu0.4` 仅 `1/10` | V3 仅将平地摩擦降到 `[0.20, 0.80]`，复杂地形仍维持 `[0.40, 1.20]`，`μ=0.4` 刚好卡在训练分布边界上 |
| 3 | **平地静置侧滑 `slip` 与前轮距微颤 `span0` 未改善** | `16000` 留出集低摩擦 `slip` 为 `0.00753 → 0.00783 m/s`（未降 ≥30%）；前轮距峰峰值 `span0` 为 `10.56 → 11.45 cm`（`span1` 为 `8.57 → 8.44 cm` 通过） | TensorBoard 中 `Episode_Reward/stop_slip` 均值仅 `-0.0031`、`stop_pose` 仅 `-0.00057`，相对总奖励 `~56` 量级过弱；缺乏针对静置期腿关节微颤的直接速度阻尼 |
| 4 | **`step_stall` / `step_spin` 近乎死项，首碰俯仰抬头升高** | 全程 3,800 轮：`Episode_Reward/step_stall` 均值 `-0.000000`（最值 `-0.000030`），`step_spin` 均值 `-0.000002`（最值 `-0.000041`）；共同通过样本首碰俯仰角速度峰值中位数由 `0.730` 升至 **`1.101 rad/s`** | `step_stall` 固定阈值 `0.15 m/s` 与低速指令不适配且仅靠正向 `step_pass` 驱动，策略学会了猛冲吃阶，缺乏温和的首碰俯仰角速度约束 |
| 5 | **从 `14999` 续训早峰震荡并继承历史偏置** | 快评 `12+16 cm` 通过数在 `16000`（+1k 轮）达到 `21/36` 后持续回落至 `17→14→15`；`complex_level` 全程在 `6.0–6.14` 横盘 | 旧权重已携带轻微不对称与静置微颤，短程微调无法彻底洗掉；应补齐缺陷后做干净的 `0 → 15,000` **从头训练** |

---

## 2. 技术方案（保持 342/255/16 部署契约零改动）

### 2.1 独立实验与契约锁定

- 新建独立实验 `experiments/cts-v3-1-gait/` 与任务 `AS2W-CTS-V3-1-Gait-v0` / `AS2W-CTS-V3-1-Gait-Play-v0`，**完全保留 V2/V3 源码、配置与检查点不受影响**。
- **部署契约不变**：50 Hz 控制、最新帧在前的 `6 × 57 = 342` 维 Student 输入、`255` 维 Critic 输入、`32` 维 `L2Norm` 隐变量、`16` 维动作、原 5 Hz/15 Hz 一阶低通滤波、限位与 PD 增益。

### 2.2 核心改动 1：CTS 左右镜像对称正则（Actor + Student Mirror Loss）

基于 [as2w.xml](../../as2w_model/as2w.xml)、[observations_cfg.py](../../training/as2w_tasks/config/as2w/observations_cfg.py)、[rough.py](../../training/as2w_tasks/mdp/rough.py#L6-L18) 及 [scene_cfg.py](../../training/as2w_tasks/config/as2w/scene_cfg.py#L106-L113) 核验后的精确对合变换（满足 $M^2 = I$）：

- **动作镜像 $M_{\text{act}}$（16 维）**：顺序为 `FR(0,1,2), FL(3,4,5), RR(6,7,8), RL(9,10,11), FR_foot(12), FL_foot(13), RR_foot(14), RL_foot(15)`。
  - 左右置换：`0↔3, 1↔4, 2↔5, 6↔9, 7↔10, 8↔11, 12↔13, 14↔15`。
  - 符号翻转：**仅髋关节**（`0, 3, 6, 9`，关节轴 `1 0 0`）取 **`-1`**；大腿、小腿、轮子（关节轴均为 `0 1 0`）保持 **`+1`**。
- **单帧观测镜像 $M_{57}$（57 维）**：
  - `ang_vel[0:3]`：`(-wx, +wy, -wz)`；
  - `gravity_vec[3:6]`：`(+gx, -gy, +gz)`；
  - `commands[6:9]`：`(+vx, -vy, -wz)`；
  - `dof_pos[9:25]`、`dof_vel[25:41]`、`actions[41:57]`：均按 $M_{\text{act}}$。
- **历史输入镜像 $M_{\text{hist}}$（342 维）**：按 `(B, 6, 57)` 对全部 6 帧施加 $M_{57}$ 后展平（保持最新帧在前）。
- **Critic 特权观测镜像 $M_{\text{critic}}$（255 维）**：
  - `[0:57]`：按 $M_{57}$；
  - `base_lin_vel[57:60]`：`(+vx, -vy, +vz)`；
  - `scan[60:247]`（187 维）：由 `GridPatternCfg(resolution=0.1, size=[1.6, 1.0], ordering="xy")` 生成，核验本机 `grid_pattern` 为 `torch.meshgrid(x, y, indexing="xy")`（即 `x` 沿列变化 `17` 点、`y` 沿行变化 `11` 点，shape `(11, 17)`），初始化时直接根据真实 `(ray_x, ray_y)` 坐标查找镜像索引翻转 Y 轴，并用断言验证 $M^2 = I$ 与坐标误差 `< 1e-6`；
  - `loaded[247:251]`、`clearance[251:255]`：轮序 `FR/FL/RR/RL` 置换 `0↔1, 2↔3`。

**接入 [ppo.py](../../training/loco_rl/algorithms/ppo.py)（不破坏 CTS 75:25 角色掩码与梯度隔离）**：
- 保持 `use_data_augmentation=False`（避免 2× 扩增打乱角色统计与 Teacher/Student 配比），允许 CTS 与 **`use_mirror_loss=True`** 共存：
  1. **PPO `update()` 双侧对称损失**（默认系数 `mirror_loss_coef = 0.5`）：
     $$\mathcal{L}_{\text{mirror}} = \text{MSE}\!\left(\mu(h, c, m),\; M_{\text{act}}\!\big(\mu(M_{\text{hist}}(h), M_{\text{critic}}(c), m)\big)\right)$$
     其中 Student 行仍严格保持 `student_encoder(...).detach()`，确保梯度隔离不被破坏。
  2. **`_fit_student()` 镜像蒸馏**：对每个 minibatch 同时蒸馏原始与镜像样本：
     $$\mathcal{L}_{\text{distill}} = \tfrac{1}{2}\text{MSE}\big(z_s(h),\, \text{sg}(z_t(c))\big) + \tfrac{1}{2}\text{MSE}\big(z_s(M_{\text{hist}}(h)),\, \text{sg}(z_t(M_{\text{critic}}(c)))\big)$$
     确保最终导出的纯 Student 编码器天然满足左右等变，**推理零额外开销**。

### 2.3 核心改动 2：上阶防跑偏 + 首碰俯仰抑制 + 死项修复

保留 V3 正交 6 s 上阶专项窗（上楼列 50% 概率、`0.35–0.75 m/s`、窗内无推扰、`+0.6 × 2` 过阶积分、已修复的 `wall0 | wall1` 立面检测、失败降级清 streak、以及仅在两阶通过且全回合无跌倒时才允许窗后 `oob` 计存活）。在其基础上做 4 项小而准的改动：

| 项 | 默认公式 / 参数（每秒率，由环境乘 `dt`） | 目的 |
|---|---|---|
| 新增 `step_align` | 仅 `window.active` 时生效，权重 **`-0.50`**：`min((yaw_err / 0.15)^2, 4) + min((lat_err / 0.20)^2, 4)`（相对于选定正交轴 `axis` 与走廊中线） | 给出 `±0.50 m` 硬出界之内的连续居中与对正梯度 |
| 收紧 `track_ang_vel_z_exp` | `std` 由 `0.28` 收紧至 **`0.20`**（备选：仅在 `\|wz_cmd\| < 1e-3` 时生效，交 Codex 复核） | 让 `0.05–0.10 rad/s` 慢偏航产生真实梯度，不压制大转向能力 |
| 修正 `step_stall` | 失速阈值由固定 `0.15 m/s` 改为相对指令 **`0.4 × cmd_vx`**，窗口维持首碰后 20 步（满幅积分上限仍 0.60） | 适配 `0.35–0.75 m/s` 指令范围，恢复对首碰卡顿的有效区分 |
| 新增 `step_pitch` | 仅首碰后 25 步（0.5 s）窗口内生效，权重 **`-0.30`**：`clip((\|wy\| - 0.6) / 0.8, 0, 1)^2` | 温和抑制首碰高抬头角速度冲击，不阻挡正常抬腿俯仰 |

`step_spin` 保留 V3 已修复的 `wall0 | wall1` 版本，权重维持 `-0.20` 作为兜底防空转保护。

### 2.4 核心改动 3：复杂地形轮地摩擦下探覆盖 `μ=0.4`

继续使用 V3 已验证的启动缓存 CPU 缓冲、总计 4,000 桶（平地 2,000 + 复杂 2,000）、按回合 `reset` 重采样且四轮同桶：
- **平地桶池**：维持静摩擦 **`[0.20, 0.80]`**、动摩擦 **`[0.18, 0.70]`**（`μ_d ≤ μ_s`）。
- **复杂地形桶池**：由 `[0.40, 1.20] / [0.35, 1.10]` 下探为静摩擦 **`[0.30, 1.20]`**、动摩擦 **`[0.26, 1.10]`**（`μ_d ≤ μ_s`，使 `μ ≤ 0.45` 占比达到约 `17%`），消除 `μ=0.4` 湿滑楼梯处在边界外的盲区。
- 轮轴关节摩擦维持 `(0.0, 0.01)`，腿关节摩擦维持 `(0.0, 0.08)`。

### 2.5 核心改动 4：静置微颤与侧滑强化

保留 V3 的 25% 运动转停车概率、稳定窗门控（`zero_ticks >= 20` 且 `since_push >= 100`）、`flat_stop_anchor (-4.0)`、`stop_target (-0.20)` 与 `stop_pose (-1.0 * 0.65)`：
- **`stop_slip` 权重翻倍**：由 `-0.40` 提至 **`-0.80`**（满幅 `1.60/s`，覆盖固定站立组与平地运动停车稳定期）。
- **新增 `stop_leg_vel`**：仅 `ready` 稳定期生效，权重 **`-0.15`**，计算 `sum(dq_leg^2)`（12 个腿关节角速度平方和），直接压制静置期前腿微颤与 `span0` 峰峰值。不额外增加制动期限制，以免拖慢抗推恢复。

### 2.6 从头训练课程与超参配置

- **从头训练**：`it = 0 → 15,000`，`max_init_terrain_level = 0`，不加载旧检查点，`ramp = 1.0`（从第 0 轮即全量生效）；解除 V3 的强制双卡恢复限制，同时支持 V3.1 自身签名 `gait_v3_1/version=1` 的完整断点续训。
- **PPO 超参**：沿用 `learning_rate = 5e-4`（`schedule="adaptive"`, `desired_kl=0.01`, `gamma=0.99`, `lam=0.95`, `clip_param=0.2`, `5 epochs`, `4 minibatches`）；`entropy_coef` 从头训练初值取 **`0.005`**（是否后期降至 `0.003` 留作 Codex 复核点）；`save_interval = 500`（可在 `it ≥ 10000` 加密到 `250`）。
- **初始回合长度**：`init_at_random_ep_len = True`，但对 `cmd.window.special` 行仍强制置 `episode_length_buf = 0`，保证首窗拥有完整 6 s。

---

## 3. 算力预算、监控节奏与评测指标扩展

- **算力与步数预算**：
  - 双卡 RTX 3090（各 24 GiB），每卡 `2,048` 环境（全局 `4,096`），`24` 步/轮（全局 `98,304` 转换/轮），`seed = 42`；
  - 总计 **`15,000` 轮** = **`1,474,560,000` 转换**（与 V2 `14999` 完全同预算可比）；
  - 参考 V3 实测吞吐 `4.3–4.7 s/iter`，计入双侧 Mirror Loss 额外一次前向后预计 **`4.7–5.0 s/iter`**，总训练墙钟约 **`19.5–21 h`**（建议软上限 `22 h` / 硬上限 `22.5 h`）。
- **分阶段门禁**：
  1. **CPU 单测**：校验 $M_{\text{act}}/M_{57}/M_{\text{hist}}/M_{\text{critic}}$ 满足 $M^2 = I$、与真实 `grid_pattern` 坐标一致、CTS Mirror 梯度隔离（`student_encoder` 在 PPO `update()` 无梯度）、`step_align` / `step_stall` / `step_pitch` / `stop_leg_vel` 正反例、新签名 `gait_v3_1` 保存与恢复。
  2. **50 轮双卡 Smoke Test**：核验显存峰值、吞吐 `s/iter`、NCCL 同步、`mirror_loss` 下降趋势与各项新奖励量级非零且不主导总回报。
  3. **全量 `0 → 15,000` 训练**：独立 CPU 监督进程在 `3000 / 6000 / 10000 / 12000 / 14000 / 14999` 跑快评，最后对首选候选与双基线（V2 `14999` 与 V3 `16000`）跑 165 条留出集。
- **评测指标扩展（保留 V3 全部 51/165 条网格不动，便于直接横向对比）**：
  - 新增 **`policy_lr_asym`**：在对称前进输入 `(0.6, 0, 0)` 下输出前/后髋不对称 `|FR+FL|/|RR+RL|`、小腿差 `|FR-FL|/|RR-RL|` 与轮速差 `|(FR+RR-FL-RL)/2|`；
  - 新增 **`stair_abs_yaw_deg` / `stair_abs_y_m`**：12/16/20 cm 直梯的最终/峰值绝对偏航角与绝对横偏中位数及 P95，显式验收防跑偏效果。

---

## 4. 风险、反例验证与文件影响范围

| 主要风险 | 缓解与开训前反例检查 |
|---|---|
| 镜像索引或 `scan` 排列方向写反，导致训练发散 | 初始化时由真实 `(ray_x, ray_y)` 生成映射表并断言 $M^2=I$；在 Isaac 小环境中将真实机器人状态左右翻转，核对观测向量与 $M_{\text{critic}}$/$M_{\text{hist}}$ 数值一致 |
| `mirror_loss_coef` 过大抑制侧推恢复或非对称越障 | 在 `50` 轮 Smoke Test 检查 `Loss/symmetry`、`Student/tracking` 与 `lateral/push` 跟踪误差；预留配置开关可调权重 |
| `stop_leg_vel` 过大导致平地受推后腿部反应迟缓 | 严格限定仅 `ready`（即 `zero_ticks≥20` 且 `since_push≥100`）生效；评测时保留 3 s 横推恢复时间与余漂门控 |
| 从头训练早期（0–3 级）`step_align` / `step_pitch` 过度约束探索 | 对误差设上限截断（`step_align` 单项封顶 4，`step_pitch` 封顶 1），并在 Smoke Test 核对与速度跟踪量级比 |

**拟新增/改动文件（全部 V3.1 逻辑隔离，不破坏 V2/V3）**：
- 新增：`training/as2w_tasks/mdp/symmetry.py`、`training/as2w_tasks/mdp/gait_v3_1.py`、`training/as2w_tasks/config/as2w/gait_v3_1_cfg.py`、`experiments/cts-v3-1-gait/config.yaml`、`experiments/cts-v3-1-gait/README.md`、`tests/test_gait_v3_1.py`。
- 最小修改：`training/loco_rl/algorithms/ppo.py`（放行 CTS + `use_mirror_loss=True`、补充 `_fit_student()` 镜像蒸馏）、`training/loco_rl/runners/on_policy_runner.py`（按配置挂载 V3.1 训练/日志，不影响旧任务）、`training/as2w_tasks/config/as2w/__init__.py`、`training/as2w_tasks/config/as2w/agents/rsl_rl_ppo_cfg.py`、`as2w.py`、`simulation/eval_gait_v3.py`（仅追加诊断字段，不改场景网格）。

---

## 5. 待 Codex 重点复核的 5 个问题

请 Codex 在 [评审目录](../codex/) 以 `cts-v3-1-gait-review-r1.md` 回复以下五点，并标明阻塞项与可后置项：

1. **CTS 与 Mirror Loss 耦合口径**：保持 `use_data_augmentation=False`、仅在 `update()` 加双侧 Mirror MSE（`coef=0.5`）并在 `_fit_student()` 做原/镜像等权蒸馏，是否优于开启 2× 数据扩增？是否需要额外给 `action_mean` 加对称权重（如区分腿与轮）？
2. **Critic 255 维镜像与 `grid_pattern` 顺序**：请独立核对 `rough.terrain_state` 与 `GridPatternCfg(ordering="xy")` 的展平布局，以及 `student_encoder` 在镜像前向时的 `.detach()` 梯度隔离是否严密。
3. **直行防跑偏设计**：`step_align`（`-0.50`）与 `track_ang_vel_z_exp` `std` 由 `0.28` 收紧到 `0.20`，是全局收紧更好，还是仅在 `|wz_cmd| < 1e-3`（直行/原地停车）时收紧以避免影响大角速度转向？
4. **新增惩罚权重与冷启动策略**：`stop_slip (-0.80)`、`stop_leg_vel (-0.15)`、`step_stall (0.4×cmd_vx)`、`step_pitch (-0.30, |wy|>0.6)` 在 `0 → 15,000` 从头训练下从第 0 轮全量开启是否合理，还是建议随课程等级或训练轮次渐入？
5. **预算、熵与双基线选模门槛**：`15,000` 轮（约 20 h）从头训练是否将 `entropy_coef` 固定为 `0.005` 还是后期退火至 `0.003`？留出集选模是否应同时对照 **V2 `14999` 与 V3 `16000`** 两个基线并新增 `policy_lr_asym`、`stair_abs_yaw_deg` 硬门控？
