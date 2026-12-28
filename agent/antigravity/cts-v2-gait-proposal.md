# Antigravity 独立提案 · `cts-v2-gait`（16 cm 真实楼梯主动抬腿步态与稳健静止重构）

> **主题**：`cts-v2-gait` · **撰写方**：Antigravity · **阶段**：Step 1（独立提案）  
> **日期**：2026-12-24  
> **前置实证**：[cts-5100-diagnosis-v1.md](../consensus/cts-5100-diagnosis-v1.md) · [2026-12-24-cts-5600.md](../../docs/experiments/2026-12-24-cts-5600.md) · [isaac-results.md](../../logs/cts5100/isaac-results.md)  
> **核查源码**：[as2w.xml](../../as2w_model/as2w.xml) · [as2w.yaml](../../deploy/configs/as2w.yaml) · [as2w.py](../../training/as2w_tasks/assets/as2w.py) · [all_terrain_cfg.py](../../training/as2w_tasks/config/as2w/all_terrain_cfg.py) · [all_terrain.py](../../training/as2w_tasks/mdp/all_terrain.py) · [stable.py](../../training/as2w_tasks/mdp/stable.py) · [rewards.py](../../training/as2w_tasks/mdp/rewards.py) · [terminations_cfg.py](../../training/as2w_tasks/config/as2w/terminations_cfg.py) · [on_policy_runner.py](../../training/loco_rl/runners/on_policy_runner.py#L446-L520)

---

## 1. 目标与技术路线定位

### 1.1 长期演进定位
先通过路线 A（纯本体盲走 + CTS）彻底打通 AS2W 轮足的**底层混合步态（平地丝滑滚轮 + 遇阶主动大幅抬腿 + 零指令稳站立）**与高水平特权 Teacher；后续接入 **Mid-360s 激光雷达（局部 2.5D 高程图）** 与 **深度相机** 时，奖励函数、动作契约、地形课程与 Teacher 网络 100% 复用，只需扩展 Student 编码器输入即可无缝过渡。

### 1.2 本阶段（v2）核心目标
- **楼梯目标**：瞄准真实建筑标准楼梯 **`16 cm` 高 × `28 cm / 42 cm` 深**（覆盖国内《民用建筑设计统一标准》GB 50352 公共/办公/教学建筑 `15–16 cm × 28–30 cm` 主流楼梯）。
- **核心要回答的问题**：在保持现有 `57 × 6` 本体契约、16 维动作与原版 CTS（75:25）算法框架不变的前提下，通过**重构任务地形、松绑抬腿惩罚、引入主动抬轮与防空转引导、重做静止锚点约束**，能否先让 **Teacher 在 16 cm 楼梯达到高通过率与主动抬腿步态**，并带动 **纯 Student** 显著突破旧版 `8.6 cm` 轮半径硬滚上限与原地漂移瓶颈？

---

## 2. 第一性原理诊断：AS2W 为什么旧配方不肯抬腿、爱斜切、站不稳？

基于仓库实测与运动学核算：

1. **硬件抬得起 16 cm，但奖励把抬腿设成了“重罚区”**：
   - [as2w.xml](../../as2w_model/as2w.xml) 与 [as2w.yaml](../../deploy/configs/as2w.yaml)：大腿 `0.212 m`、小腿 `0.212 m`、轮半径 `0.086 m`，默认站姿 `thigh = 0.70 rad, calf = -1.40 rad`（站高 `~0.410 m`）。
   - 将轮底垂直抬起 **`16 cm`** 需收折至 `thigh ≈ 1.17 rad (Δ=+0.47)`、**`calf ≈ -2.34 rad (Δ=-0.94)`**。`calf` 物理限位为 `[-2.7677, -0.8133]`，动作限幅 `±4.0 × 0.25 = ±1.0 rad`，**硬件与动作幅值均满足 16 cm 抬腿需求**。
   - 但旧配置中：[stable.py:131](../../training/as2w_tasks/mdp/stable.py#L131) 的 `joint_margin` 在 `|Δq| > 0.55 rad`（31.5°）即施加 `-3.0` 二次重罚；[stable.py:137](../../training/as2w_tasks/mdp/stable.py#L137) 的 `excess_action` 在 `|a| > 3.0`（即 `Δq > 0.75 rad`）继续叠加二次惩罚；同时 `base_height_l2 (-8.0)` 依赖机腹窄 `0.1×0.1 m` 扫描、`lin_vel_z_l2 (-0.8)` 罚质心上升、`flat_orientation_l2 (-1.0)` 及速度跟踪的 $\cos\theta$ 门控惩罚抬头爬楼、`undesired_contacts (-2.5, 0.1 N)` 重罚轻擦。而**轮子转动免于所有腿姿/限位惩罚**，导致策略只学“≤ 8.6 cm 硬滚”，超过轮半径便卡死。
2. **Teacher 学会了“斜切台阶蹭缓坡”作弊**：
   - `5100` 轮 3 种子评测中，宽上楼（8.875 cm）Teacher 出现 `70/150` 次侧向越界（通过率仅 `53.3%`，反低于 Student 的 `71.3%`），且 0 跌倒。原因在于 `10×10 m` 金字塔楼梯斜走等效坡度更缓，且 `track_ang_vel_z_exp`（`std = 0.28`）对慢偏航几乎不罚。
3. **纯 L2 速度惩罚对慢漂移失明**：
   - `5100` 在 Isaac 平地静止 10 s 漂移 `5.46 cm`（均速 `~0.005 m/s`），$v^2 = 2.5 \times 10^{-5}$ 在梯度中几乎为零；`cts-stop` 仅扩大该 L2 惩罚门控已实证无法压低漂移。
4. **续训课程清零导致高阶能力遗忘**：
   - 5100 续训 500 轮时地形课程从 Level 0 重爬（需 ~500 轮才回到 Level 5），导致连无改动的 `control5100` 在 12 cm 推进（`3.10 → 2.50 m`）和 20 cm 翻倒（`1/5 → 4/5`）均出现退化。

---

## 3. `cts-v2-gait` 五项结构性重构方案

新建独立任务 `AS2W-AllTerrainV2-CTS-v0` / `Play-v0` 与实验 `experiments/cts-v2-gait/`，**完全保留旧 `cts-vanilla` 源码与基线不受影响**。

### 3.1 地形分布、16 cm 阶高与真实越阶课程

1. **10 级难度覆盖 `2–16 cm`**：
   - 地形块保持 `10×10 m`，难度行 `num_rows = 10`（每级阶高递增 `~1.4 cm`，跨过 `8.6 cm` 轮半径后留足 5 个高阶档位训练抬腿），`num_cols = 100`。
   - 中心平台由 `1.6 m` 缩至 **`1.2 m`**（距首阶 `0.6 m`），减少中心平地折返。
   - 子地形精确分配（总和严格 100%，双卡 4096 环境重新按列分层 75:25）：

| 子地形 | 占比 | 关键参数 | 说明 |
|---|---:|---|---|
| `flat` | 30% | `10%` 固定静止 + `20%` 平地全向移动 | 保持平地站稳与全向能力 |
| `rough` | 10% | 高度噪声 `±0.03 m` | 随机起伏 |
| `slope` / `slope_inv` | 10% | 各 5%，坡度 `0.02–0.25` | 正/反斜坡 |
| `blocks` | 10% | 障碍高度 `0.02–0.14 m` | 离散越障（高于轮半径） |
| `wide_stairs_inv`（宽上楼） | 12% | 踏面 `0.42 m`，阶高 **`0.02–0.16 m`** | 核心上楼 |
| `wide_stairs`（宽下楼） | 8% | 踏面 `0.42 m`，阶高 `0.02–0.16 m` | 下楼稳定 |
| `narrow_stairs_inv`（窄上楼） | 12% | 踏面 `0.28 m`，阶高 **`0.02–0.16 m`** | 真实建筑窄梯上楼 |
| `narrow_stairs`（窄下楼） | 8% | 踏面 `0.28 m`，阶高 `0.02–0.16 m` | 真实建筑窄梯下楼 |

2. **楼梯指令与防侧偏**：
   - 在 `wide_stairs_inv` / `narrow_stairs_inv`（及下楼）环境，指令重采样周期延长至 `5–9 s`，80% 概率采样持续单向直行（前进/倒退，横移与偏航指令为 0），20% 保留转向/混合；
   - 收紧偏航角速度跟踪：`track_ang_vel_z_exp` 的 `std` 从 `0.28` 收紧至 **`0.16`**，在楼梯直行指令下抑制缓慢偏航与斜切作弊。
3. **真实越阶课程判据与持久化**：
   - `TrackingTerrainCurriculum` 对四类楼梯升级新增几何硬条件：相对起点径向位移 `> 2.2 m` 且绝对高程变化 `|Δz| ≥ 3 × step_height(level)`（必须实打实跨过至少 3 级台阶，堵死中心平台刷分）；
   - 在 [on_policy_runner.py](../../training/loco_rl/runners/on_policy_runner.py#L446-L520) 的 `save()`/`load()` 中保存并恢复课程难度分布（如按地形列平均等级或 `terrain_levels` 快照，同时支持 `--reset-curriculum` 显式归零），彻底消除续训洗退化问题。

### 3.2 奖励函数大刀阔斧重构（松绑抬腿 + 混合步态引导 + 稳静止）

#### A. 松绑“反抬腿 / 反爬楼”惩罚
| 奖励项 | 旧 `all_terrain_cfg.py` | 新 `cts-v2-gait` | 修改目的 |
|---|---|---|---|
| `joint_margin` | `-3.0`，含 `0.55 rad` 偏离软墙 | 改为 `joint_pos_limits_margin`（仅罚 `margin < 0.12 rad`，`-3.0`）；平地姿态归位交由 `role_posture` | 解除 `31.5°` 锁腿枷锁，释放 `Δcalf = -0.94 rad` 行程 |
| `excess_action` | `-0.2`，阈值 `3.0` | `-0.2`，阈值放宽至 **`3.8`**（贴近硬限幅 `4.0`） | 抬腿 `16 cm` 需 `|a| ≈ 3.76`，不再误罚 |
| `flat_orientation_l2` | 全局 `-1.0`（roll+pitch） | 拆为 `roll_orientation_l2`（全局 `-2.0`）+ `pitch_orientation_l2`（平地 `-2.0` / 复杂 **`-0.15`**） | 严防侧翻，允许爬 16 cm 楼梯自然抬头 `15°–25°` |
| `lin_vel_z_l2` | 全局 `-0.8` | 平地 `-0.8` / 复杂 **`-0.10`** | 不惩罚爬楼梯的正常质心上升速度 |
| 速度跟踪重力门控 | 乘 `-projected_gravity_b[:, 2]`（$\cos\theta$） | 改为倾角 `≤ 25°` 不衰减（`clamp((-g_z - 0.5) / 0.4, 0, 1)` 或按 roll 门控） | 消除正常爬楼俯仰导致的速度奖打折 |
| `base_height_l2` | `-8.0`，窄 `0.1×0.1 m` 扫描 | 平地 `-6.0` / 复杂 **`-2.0`**；参考地面改用 `height_scanner` 机身下方多点均值（覆盖 `0.6×0.4 m`） | 平滑台阶立面 `16 cm` 跳变，减少上下顿挫 |
| `undesired_contacts` | `-2.5`，阈值 `0.1 N` | `-1.5`，阈值提至 **`2.0 N`**（`base`/`hip` 碰撞仍保留硬终止） | 区分轻微擦阶与真正磕碰跪地 |

#### B. 新增两项“轮足混合步态”核心引导
1. **`complex_wheel_clearance`（复杂地形遇阶抬轮引导，平地严格为 0）**：
   - 仅在 `~flat_envs & (cmd_speed > 0.1)` 激活。
   - 利用已有 `height_scanner` 计算每个轮子沿期望运动方向前方 `0.05–0.25 m` 的局部最大地形抬升 $\Delta h_{\text{front}, i} = \max(z_{\text{ahead}} - z_{\text{under\_wheel}}, 0)$。
   - 当 $\Delta h_{\text{front}, i} > 0.03\text{ m}$（确有台阶/障碍在前）且该轮低载荷抬起（`F_z < 2 N`）时，奖励受控离地高度：
     $$r_{\text{clear}} = \sum_{i=1}^{4} \mathbb{I}(\Delta h_{\text{front}, i} > 0.03) \cdot \mathbb{I}(F_{z,i} < 2) \cdot \min\!\big(\text{clearance}_i,\; \text{clip}(\Delta h_{\text{front},i} + 0.03,\, 0.05,\, 0.18)\big)$$
   - 初始建议权重：`+1.5`（经 `dt=0.02` 缩放后温和引导，不盖过速度跟踪，且仅在前方真有台阶时触发，**平地与下坡/平缓面零触发，不会练出平地瞎踏步**）。
2. **`wheel_slip_stall_penalty`（触地切向滑移与顶阶空转惩罚）**：
   - 复用 [cts-v1.md](../consensus/cts-v1.md) 第 6 节对齐的轮地接触点世界系切向滑移速度定义：对有效触地轮（`F_z > 2 N`），计算切向滑移速度 $\|v_{\text{slip}, i}\|$，给予轻量惩罚（如权重 `-0.15`），专门打击“轮子顶在 16 cm 立面上高速干转不抬腿”的偷懒局部最优。

#### C. 重做零指令稳态静止约束
- 统一零指令判定 `is_zero_cmd = (cmd.norm(dim=1) < 1e-3)`；进入零指令后的前 `0.4 s`（20 步）及 `push_robot` 推扰后的 `2.0 s` 设为过渡缓冲期，其余为稳态零指令窗口 `steady_zero`。
- 在平地 `steady_zero` 窗口内施加三项约束（解决 L2 速度惩罚对 `0.005 m/s` 慢漂移失明问题）：
  1. **`zero_cmd_anchor_drift`（锚点平面位移惩罚，权重 `-2.0`）**：记录进入 `steady_zero` 时刻的机身平面位置 `anchor_xy`（在重置、切指令、推扰结束后重新刷新），施加 Smooth-L1 / L1 惩罚 `||p_xy - anchor_xy||`；
  2. **`zero_cmd_leg_vel_l2`（零指令腿关节速度惩罚，权重 `-0.15`）**：直接抑制零指令下髋/腿缓慢外展；
  3. **`zero_cmd_wheel_vel_l1`（零指令轮速 L1 惩罚，权重 `-0.25`）**：用 `|dq_wheel|.sum()` 替代平方项，对极低速轮滑溜保持恒定纠偏梯度。

### 3.3 算法与训练验证节奏（双卡 RTX 3090，算力可控）

- **保持 CTS 算法本体不变**：继续使用已验证稳定的 `CTSActorCritic`（双卡 2048 envs/GPU，总 4096 环境，75:25 分层，`6 × 57` 历史，198 维纯特权，同时刻 L2 蒸馏，`lr = 5e-4`, `estimator_lr = 1e-3`, `entropy_coef = 0.005`），确保所有变化严格归因于 `cts-v2-gait` 任务/奖励重构。
- **阶段门禁与预算（从零训练，不从退化的旧 5100 续训）**：
  1. **CPU 单测 + 30 轮双卡冒烟（2,949,120 步）**：核查新奖励有限性、平地零触发 `complex_wheel_clearance`、锚点在重置/切指令/推扰后正确刷新、课程升级反例（中心平台晃动不升级）、课程持久化读写及双卡参数同步。
  2. **Milestone 1（2000 轮门禁，196,608,000 步，双卡 3090 约 2.2 小时）**：
     - 立刻运行 `eval_benchmark.py`（分别评 `--teacher` 与纯 Student，3 种子 × 50 环境）和 MuJoCo 8/10/12/14/16 cm + flat 评测。
     - **硬门禁**：Teacher 在 **12 cm** 宽/窄上楼通过率需 `≥ 85%`、侧出率 `< 10%`，且在回放中肉眼可见明显的主动折腿抬轮步态；若 2000 轮 Teacher 仍不会抬腿或侧偏严重，**立即止损调配方，不白烧后 4000 轮**。
  3. **Milestone 2（6000 轮完整基线，589,824,000 步，约 6.5 小时）**：
     - 过门禁后训满 6000 轮，以 `12 / 14 / 16 cm` 上楼真实通过率、平地 10 s 静止漂移（目标 `< 3 cm`）与平地全向跟踪作为新 `cts-v2` 基线。
  4. **后续无缝衔接**：`cts-v2` 站稳后，若 Teacher 远强于盲走 Student（信息鸿沟显现），再按单变量进入：(a) 盲走 `12→20` 帧历史与滑移/接触估计头；(b) 接入 **Mid-360s 带噪局部高程图 + 深度相机** 的感知 Student。

---

## 4. 待与 Codex 对齐的 5 个关键问题（供共识定稿）

1. **是否拆出一个“纯松绑对照”再加正向抬轮引导？**  
   `cts-v2-gait` 是直接作为一套全新从零基线（包含“松绑抬腿 + 16 cm 课程 + 遇阶抬轮/防滑移 + 静止锚点”），在 2000 轮用 Teacher 门禁快速验证；还是先单独验证“仅松绑抬腿 + 16 cm 课程”（不加 `complex_wheel_clearance`），确认纯松绑是否就能自发演化出抬腿步态？
2. **遇阶抬轮奖励 `complex_wheel_clearance` 的触发安全性**：  
   按轮前 `height_scanner` 高差 $\Delta h_{\text{front}} > 0.03\text{ m}$ 触发是否足够干净？有无可能在“原地贴着台阶立面反复抬放轮子刷分”的 reward hacking 风险（是否应乘以正向推进门控或限制每步/每阶次数）？
3. **楼梯防侧偏力度**：  
   仅将 `track_ang_vel_z_exp` 的 `std` 收紧至 `0.16` + 80% 持续直行指令是否足以压住 Teacher 的 `70/150` 侧出，还是需要在上楼梯环境显式增加偏航/侧向位移约束？
4. **零指令锚点惩罚的触发边界**：  
   `zero_cmd_anchor_drift` 与 `zero_cmd_wheel_vel_l1` 是否仅对平地（`flat_envs`）启用，复杂地形停车仅保留原有速度跟踪与轮速约束，避免在斜坡/楼梯上强行锁锚点导致侧翻？
5. **课程状态持久化口径**：  
   双卡训练时 `terrain_levels` 在两张卡上各自独立演化，检查点是分别保存各 rank 的 `terrain_levels`（同卡数同环境数恢复），还是保存每类地形的平均等级标量并在加载时按分布初始化？
