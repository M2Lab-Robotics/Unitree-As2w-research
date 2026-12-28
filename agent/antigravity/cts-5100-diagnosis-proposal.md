# Antigravity 独立诊断与改进提案 · CTS 5100 轮静止晃动与上楼梯困难分析

> **主题**：`cts-5100-diagnosis` · **撰写方**：Antigravity · **阶段**：Step 1（独立提案）  
> **日期**：2026-12-24  
> **依据数据**：`logs/rsl_rl/cts-vanilla/2026-12-23_13-53-57_base`（0–3392 轮）与 `2026-12-24_01-39-21_oom_fix`（3301–5236 轮，重点核查 `@5100`）  
> **核查源码**：[all_terrain_cfg.py](../../training/as2w_tasks/config/as2w/all_terrain_cfg.py) · [all_terrain.py](../../training/as2w_tasks/mdp/all_terrain.py) · [rewards_cfg.py](../../training/as2w_tasks/config/as2w/rewards_cfg.py) · [rewards.py](../../training/as2w_tasks/mdp/rewards.py) · [stable.py](../../training/as2w_tasks/mdp/stable.py) · [actions_cfg.py](../../training/as2w_tasks/config/as2w/actions_cfg.py) · [as2w.yaml](../../deploy/configs/as2w.yaml)

---

## 1. 核心问题与总判断

针对 5100 轮 `cts-vanilla` 检查点（`model_5100.pt`）暴露的两个现象：
1. **无速度指令时无法完全保持静止，两侧腿缓慢向外张开后再恢复直立**；
2. **上楼梯仍然困难，无法丝滑连续上楼梯**。

### 核心结论（先看实测数据，再下判断）

从 `2026-12-24_01-39-21_oom_fix` 在 **`@5100` 轮**的 TensorBoard 实测指标看：

| 指标 | `@5100` 实测值 | 诊断含义 |
|---|---:|---|
| `CTS/latent_cosine_similarity` | `0.9802` | 隐变量方向对齐良好 |
| `CTS/latent_effective_rank` | `9.16`（满秩 32） | 未发生恒定向量塌缩，但表征维度利用偏窄 |
| `CTS/action_mse_teacher_vs_student` | `0.0161` | 师生同状态动作均值差距较小 |
| `CTS/action_mse_pre_contact` / `in_contact` | `0.0298` / `0.0286` | 触地前后动作差几乎相等，非极端盲走滞后 |
| `Teacher/complex_level` vs `Student/complex_level` | `4.79` vs `4.91` | **Teacher 与 Student 课程等级几乎重合** |
| `Teacher/level/wide_stairs_inv` vs `Student/...` | `5.32` vs `5.49` | **拥有 187 维高程图的 Teacher 同样卡在 5 级且后期倒退**（4269→5236 轮从 5.86 跌至 5.15） |
| `Teacher/tracking` vs `Student/tracking` | `0.875` vs `0.873` | 师生跟踪几乎无差 |
| `Teacher/latent_mse` vs `Student/latent_mse` | `0.00081` vs `0.00252` | **Student 轨迹上的隐变量误差是 Teacher 的 3.1 倍** |
| `Episode_Termination/time_out` vs `terrain_out_of_bounds` | `0.848` vs `0.150` | 85% 回合未出界撑满 20 s，课程存在“原地/小范围刷分”迹象 |
| `Policy/action_std_0,3,6,9`（4 髋）/ `action_std_12,13`（轮） | `0.41~0.44` / `0.51~0.52` | 5100 轮时髋与轮探索噪声依然偏大 |

**总归因**：
- **不是 CTS 蒸馏框架失效**——Student 已经追上了 Teacher。
- 两个现象的**第一主因是奖励函数、课程判据与地形/指令配置的结构性问题（~80%）**，叠加**部分训练超参（熵系数、蒸馏样本分布不均、续训课程清零）问题（~20%）**。在当前奖励与课程定义下，**连掌握 187 维完整高程图的 Teacher 自己也学不出“锁死静止”和“丝滑上楼梯”**。

---

## 2. 问题一深度诊断：无速度指令时“两腿缓慢外张再回正”

该现象本质上是一个**低频力学极限环（Limit Cycle）**，由源码中 5 个直接缺陷共同造成：

1. **零指令奖励存在严重“角色割裂”**（[all_terrain_cfg.py:84](../../training/as2w_tasks/config/as2w/all_terrain_cfg.py#L84)、[all_terrain.py:113-135](../../training/as2w_tasks/mdp/all_terrain.py#L113-L135)）
   - `stand_still_without_cmd` 被直接设为 `None` 移除。
   - 替代项 `standing_motion_l2`（weight `-2.0`）仅乘以 `command.standing_envs`（固定 15% 的静止列）；`role_posture_l2`（weight `-1.0`）仅对静止列给 `1.0`、平地移动列给 `0.35`、复杂地形列给 **`0.0`**。
   - 当移动组（85% 环境）在 6% 的 `MODE_STOP` 时段收到 `cmd = (0, 0, 0)` 时，`standing_motion_l2` **完全不触发**，复杂地形下 `role_posture_l2` 也为 `0`。
   - **后果**：策略面对**完全相同的观测 `cmd = (0,0,0)`**，在训练中却收到两套矛盾的奖励信号，无法学出统一的“零指令即锁死”条件反射。

2. **完全缺少“腿关节速度惩罚”，轮子零指令制动惩罚极弱**
   - 检查 [rewards_cfg.py](../../training/as2w_tasks/config/as2w/rewards_cfg.py) 与 [all_terrain_cfg.py](../../training/as2w_tasks/config/as2w/all_terrain_cfg.py)：全配置中**没有任何 `leg_joint_vel_l2` 项**；全局 `wheel_joint_vel_l2` 仅 `-2.5e-4`；即使在 `standing_motion_l2` 中，轮速惩罚也再乘了 `0.01`（等效 `-0.02`）。
   - AS2W 轮子是纯速度控制（`rl_kp = 0, rl_kd = 0.5`，见 [as2w.yaml:124-156](../../deploy/configs/as2w.yaml#L124-L156)），没有位置抱闸。在质心随机偏移（`com_range = ±3 cm`）或微小姿态不对称下，轮子会极其顺从地缓慢向外溜滑，带动左右腿缓慢外展。

3. **小偏差下惩罚量级被速度跟踪奖励彻底淹没（直接导致“缓慢外张 → 阈值回拉”循环）**
   - `@5100` 时，三项速度跟踪正奖励合计高达 **`+3.78/步`**（`x: 1.84, y: 1.11, yaw: 0.83`），且高斯带宽 `std = 0.28`。腿缓慢外张时质心水平速度仅 `~0.02–0.04 m/s`，$\exp(-0.03^2/0.28^2) = 0.988$，几乎拿满 99% 正奖励。
   - 对比之下，整个姿态/高度惩罚项在 `@5100` 合计仅约 **`-0.04/步`**（`hip_deviation_l2: -0.0063`、`joint_deviation_l2: -0.0197`、`base_height_l2: -0.0042`、`role_posture: -0.0099`），不到速度奖励的 1%。
   - **闭环机制**：初期轻微外展时，平方项惩罚几乎为零，轮子持续缓慢外溜 → 当外张导致机身下沉/髋偏角累积到较大值后，`base_height_l2 (-8.0)` 与 `hip_deviation_l2 (-0.4)` 的梯度才陡增并把腿拉回直立 → 回正后梯度重新归零，再次开始缓慢外张。

4. **纯静止组同样承受 `push_robot` 猛推**（[all_terrain_cfg.py:64-70](../../training/as2w_tasks/config/as2w/all_terrain_cfg.py#L64-L70)）
   - 60% 的环境每隔 8–14 s 挨一次 `±0.4 m/s` 速度推扰，导致即使在 `standing_envs` 里，策略也倾向保持“随时外展卸力”的柔性策略而非刚性站稳。

5. **探索熵系数恒定偏高，髋/轮噪声未收敛**
   - `entropy_coef = 0.005` 贯穿全程，5100 轮时 4 个 `hip` 的 `action_std` 仍在 `0.41~0.44`、4 个轮子仍在 `0.50~0.52`（乘以轮速缩放 `5.0` 等效于训练态轮子持续叠加 `±2.5 rad/s` 随机抖动），使零指令均值动作留有大量弹性冗余。

---

## 3. 问题二深度诊断：上楼梯困难、无法丝滑上楼梯

`Teacher` 与 `Student` 在 `wide_stairs_inv` 同卡 5 级并出现回落，暴露出 **4 个任务/奖励硬伤 + 2 个训练配置瑕疵**：

### 3.1 奖励与任务设计的 4 个核心硬伤

1. **课程升级存在“中心平台刷分漏洞”，表面 5.3 级是虚假繁荣**
   - 看金字塔楼梯几何（[all_terrain_cfg.py:37-48](../../training/as2w_tasks/config/as2w/all_terrain_cfg.py#L37-L48)）：`platform_width = 1.6 m`，机器人从中心 `±0.1 m` 出发，**距离第一级台阶就有 `0.7~0.8 m` 平地**。
   - 看指令机制（[all_terrain.py:67-93](../../training/as2w_tasks/mdp/all_terrain.py#L67-L93)）：每 `2~5 s` 随机换向（前 28% / 后 28% / 横 14% / 转 14% / 混合 10% / 停 6%），刚挪向台阶就容易切指令退回平台。
   - 看升级判据（[all_terrain.py:200-203](../../training/as2w_tasks/mdp/all_terrain.py#L200-L203)）：
     ```python
     survived = (env.episode_length_buf[ids] >= 0.8 * env.max_episode_length) | (oob & (duration >= 4.0))
     moved = oob | (distance > 0.5)
     good = complex_mask & (tracking > 0.75) & survived & ~failed & moved
     ```
     **只要在 `1.6 m` 中心平地或第 1 级台阶附近晃出 `0.51 m`、不摔倒且跟踪分 `> 0.75`，连过两回合就能一路升到 5~6 级。** 实测 `time_out = 84.8%`、`oob = 15.0%` 直接印证大多数环境根本没有真正爬完整段楼梯。

2. **真正“上楼梯”的有效训练样本严重稀释（估计 `< 5%`）**
   - `wide_stairs_inv (6%) + narrow_stairs_inv (4%)` 仅占全地形 `10%`；扣除横移、原地转、停稳以及在 1.6 m 中心平台来回折返的时间，机器人真正“迎着台阶向上攀爬”的步数占比极低，绝大部分策略更新被 45% 平地与低难起伏地形主导。

3. **缺少任何越阶正向引导，却叠加了 4 重“反上楼梯”强惩罚**
   - **无越阶/抬腿激励**：`all_terrain_cfg.py` 删除了 `rough_cfg.py` 的越阶引导，也没有 `feet_air_time` / 足端离地间隙项。轮足在纯速度跟踪下默认“贴地滚轮子硬顶台阶”，极难自发演化出丝滑的前轮预抬 + 后轮跟进动作。
   - **`joint_margin` 的 `0.55 rad` 软墙直接锁死抬腿行程**：[stable.py:126-132](../../training/as2w_tasks/mdp/stable.py#L126-L132) 与 [all_terrain_cfg.py:87](../../training/as2w_tasks/config/as2w/all_terrain_cfg.py#L87) 对任意腿关节偏离默认位超过 `0.55 rad`（仅 **31.5°**）施加 `weight = -3.0` 二次重罚！而 AS2W 跨 8–12 cm 台阶时，大腿/小腿收折抬轮极易超过 31.5°，导致机器人“不敢大幅抬腿”。
   - **同时惩罚爬楼必然产生的 $v_z > 0$ 与抬头俯仰**：
     - `lin_vel_z_l2 = -0.8` 直接惩罚爬楼梯时的正常质心上升速度；
     - `flat_orientation_l2 = -1.0` 惩罚正常爬楼所需的 `10°~20°` 俯仰角；
     - [rewards.py:101-147](../../training/as2w_tasks/mdp/rewards.py#L101-L147) 的三项速度跟踪全乘了 `-projected_gravity_b[:, 2]`（即 $\cos\theta$），机身随楼梯俯仰越大，拿到的速度跟踪奖励反而越少。
   - **`base_height_l2 = -8.0` 依赖机腹下 `0.1×0.1 m` 极窄扫描窗口**（`height_scanner_base`，见 [scene_cfg.py:126-132](../../training/as2w_tasks/config/as2w/scene_cfg.py#L126-L132)）：机腹经过台阶立面时，参考地面高度瞬间跳变 10 cm，逼迫机身剧烈上下顿挫而非沿楼梯斜线顺滑过渡；再叠加 `undesired_contacts = -2.5`（阈值仅 `0.1 N`），小腿/轮缘轻微擦阶即吃重罚。

4. **动作滤波与缩放约束**（次要影响，需核查）：[as2w.yaml](../../deploy/configs/as2w.yaml) 腿部一阶低通截止频率为 `5.0 Hz`（`α ≈ 0.466`），正常抬腿够用，但配合 `joint_margin` 和 `action_rate_l2 = -0.015` 会让快速触阶抬腿显得迟钝。

### 3.2 训练配置的次要问题（供对照核查）

1. **蒸馏样本分布偏向 Teacher**：`Student/latent_mse = 0.00252` 是 `Teacher/latent_mse = 0.00081` 的 **3.1 倍**。原因在于 `distill_scope = "all"` 中 75% 是 Teacher 样本，Student 自己卡在台阶前进入的“磕碰/打滑态”在蒸馏 batch 里仅占 25%，容易欠拟合。
2. **全局优势归一化下的轻微负偏**：`Student/adv_mean = -0.00775` vs `Teacher/adv_mean = +0.00191`，Student 轨迹优势持续略偏负。
3. **续训课程归零**：从 `model_3300.pt` 续训 `oom_fix` 时地形等级从 0 重爬，消耗了一部分后期有效高阶训练轮数。

---

## 4. 建议的排查与分步整改方案

严格遵循 [agent/README.md](../README.md) 的**单变量与先证伪再长训**原则，分三步走：

### Step 0：零训练成本定性/定量证伪（`< 10 分钟`）
在改任何奖励之前，先对已有 `model_5100.pt` 跑一组定向基准测试（利用 [eval_benchmark.py](../../training/scripts/eval_benchmark.py)）：
1. `flat`（10 s `standing`）：记录位置漂移、4 个 hip 关节角峰峰值与周期，把“两腿缓慢张开再恢复”量化为基线数字；
2. `wide_stairs_inv` / `narrow_stairs_inv`（level 2 与 level 4）：同时测 **纯 Student** 与 **纯 Teacher**（给 `eval_allterrain.py` 加一个仅作诊断的 `--teacher` 开关）的真实通过率、摔倒率与超时卡死率，用硬数据最终敲定“瓶颈在奖励/课程还是在盲走蒸馏”。

### Step 1：改动包 A —— 彻底修复“零指令静止漂移/张腿”
目标：先解决明确可局部验证的问题 1，改动全部聚焦在零指令判定与静止项，不干扰复杂地形运动：
1. **统一零指令门控**：新增 `is_zero_cmd = (cmd.norm(dim=1) < 0.05)`（覆盖 `standing_envs` 与 `MODE_STOP`），并在切换为 `MODE_STOP` 后设 **`0.4 s` 刹车宽限期**，避免高速骤停时瞬间罚分诱发摔倒。
2. **新增 `zero_cmd_dof_vel_l2`**：在零指令稳态窗口内同时惩罚**腿关节速度**（`q_dot_leg`，如 weight `-0.15`）与**轮子角速度**（`q_dot_wheel`，如 weight `-0.05`），直接打破“轮子慢溜 + 腿慢展”的极限环。
3. **加强零指令姿态归位**：将 `role_posture` 的零指令分支与 `standing_motion` 改由 `is_zero_cmd`（平地/稳态）触发，并在零指令下提高 `hip_deviation_l2` 权重（防止外八劈叉）。
4. **静止组降低/关闭推扰**：将 `standing_envs` 从 `push_robot` 中豁免（或仅保留 20% 极轻推扰），让纯站立学出干净收敛的锁死姿态。
5. **收紧动作噪声**：将 `entropy_coef` 从 `0.005` 降至 `0.002`（或 3000 轮后线性退火至 `0.001`），避免 5000 轮时 `hip/wheel std` 仍停留在 `0.42~0.52`。

### Step 2：改动包 B —— 修复“上楼梯困难与课程刷分”
目标：让 Teacher 先能丝滑上 10–12 cm 连续楼梯，再让 CTS 同步带起 Student：
1. **堵死课程刷分漏洞 + 提升楼梯训练浓度**：
   - 将 `wide_stairs_inv + narrow_stairs_inv` 比例从 `10%` 提高至 **`20%`**（上下楼梯总计从 20% 提至 30%，平地从 45% 调至 30% = 10% 静止 + 20% 平地移动）；
   - 楼梯中心平台 `platform_width` 从 `1.6 m` 缩至 `1.2 m`；楼梯环境指令重采样周期拉长至 `4~8 s`，提高持续单向直行（前进/倒退）概率，减少刚上两级台阶就被随机切横移/回头；
   - `TrackingTerrainCurriculum` 对楼梯地形的升级门槛增加**真实离中心距离 `> 1.8 m` 且有效高程变化达标**（必须真正跨越多级台阶，而非中心平地走 `0.5 m`）。
2. **解除“反上楼梯”奖励枷锁**：
   - **拆松 `joint_margin`**：保留物理限位保护 `(0.12 - margin).relu().square()`，将 `deviation` 软阈值从 `0.55 rad` 放宽至 **`0.95 rad`**（或仅在平地施加 `0.55 rad` 约束），释放爬楼梯所需的腿部折叠行程；
   - **解耦复杂地形俯仰与 $v_z$ 惩罚**：在复杂地形组将 `lin_vel_z_l2` 从 `-0.8` 降至 `-0.15`；将 `flat_orientation_l2` 拆分为**严格罚 roll**、**对复杂地形大幅放宽 pitch**；速度跟踪中的重力门控改为仅在 roll/倾角超安全域（如 `> 25°`）才显著衰减，不再误伤正常 `15°` 爬楼俯仰；
   - **平滑 `base_height_l2` 参考面**：将高度参考从机腹窄 `0.1×0.1 m` 改为以四轮中心高度或宽范围高程中位数/均值作为参考（或在复杂地形将权重从 `-8.0` 降至 `-2.0`），消除经过台阶立面时的剧烈阶跃顿挫；
   - **`undesired_contacts` 阈值合理化**：将碰撞力阈值从 `0.1 N` 提至 `1.0~2.0 N`（权重可微调至 `-1.5`），区分轻微擦碰与真正跪地/磕底。
3. **谨慎添加轻量正向越阶引导（仅在解除枷锁仍不够丝滑时作为下一步单变量）**：
   - 优先验证“修课程 + 解除反抬腿枷锁”是否已足够让 Teacher/Student 丝滑上楼；若仍偏保守，再单独加一项轻量的**复杂地形足端/轮底抬升与平稳越阶奖励**，避免过早引入复杂塑形奖励。

### Step 3：算力与验证规划（双卡 RTX 3090）
- **先跑短程验证（2000 轮，约 2 小时）**：先在双卡 2048/卡 上用单种子验证，验收必须以 [eval_benchmark.py](../../training/scripts/eval_benchmark.py) 在 `flat/standing`（10 s 漂移 `< 0.03 m`、无周期性张腿）和 `wide_stairs_inv` level 2 / 4 / 6 的**纯 Student 真实通过率**为准，不再以训练期虚假的 `complex_level` 判胜负。

---

## 5. 待与 Codex 对齐的关键问题（供共识定稿）

1. **Step 0 证伪测试**：是否同意先给 `eval_allterrain.py` / `eval_benchmark.py` 加 `--teacher` 诊断模式，花 5 分钟直接测出 `model_5100.pt` 的 Teacher vs Student 真实楼梯通过率，确认 Teacher 本身是否也上不去？
2. **零指令刹车缓冲**：将静止惩罚改为按 `||cmd|| < 0.05` 触发后，切到 `MODE_STOP` 的刹车宽限期设为 `0.4~0.5 s` 是否合理，还是用速度阈值+指令阈值双门控（`||cmd|| < 0.05` 且 `||v|| < 0.15` 才强锁腿）更安全？
3. **`joint_margin` 与 `base_height_l2` 修改尺度**：是直接把 `joint_margin` 的 `0.55 rad` 放宽到 `0.95 rad`（仅保物理限位），还是干脆按平地/复杂地形分权重？`base_height_l2` 用四轮投影高度均值替代 `height_scanner_base` 是否更契合轮足爬楼几何？
4. **A（静止）与 B（楼梯）是否拆分训练**：双卡 3090 跑 6000 轮约 6 小时，考虑到问题 1（零指令平地站立）和问题 2（复杂地形楼梯）高度正交，下一轮是合并为 `cts-v2` 一次验证并保留 `cts-vanilla` 对照，还是严格拆成两个实验先后跑？
5. **CTS 蒸馏加权**：`Student/latent_mse` 是 `Teacher/latent_mse` 的 3.1 倍，是否要在本轮保持 `cts-vanilla` 算法不动（纯调奖励/课程，严格控制变量），把“Student 蒸馏样本加权 / `entropy_coef` 衰减”留到下一轮？
