# CTS V4 感知型运动控制（v2 · 路线 I：标准 Asymmetric PPO → Miki 2022）

> **主题**：cts-v4-perceptive · **版本**：v2（路线 I：标准 Asymmetric PPO 基线 → Miki 2022 GRU + Gate + Belief Decoder） · **状态**：Under Review（用户选定路线 I，Antigravity 起草 v2，待用户拍板 / Codex 复核后进入编码）
> **日期**：2026-12-28
> **来源**：[文献与开源调研](../antigravity/cts-v4-perceptive-literature-survey.md) · [v1 归档](cts-v4-perceptive-v1.md) · [Codex R1 评审](../codex/cts-v4-perceptive-review-r1.md) · [Antigravity R1 评审](../antigravity/cts-v4-perceptive-review-r1.md)
> **直接对标文献 / 开源**：[`fan-ziqi/robot_lab`](https://github.com/fan-ziqi/robot_lab) & Isaac Lab 标准 Asymmetric PPO · Lee et al. (*Science Robotics* 2024, ANYmal-on-Wheels) · Miki et al. (*Science Robotics* 2022, Belief Encoder/Decoder + Attention Gate) · [`leggedrobotics/elevation_mapping_cupy`](https://github.com/leggedrobotics/elevation_mapping_cupy) · [`hku-mars/FAST_LIO`](https://github.com/hku-mars/FAST_LIO)
> **签字记录**：Antigravity（2026-12-28 起草 v2，已逐项核对源码与顶刊公式） · Codex（待复核）

---

## 一、升级背景与四阶段全景架构

相比历史归档 [v1](cts-v4-perceptive-v1.md)，**v2 移除“64 维无解码器前馈门控 CTS”这一自拼变体**，改为严格遵循顶刊验证的两阶段范式，同时 **100% 保留 v1 与 R1 查出的全部工程修复**：

- **阶段 1（V4.0a / V4.0b）**：**标准前馈 Asymmetric PPO + 2D CNN 高程图编码器**（对标 `robot_lab` 标准基线与 Lee et al. *Science Robotics* 2024 轮足高程图编码），零魔改兼容现有双卡分布式前馈 PPO（[ppo.py](../../training/loco_rl/algorithms/ppo.py#L61-L64)）；
- **阶段 2（V4.1）**：冻结 V4.0b Teacher，**严格按 Miki et al. *Science Robotics* 2022 公式做在线 DAgger + 截断 BPTT 监督蒸馏**，训练 **GRU Belief Encoder + Attention Gate ($\alpha_t$) + Belief Decoder ($\mathcal{L}_{\text{recon}}$)** Student。

> **关键工程红利**：Miki 2022 阶段 2 是**监督蒸馏而非 Recurrent PPO**，既完全忠实原论文实现长时盲走退化记忆，又**无需改动 [ppo.py](../../training/loco_rl/algorithms/ppo.py#L61-L64) 的分布式前馈 PPO 约束**，且蒸馏阶段通常 `2–4 h` 即可收敛。

| 阶段 | 核心方案与对标 | 目标与产出 |
|---|---|---|
| **V4.0a**（当前首期） | 标准前馈 `PerceptiveActorCritic`（CNN 高程图），V3.1 原阶高 `0.02–0.16 m`、原奖励、修齐双向专项窗（正倒 `70:30`）；同随机初始化 **A（全盲）vs B（理想图）** 因果对照 | 干净回答“纯高程图是否带来可重复的因果越障增益”，零师生/蒸馏耦合 |
| **V4.0b**（能力扩张） | 宽梯（`0.42 m`）`0.03–0.24 m`、窄梯（`0.28 m`）`0.03–0.20 m`、离散障碍 `0.20 m`、下楼梯专项窗、`step_retreat`；可选 `actor_privileged: True` | 产出覆盖 24 cm 高阶、双向、下楼的冻结 Teacher 策略 |
| **V4.1**（鲁棒盲退） | 严格复现 **Miki et al. 2022**：在线 DAgger + 截断 BPTT 训练 `GRU + Attention Gate + Belief Decoder (L_recon)` Student，注入对齐 `MID-360S` / `D435i` 的退化与整回合失明 | 通过全盲与长时丢帧（`0.2–1.0 s`）硬门槛，产出可部署鲁棒 Student |
| **V4.2**（真机感知） | 待 V4.1 仿真达标后，接入 `Livox-SDK2 + FAST-LIO + elevation_mapping_cupy`（或 `smoggy-P/elevation_mapping_humanoid`） | 本阶段**不接物理传感器、不接管实机** |
| **并行线（V3.1 Sim2Real）** | 完全独立于 V4，冻结 `9000` / `14999` 342 维包 | 按 [docs/sim2real.md](../../docs/sim2real.md) 推进仿真故障注入与实机五阶段验收 |

---

## 二、V4.0a 详细规格 — 标准 Asymmetric PPO + 2D CNN 高程图

### 2.1 观测契约与空间布局（沿用 R1 核验后的 `as2w-perceptive-716-v1`）

- **Actor 单输入扁平张量 `observation: float32[1, 716]`**（`as2w-perceptive-716-v1`，异步缓存与拼接在模型外完成）：
  - `[0:342]`：最新帧在前 `6 × 57` 本体观测历史（首尾相隔 `100 ms`，[as2w.yaml](../../deploy/configs/as2w.yaml) 零改动）；
  - `[342:529]`：`height`（`11 × 17 = 187`），显式为 [scene_cfg.py](../../training/as2w_tasks/config/as2w/scene_cfg.py#L119) `height_scanner` 锁定 `ordering="xy"`，索引 `k = 17 * iy + ix`（`x ∈ [-0.8, +0.8] m` 共 17 列、`y ∈ [-0.5, +0.5] m` 共 11 行、左下 `(-0.8, -0.5)`、中心 `k = 93`）；裁剪前先判命中与有限性，有效格为 `clip(base_z - hit_z - 0.4, -1.0, 1.0)`，无效格填 `0.0`（修复 [rough.py](../../training/as2w_tasks/mdp/rough.py#L17) `nan_to_num` 混淆）；
  - `[529:716]`：`valid`（`11 × 17 = 187`），有效格 `1.0`，漏射/非有限/遮挡格 `0.0`。
- **Critic 观测**：维持 `255` 维无噪特权真值（`obs_0 57 + base_lin_vel 3 + clean_scan 187 + loaded 4 + clearance 4`；V4.0b 可选追加 `mu 1` 至 `256` 维）。
- **封装与快照**：[vec_env.py](../../training/as2w_tasks/vec_env.py#L6) 的 `reset / get_observations / step` 统一返回 `[N, 716]`（仅本体翻转 6 帧）；[rollout_storage.py](../../training/loco_rl/storage/rollout_storage.py#L88) 同步存动作 `t`、地图 `t`（每卡新增 FP32 快照约 `70.1 MiB`）与特权观测 `t`，确保 `step` 后原地更新不污染历史快照，局部 `reset` 仅清对应环境缓存。
- **自动拒收保护**：旧 [runtime.py](../../deploy/common/runtime.py#L63) 与 [policy.cpp](../../deploy/cpp/policy.cpp#L88) 硬检单输入且 `inputs == 342`，故零改动即可自动拒收 V4 包。

### 2.2 网络结构：`PerceptiveActorCritic`（对标 `robot_lab` + Lee 2024 CNN）

继承 [ActorCritic](../../training/loco_rl/modules/actor_critic.py#L18)（`is_recurrent = False`，零改动兼容现有双卡分布式 PPO）：

```text
obs[..., :342] ──► proprio_encoder: MLP(256, 128) → 64 (ELU) ──────────────────► e_prop (64)
obs[..., 342:716] reshape (B, 2, 11, 17)
   ──► scan_encoder (默认 3 层 CNN，保留 MLP(374→128→64) 消融开关):
         Conv2d(2, 16, k=3, s=1, p=1) + ELU   → (16, 11, 17)
         Conv2d(16, 32, k=3, s=2, p=1) + ELU  → (32, 6, 9)
         Conv2d(32, 32, k=3, s=2, p=1) + ELU  → (32, 3, 5) = 480
         Linear(480, 64) + ELU                → (64)    [总参数 ≈ 44,976]
   ──► 显式全盲屏蔽: e_scan = has_valid * e_scan,  has_valid = (valid.sum(-1, keepdim=True) > 0).float()

Actor:  cat(obs[..., :57], e_prop (64), e_scan (64)) = 185 ──► MLP(512, 256, 128) ──► 16 维动作
Critic: critic (255)                                       ──► MLP(512, 256, 128) ──► 1
```

- **设计依据**：`CNN` 对 `0.28 m` 窄踏面沿前后方向的相位平移具更强空间归纳偏置（对标 Lee 2024），CPU 单次 ONNX 推理 `< 0.2 ms`；`has_valid` 确保全失效（`valid=0`）时无 CNN/Linear 偏置残留，同时保留“平地合法全零（`valid=1`）”与“失明全零（`valid=0`）”的语义区分。
- **左右镜像正则通用化**：核验 [ppo.py](../../training/loco_rl/algorithms/ppo.py#L111-L118) 当前把 `cts_mirror_coef` 绑死在 `self.cts` 上；V4.0a 新增通用 `mirror_coef: float = 0.5`（不破坏旧 CTS 分支）：
  $$\mathcal{L}_{\text{mirror}} = \operatorname{MSE}\!\left(\mu_{\text{actor}}\!\big(M_{716}(o_t)\big),\; M_{\text{act}}\!\big(\mu_{\text{actor}}(o_t)\big)\right)$$
  其中 $M_{716}$ 对本体用 `M_hist`、对 `(height, valid)` 均用真实射线坐标校验的 `k' = 17 * (10 - iy) + ix`（对应 `(B, 2, 11, 17)` 沿 `y` 轴翻转），沿用 V3.1 验证有效的防跑偏对称性。

### 2.3 双向专项窗与 5 处源码修复（全量继承 R1 核验成果）

V4.0a 保持 V3.1 阶高 `(0.02, 0.16)` 与原奖励权重不变（首轮不加 `step_retreat`），但**强制修齐 5 处正向硬编码并预埋下楼公式**（统一三元组：`axis` 为世界行进单位向量、`s ∈ {+1, -1}` 为正倒符号、`u > 0` 为正速幅值）：

1. **命令锁定与分类**（修复 [gait_v3.py](../../training/as2w_tasks/mdp/gait_v3.py#L42-L44)）：`vel_command_b[locked, 0] = s * u`，`command_mode = MODE_FORWARD if s > 0 else MODE_REVERSE`（倒向机身转 `π ± 5°`）；
2. **对齐与失速阈值**（修复 [gait_v3_1_rules.py](../../training/as2w_tasks/mdp/gait_v3_1_rules.py#L8)）：对齐用 `travel_heading = s * forward`，进度与回退沿 `axis` 投影，失速阈值固定用 **`0.4 * u`**；
3. **前导轮组动态切换**（修复 [gait_v3_rules.py](../../training/as2w_tasks/mdp/gait_v3_rules.py#L75) 与 [eval_gait_v3.py](../../simulation/eval_gait_v3.py#L90)）：正向取 `FR/FL (0, 1)`，倒向取 `RR/RL (2, 3)`，同步修正碰撞力、轮底高度、轮速与历史索引；
4. **采样配比**：V4.0a 上楼专项正倒 **`70:30`**（记录各方向有效窗口数）；非专项普通上楼采样对称化为 `0.40 正向 / 0.40 倒向 / 0.20 全向`（修复 [gait_v2.py](../../training/as2w_tasks/mdp/gait_v2.py#L35-L50) 的 `0.80` 偏置）；
5. **下楼正阶高与四向课程（预埋供 V4.0b 启用）**：将 [gait_v3_rules.py](../../training/as2w_tasks/mdp/gait_v3_rules.py#L39) 的 `-origin_z / N` 改为正阶高 **`h = abs(origin_z) / N`**，另用升降符号算目标踏面高度；核验宽窄首缘 `0.40 / 0.68 m`；下楼禁用上楼立面卡轮逻辑并单列落地冲击；课程计数拆为 `up_fwd / up_rev / down_fwd / down_rev` 四组。

### 2.4 V4.0a 配对 A/B 对照与算力预算

- **实验设置**：同一随机初始化权重、`seed = 42`、相同 `PerceptiveActorCritic`（A 组强制 `height = 0, valid = 0`；B 组提供真实理想扫描；关闭额外地图噪声与随机失效）。
- **算力与吞吐**：双卡 RTX 3090（24 GiB × 2），每卡 `2,048` 环境 × `24` 步 = `98,304` 转换/轮；因无 CTS 双前向与独立蒸馏，预计吞吐快于 V3.1（**约 `3.8–4.4 s/iter`**，单次限时软上限 `23h 45m` / 硬上限 `24h`，以 50 轮短测实测校准）：
  1. **`50` 轮 Smoke Test**（各 `4,915,200` 转换）：验峰值显存、吞吐、双卡同步、镜像损失、参数有限性与地图覆盖；
  2. **`1,500` 轮信号排查**（各 `147,456,000` 转换，预计 `1.7–1.9 h/组`）：排查学习信号、正倒有效窗口数与同本体历史替换动作差；若 1,500 轮尚未学会上楼，结论为**证据不足**；
  3. **`15,000` 轮完整对照**（各 `1,474,560,000` 转换，预计单组 `16–18.5 h`；若仅延长 B，因果增益仅在同轮 `A(k) vs B(k)` 报告，B 末轮仅相对外部参照报综合性能；复测种子另计预算）。

---

## 三、V4.0b 规格 — Teacher 能力扩张（V4.0a 达标后启动）

- **地形扩展**：宽梯（`0.42 m`）升至 `0.03–0.24 m`，窄梯（`0.28 m`）限 `0.03–0.20 m`（窄梯 `24 cm` 仅作分布外压测，防 `40.6°` 卡死课程），离散障碍 `blocks` 升至 `0.20 m`；启用下楼梯专项窗与四向课程统计；
- **奖励微调**：新增 `step_retreat (-0.50)`（超过 `2 cm` 重心容差后按回退量惩罚），并将 `step_pitch` 扩展为全窗超限俯仰角速度监控（核查是否压制提前抬轮）；
- **Teacher 特权开关**：预留 `actor_privileged: False | True`（默认 `False`，直接复用可部署 Asymmetric PPO 作 V4.1 Teacher；若需更高越障上限，可开 `True` 让 Teacher Actor 额外读取 `base_lin_vel + loaded + clearance + mu`，完全对齐 Miki 2022 原版特权 Teacher）；
- **新增测试场景**：新建专用 `as2w_model/stairs_24cm.xml`（显式 `0.42 m` 踏宽，不沿用 `0.28 m`）与下楼场景 XML，并直接记录第 9 行实际采样阶高。

---

## 四、V4.1 详细规格 — 严格复现 Miki et al. (*Science Robotics*, 2022)

### 4.1 精确网络与原论文公式（Recurrent Belief Encoder + Attention Gate + Belief Decoder）

输入含噪声本体观测 $o_t^p$（`57` 维；可选拼 `6×57` 历史）与退化高程图 $\tilde{o}_t^e = (\tilde{h}_t, \tilde{v}_t) \in \mathbb{R}^{2 \times 11 \times 17}$：

1. **空间外感知编码（CNN）**：
   $$l_t^e = \text{has\_valid}_t \cdot g_e(\tilde{o}_t^e) \in \mathbb{R}^{64}$$
2. **时序信念编码器（1 层 GRU，`hidden_size = 256`）**：
   $$b'_t,\; h_{t+1} = \operatorname{GRU}\!\big([o_t^p,\; l_t^e],\; h_t\big)$$
3. **注意力门控（Attention Gate）**：
   $$\alpha_t = \sigma\!\big(g_a(b'_t)\big) \in (0, 1)^{64}$$
4. **融合信念状态（Belief State）**：
   $$b_t = g_b(b'_t) + l_t^e \odot \alpha_t \in \mathbb{R}^{64}$$
5. **Student 策略头**：
   $$\hat{a}_t = \pi_{\text{student}}\!\big(o_t^p,\; b_t\big) \in \mathbb{R}^{16}$$
6. **Belief Decoder（仅训练期使用，部署丢弃）**：
   $$\hat{s}_t^p = h_\psi(b_t) \in \mathbb{R}^{198}$$
   显式重建仿真真值特权信息 $s_t^p = [\underbrace{\text{base\_lin\_vel}(3),\; \text{loaded}(4),\; \text{clearance}(4)}_{d_t^{\text{priv}}\,(11)},\; \underbrace{\text{clean\_scan}(187)}_{m_t^{\text{clean}}\,(187)}]$。

### 4.2 在线 DAgger + 截断 BPTT 监督蒸馏损失

冻结 V4.0b Teacher，由 Student 在 `4,096` 并行环境中直接交互采 rollout（每 `T` 步截断 BPTT，严格按 `dones` 清零 `h_t`），联合优化编码器/门控/策略 $\phi$ 与解码器 $\psi$：

$$\mathcal{L}_{\text{student}}(\phi, \psi) = \underbrace{\left\| a_t^{\text{teacher}} - \hat{a}_t \right\|_2^2}_{\mathcal{L}_{\text{BC}}} + w_{\text{map}} \left\| m_t^{\text{clean}} - \hat{m}_t \right\|_2^2 + w_{\text{dyn}} \left\| d_t^{\text{priv}} - \hat{d}_t \right\|_2^2$$

> 将 `187` 维高程重建 $m_t^{\text{clean}}$ 与 `11` 维动力学重建 $d_t^{\text{priv}}$ 分项加权（避免高维高程淹没速度/接触监督），同步支持成对左右镜像样本增强蒸馏；预计 `2,000–4,000` 轮收敛（约 `2–4 h`）。

### 4.3 传感器退化模型（仿真假设，对齐 `MID-360S` + `D435i`）

先在冻结 V4.0b Teacher 上做单因子敏感度扫描，再在 V4.1 DAgger 中混合注入：
- **异步更新率与延迟**：`10 / 20 Hz` 仿真时间调度（`20 Hz` 在 `50 Hz` 下交替间隔 `2 / 3` 步），延迟 `0–100 ms`，区分漏包保持旧图与整图作废，超时清空、重置清队列；
- **几何失真**：回合级全局 Z / XY 漂移 `±4 cm`、逐格高斯噪声 `1–3 cm` + `2%` 离群毛刺、局部空洞与后方遮挡（评估仅前视退化）；
- **极端失效**：`0.2–1.0 s` 连续丢帧与整回合全盲失效（`valid = 0`），逼迫 GRU 记住刚扫过的台阶并使注意力门控 $\alpha_t$ 学会在矛盾/失效时主动闭合。

### 4.4 GRU Student ONNX 导出契约（`as2w-perceptive-miki-v1`）

显式无状态循环输入/输出，完全兼容确定性单步 C++ 推理与外部复位：
- 输入：`observation: float32[1, 716]`、`h_in: float32[1, 1, 256]`
- 输出：`action: float32[1, 16]`、`h_out: float32[1, 1, 256]`
- 每次环境 reset 或重新进入 RL 模式时外部清零 `h_in`；旧部署入口自动拒收。

---

## 五、评测体系、晋级门槛与 V3.1 Sim2Real 并行线

### 5.1 MuJoCo 防自碰扫描器与六类互斥结局

- 新增 `simulation/mujoco_scanner.py`：内存中将所有非世界几何移至组 2（不改 XML），仅对地形白名单组投射 `mj.mj_ray` 并断言全部命中 `geom_bodyid == 0`（修复实测 `6/187` 命中腿轮 bug）。保留站立、俯仰、抬轮、偏航 `90°` 四姿探针（`0/187`）及 Isaac vs MuJoCo 解析台阶逐格比对（坐标与踏面内部高度误差 `< 1e-5`，精确边界格点单列）。
- **测试集**：开发选模集（`165` 正向历史回归 + `90` 倒向 `12/16/20 cm`）；独立封存留出集（新初姿、摩擦、踏宽及 `0 / 2.5 / 5 / 7.5 cm` 台阶相对网格相位偏移）。
- **统一几何对齐结局**（互斥六类）：`not_reached`、`approached_failed`、`contactless_pass`、`contact_pass`、`lateral_exit`、`fell`；同步记录首缘前 `10 cm` 抬升量、穿越首缘轮底净空、前 `0.3 s` 腿/轮目标与后 `1.0 s` 峰谷回退/累计负位移/失速及主被动打滑区分。

### 5.2 各阶段量化验收标准

- **外部盲走参照（精确本地实测）**：
  - `V3.1 9000`：正向 `12/16/20 cm = 30/30, 29/30, 15/30`（90 条楼梯 `0` 跌倒 `0` 侧出），`selection.json` 为 **`eligible=false`**（共同成功样本偏航/横偏中位 `3.50° / 9.38 cm`，低摩擦停车漂移 `2.97 cm` 未过对 V3 门槛）；
  - `V3.1 14999`：倒向 `12/16/20 cm = 20/30, 8/30, 0/30`。
- **V4.0a 晋级门槛**：正向 `12+16 cm ≥ 59/60`、历史正向楼梯 `0` 跌倒 `0` 侧出、倒向 `12 cm ≥ 20/30` 且 `16 cm ≥ 8/30`、停车漂移与横移不恶化；同轮 **B vs A** 满足因果增益（`20 cm` 双向多过 `≥ 3` 条，或共同首碰回退 P90 降 `≥ 20%` 且 `n ≥ 20`、A P90 `≥ 1.0 cm`，或无碰撞通过率显著提升且总通过不降）；同本体历史反事实替换（正确图 / 错图 / 全盲图 / 遮后半区）呈现方向合理的提前动作差异；用第 2 种子复核增益方向。
- **V4.0b 研究目标**：正向 `20 cm ≥ 27/30`、宽梯 `24 cm (0.42 m)` `≥ 21/30`、稳定下楼梯。
- **V4.1 盲退硬门槛**：全盲（`valid=0`）时平地与 `12/16 cm` **零新增跌倒**、正向 **`12+16 cm ≥ 52/60`**、丢帧/恢复切换无剧烈动作跳变；同时核验 Belief Decoder 重建误差收敛且注意力门控 $\alpha_t$ 在丢帧/错图时显著下降（若单策略不达标，启用独立盲走蒸馏或双策略平滑切换）。

### 5.3 V3.1 Sim2Real 并行清单（独立不受 V4 影响）

`9000` 包已于 2026-12-27 通过 `deploy/cli.py check`（11 样本零误差）与 `sim-dds`（5500 步、`crc_errors=0`、最大推理 `0.485 ms`）。后续保持 342 维旧包不变：① 固化 `9000` 并独立导出/校验 `14999`；② 仿真回放全工况 + 状态延迟/断流/退出重入并保存黑匣子；③ 通过后再按 [docs/sim2real.md](../../docs/sim2real.md) 走实机只读 `shadow` 与五阶段验收。

---

## 六、V4.0a 实施清单、三道门禁与 5 个待拍板细节

### 6.1 V4.0a 文件所有权（完全不改 V3.1 CTS 与 342 维部署代码）

| 范围 | 拟新增 / 最小修改文件 |
|---|---|
| 训练端、网络、镜像与导出（提议 Codex） | 新增 `training/loco_rl/modules/perceptive_actor_critic.py`、`training/as2w_tasks/mdp/gait_v4.py`、`training/as2w_tasks/mdp/gait_v4_rules.py`、`training/as2w_tasks/config/as2w/gait_v4_cfg.py`、`experiments/v4-perceptive-base/*`；最小修改 `training/as2w_tasks/vec_env.py`、`training/loco_rl/storage/rollout_storage.py`、`training/loco_rl/cts_mirror.py`、`training/loco_rl/algorithms/ppo.py`（放行非 CTS 通用 `mirror_coef`）、`training/loco_rl/runners/on_policy_runner.py`、`training/scripts/train.py`、`training/scripts/export_policy.py`、`training/as2w_tasks/config/as2w/__init__.py`、`training/as2w_tasks/config/as2w/agents/rsl_rl_ppo_cfg.py` |
| 扫描器、评测、选模与单测（提议 Antigravity） | 新增 `simulation/mujoco_scanner.py`、`simulation/eval_gait_v4.py`、`simulation/manage_gait_v4.py`、`tests/test_perceptive_v4.py`；扩展 `simulation/gait_selection.py` |

### 6.2 三道放行门禁

1. **Gate 1（CPU 单测 + 双进程 Gloo）**：`CNN` 与 `MLP` 输入/输出形状、平地全零（`valid=1`）vs 失明全零（`valid=0`）显式屏蔽、真实射线坐标镜像 `k'=17*(10-iy)+ix`、双向 `axis/s/u` 与下楼正阶高 `abs(origin_z)/N`、终止步/局部重置/原地更新不污染快照、非 CTS 通用 `mirror_coef` 双进程 Gloo 同步、`PyTorch/ONNX` 误差 `< 1e-5`、旧运行时拒收 V4 包、MuJoCo 四姿 `0/187` 自碰与 Isaac 解析台阶逐格比对。
2. **Gate 2（50 轮双卡 Smoke Test，A/B 各一组）**：实测显存峰值、吞吐 `s/iter`、双卡同步、有限性、镜像损失下降、地图有效率与推理 P99。
3. **Gate 3（1,500 轮信号排查 → 15,000 轮对照 + 封存留出集 + 复核种子）**：结果回写 `docs/experiments/` 后解锁 V4.0b 与 V4.1。

### 6.3 编码前待拍板的 5 个小细节

1. **V4.0a `scan_encoder` 默认实现**：用 3 层轻量化 `CNN (~45K 参数)`（对标 Lee 2024），还是先用 `MLP(374→128→64)`？
2. **通用镜像正则**：是否在 [ppo.py](../../training/loco_rl/algorithms/ppo.py#L111-L118) 将 `mirror_coef = 0.5` 泛化到非 CTS `PerceptiveActorCritic`（保持与 V3.1 同等防跑偏对称性）？
3. **V4.0b → V4.1 的 Teacher 形式**：默认直接复用 V4.0b 可部署 Asymmetric PPO（`actor_privileged=False`），还是直接让 V4.0b Teacher Actor 多读 `base_lin_vel + loaded + clearance + mu`（`actor_privileged=True`，更贴近 Miki 2022 原版）？
4. **V4.1 DAgger 截断 BPTT 窗口**：取 `T = 24` 步（`0.48 s`，与 rollout 长度对齐），还是 `T = 48` 步（`0.96 s`，覆盖完整 `1 s` 丢帧）？
5. **V4.0a A/B 预算**：1,500 轮信号排查通过后，A 和 B 是**双组都跑满 `15,000` 轮**（完整因果对照），还是 A 停在 1,500/6,000 轮、仅延长 B 至 15,000 轮（同轮报增益、末轮报综合性能）？
