# AS2W V4 感知型轮足运动控制 · 顶刊论文与开源项目深度调研

> **主题**：`cts-v4-perceptive` 文献与开源项目深度调研 · **撰写方**：Antigravity  
> **日期**：2026-12-28  
> **适用平台**：Unitree AS2W 四轮足机器人（16-DoF：12 腿关节位置 + 4 轮速度，Isaac Lab + `rsl_rl` + MuJoCo + C++ ONNX 50 Hz，实机传感器 `MID-360S` + `RealSense D435i`）  
> **关联文档**：[cts-v4-perceptive-v1.md](../consensus/cts-v4-perceptive-v1.md)（冻结待升级为 `v2`） · [imported-files.json](../../docs/imported-files.json) · [ppo.py](../../training/loco_rl/algorithms/ppo.py#L61-L64)

---

## 一、顶刊 / 顶会代表论文深度拆解（2022–2025）

### 1. Miki et al. (*Science Robotics*, 2022) — 鲁棒感知与盲退保底的奠基作
- **论文**：*Learning robust perceptive locomotion for quadrupedal robots in the wild*（Takahiro Miki, Joonho Lee, Jemin Hwangbo, Lorenz Wellhausen, Vladlen Koltun, Marco Hutter；ETH RSL / KAIST / Intel）
- **核心问题**：真实野外中深度相机 / LiDAR 高程图常因雪、水、雾、植被、反光、遮挡而严重失真甚至失效，策略必须动态判断“何时信任外感知、何时退回纯本体盲走”。
- **感知输入**：机器人本体历史 $o_t^p$ + 围绕各足端以同心圆采样的局部高程点 $\tilde{o}_t^e$，训练时注入高强度噪声、坐标偏移（shift）、离群点（outlier）与随机遮挡 / 丢帧（dropout）。
- **核心网络与精确公式（Recurrent Belief Encoder + Attention Gate + Belief Decoder）**：
  1. 外感知编码：$l_t^e = g_e(\tilde{o}_t^e)$
  2. 时序信念更新（GRU）：$b'_t, h_{t+1} = \operatorname{GRU}(o_t^p, l_t^e, h_t)$
  3. 注意力门控（Attention Gate）：$\alpha_t = \sigma(g_a(b'_t)) \in (0, 1)^d$
  4. 信念状态融合：$b_t = g_b(b'_t) + l_t^e \odot \alpha_t$
  5. 特权状态解码器（Belief Decoder）：$\hat{s}_t^p = h_\psi(b_t)$，显式重建仿真真值特权信息（**无噪声真值高程图、摩擦系数、外力扰动、基座速度等**）
  6. Student 总损失：
     $$\mathcal{L}_{\text{total}}(\phi, \psi) = \mathcal{L}_{\text{BC}} + w_{\text{recon}} \frac{1}{N}\sum_{i=1}^N \left\| s_t^p - \hat{s}_t^p \right\|_2^2$$
- **对 AS2W 的关键启示**：**真正让门控学会辨别视觉失真与盲走退化的，是 `GRU 时序矛盾记忆 + Belief Decoder 显式重建损失`**，而不是单纯在前馈网络里加一个无重建监督的 Sigmoid 门。

### 2. Lee et al. (*Science Robotics*, 2024) — 与 AS2W 形态最同构的轮足标杆
- **论文**：*Learning robust autonomous navigation and locomotion for wheeled-legged robots*（Joonho Lee, Marko Bjelonic, Alexander Reske, Lorenz Wellhausen, Takahiro Miki, Marco Hutter；ETH RSL / Swiss-Mile，ANYmal-on-Wheels）
- **硬件与动作同构性**：16-DoF 四轮足，底层直接输出 **12 腿关节位置 + 4 轮速度**，绕开传统 CPG 启发式，涌现出“平地高效滚动、台阶主动抬腿迈越”的混合步态。
- **感知栈**：前后多向 LiDAR → GPU 实时局部高程图（`elevation_mapping_cupy`）；底层运控提取**足端周围局部高程采样（Foot Scans）**，高层导航提取更大范围机身周围高程（Base Scans）。
- **网络结构与训练范式**：分层 RL，底层采用 **Teacher-Student 特权学习**；Student 使用 **MLP + GRU（处理时序历史）+ CNN（处理空间高程网格）** 融合本体与高程图。
- **对 AS2W 的关键启示**：直接印证了 **“360° LiDAR → 2.5D 局部高程图 → CNN/MLP+时序网络 → 12 腿位置 + 4 轮速”** 是轮足机器人最经顶刊验证的技术主线。

### 3. Plozza et al. (ICRA / `arXiv:2505.12537`) — 资源受限端侧高程图运控
- **论文**：*Robust Reinforcement Learning-Based Locomotion for Resource-Constrained Quadrupeds with Exteroceptive Sensing*（ETH Zurich Center for Project-Based Learning）
- **开源仓库**：[`ETH-PBL/elmap-rl-controller`](https://github.com/ETH-PBL/elmap-rl-controller)（基于 Isaac Gym + `rsl_rl` + `elevation_mapping_cupy`，目标端侧 Jetson Orin Nano）
- **核心创新**：**并发训练 RL 运控策略与轻量状态估计器**，由该状态估计器直接为 `elevation_mapping_cupy` 提供里程计输入，减轻甚至替代重型 VIO 算力开销。
- **对 AS2W 的关键启示**：与你们现有的 `rsl_rl` 架构血缘极近，是机载算力受限条件下将高程图闭环落到实机的极佳工程参考。

### 4. PIM — Long et al. (`arXiv:2411.14386`) — 最贴合 `MID-360S` 的单阶段高程图方案
- **论文**：*Learning Humanoid Locomotion with Perceptive Internal Model*（Junfeng Long 等，Shanghai AI Lab / HKU / ZJSU / SJTU；项目页：[junfeng-long.github.io/PIM](https://junfeng-long.github.io/PIM/)）
- **核心思想**：**在 HIM（Hybrid Internal Model）上直接扩展局部高程图**，不渲染昂贵深度图，仿真直接用真值障碍高度采样（报告单张 RTX 4090 约 3 小时收敛）。
- **实机感知链**：直接使用 **Livox MID-360 + FAST-LIO** 构建机器人中心、重力对齐的局部高程图（足端周围约 `0.8 m × 1.2 m` 网格），并配套开源建图工具 `smoggy-P/elevation_mapping_humanoid`。
- **损失与奖励**：PPO + **内部模型速度预测回归与对比损失**（预测 $\hat{v}_{t+1}$ 与下一步潜变量 $l_t$）+ 高程噪声/漂移随机化 + **不安全落脚点惩罚**。
- **对 AS2W 的关键启示**：与本仓库历史上的 `HistoryActorCritic`（HIM）同源，且与你们手头的 **`MID-360S` + `FAST-LIO`** 实机栈高度吻合，是**单阶段高效复现**的首选论文之一。

### 5. PIE — Luo et al. (IEEE RA-L 2024, `arXiv:2408.13740`) — 单阶段隐-显式双头监督
- **论文**：*Parkour with Implicit-Explicit Learning Framework for Legged Robots*（Shixin Luo 等，浙江大学）
- **代码状态**：作者暂未公开官方 GitHub 仓库（社区笔记索引见 `ImChong/Robotics_Notebooks`）。
- **核心网络与损失**：**单阶段端到端 PPO**，用双层隐-显式估计器（CNN + MLP + Transformer Encoder + GRU）融合历史深度图与本体状态：
  - **显式监督输出（MSE 损失）**：基座速度 $\hat{v}_t$（$\mathcal{L}_{\text{vel}}$）、足端净空 $\hat{h}_{ft}$（$\mathcal{L}_{\text{foot}}$）、局部地形高程图重建 $\hat{m}_t$（$\mathcal{L}_{\text{map}}$）；
  - **隐式输出（VAE KL 散度正则）**：潜变量 $z_t^m$ 吸收难以显式建模的打滑、形变与未观测扰动；
  - Critic 仍独享特权真值信息。
- **对 AS2W 的关键启示**：如果坚持用单阶段或想在 CTS 中保留地形精度，**显式增加 $\mathcal{L}_{\text{map}} + \mathcal{L}_{\text{vel}} + \mathcal{L}_{\text{foot}}$ 重建头**比只做隐变量 MSE 更能防止台阶边缘信息丢失。

### 6. BeamDojo — Wang et al. (RSS 2025, `arXiv:2502.10363`) — 双 Critic 与两阶段虚拟高程课程
- **论文**：*Learning Agile Humanoid Locomotion on Sparse Footholds*（Shanghai AI Lab / SJTU；项目页：[why618188.github.io/beamdojo](https://why618188.github.io/beamdojo)）
- **实机感知**：机载 LiDAR 局部高程图。
- **两项值得借鉴的训练技巧**：
  1. **Double Critic（双价值网络）**：将“稠密运控跟踪奖励”与“稀疏落脚/过阶奖励”解耦到两个 Critic 分支，防止两类量纲/方差悬殊的回报互相干扰；
  2. **两阶段地形课程**：Stage 1 在平地物理上喂入虚拟地形高程图（误踩不摔死，先快速学会提前抬腿看图规划），Stage 2 再切入真实复杂地形微调。

### 7. Extreme Parkour — Cheng et al. (ICRA 2024) — 开源前视深度蒸馏标杆
- **论文**：*Extreme Parkour with Legged Robots*（Xuxin Cheng, Kexin Shi, Ananye Agarwal, Deepak Pathak；CMU）
- **开源仓库**：[`chengxuxin/extreme-parkour`](https://github.com/chengxuxin/extreme-parkour)（Isaac Gym + `rsl_rl`，含训练/DAgger/JIT 导出全脚本）
- **核心流水线**：Stage 1 用特权 `Scandots`（密集高程采样点）训练 Teacher；Stage 2 用 **ConvNet-GRU + DAgger** 从单颗前视深度相机（如 D435i）蒸馏 Student，并用 Teacher/Student 混合航向信号（MTS）防止偏航漂移。
- **局限**：仅面向前视深度相机，**缺乏后方视野**，不适合单独承担 AS2W 的倒向上楼任务，但可作后续融合 **D435i** 的重要参考。

### 8. CTS（Wang et al., RA-L 2024）与感知扩展 **CTS-MoE**
- **原版 CTS**（`arXiv:2405.10830`，SUSTech / ZJUI / LimX）：如本仓库 V1–V3.1 已复现，核心面向**“特权 Teacher（看高程图）→ 盲走 Student（仅看本体历史）”的并发师生训练**。原论文并非为“带外感知 Student”设计。
- **CTS-MoE**（*Keeping Jerk in Check: Jointly Trained Perception-Gated Experts for Smooth Terrain Transitions*）：将 CTS 推广到感知场景，采用 **感知门控稠密混合专家 Actor（Perception-Gated Dense MoE）+ 分离的任务 Critic**，消除平地滚动与台阶攀爬之间的切换冲击（jerk）；社区已有 Isaac Lab 复现 [`wertyuilife2/go2_rl_robotlab`](https://github.com/wertyuilife2/go2_rl_robotlab)。

### 9. 轮足机器人爬楼专项补充（2024–2025）
- **Chamorro et al. (`arXiv:2402.06143`)**：*Reinforcement Learning for Blind Stair Climbing with Legged and Wheeled-Legged Robots* — 指出对离散台阶，**位置控制目标（position-based）**相比纯速度跟踪更利于爬楼规划，并采用布尔开关区分爬楼模式（在 Ascento 轮足上爬上 15 cm 台阶）。
- **CTBC (`arXiv:2509.02986`)**：*Contact-Triggered Blind Climbing for Wheeled Bipedal Robots* — 检测轮障碰撞后触发前馈抬腿动作。
- **FLORES (`arXiv:2507.22345`)**：基于 HIM 适配轮足滚/走多模态切换。

---

## 二、可直接参考的开源项目地图

| 仓库 | 仿真 / RL 栈 | 感知 / 建图方案 | 对 AS2W 的直接复用价值 |
|---|---|---|---|
| [`fan-ziqi/robot_lab`](https://github.com/fan-ziqi/robot_lab) | Isaac Lab + `rsl_rl` | 标准 Rough `height_scan`（含 Go2W / B2W） | 本仓库上游之一，标准 Asymmetric PPO 感知基线参考 |
| [`zhaozijie2022/LocoWheeledLegged`](https://github.com/zhaozijie2022/LocoWheeledLegged) | Isaac Lab + `rsl_rl` | Go2W 轮足控制与部署链 | 本仓库直接上游，观测/动作/滤波完全同源 |
| [`unitreerobotics/unitree_rl_lab`](https://github.com/unitreerobotics/unitree_rl_lab) | Isaac Lab + `rsl_rl` | Unitree 官方感知/地形框架 | 官方工程规范与资产/环境配置参考 |
| [`leggedrobotics/elevation_mapping_cupy`](https://github.com/leggedrobotics/elevation_mapping_cupy) / [`_core`](https://github.com/leggedrobotics/elevation_mapping_cupy_core) | ROS 1/2 或纯 Python (CuPy) | GPU 2.5D 高程图（漂移补偿、可见性清理） | 工业级实机高程图标准，V4.2 对齐 `MID-360S` 首选 |
| [`smoggy-P/elevation_mapping_humanoid`](https://github.com/smoggy-P/elevation_mapping_humanoid) | ROS + FAST-LIO | **单颗 Livox MID-360** 机器人中心高程图 | 与 PIM 及你们现有 `MID-360S` 传感器**完全对口** |
| [`hku-mars/FAST_LIO`](https://github.com/hku-mars/FAST_LIO) + [`Livox-SDK/Livox-SDK2`](https://github.com/Livox-SDK/Livox-SDK2) | C++ / ROS | 实时 LiDAR-惯性里程计前端 | V4.2 实机 `MID-360S` 位姿与点云去畸变标准组件 |
| [`ETH-PBL/elmap-rl-controller`](https://github.com/ETH-PBL/elmap-rl-controller) | Isaac Gym + `rsl_rl` | 高程图 RL + 并发状态估计器（Orin Nano） | ICRA 2025 完整开源训练/部署代码，资源受限端侧标杆 |
| [`DongyangLin/HIM-PIM-isaaclab`](https://github.com/DongyangLin/HIM-PIM-isaaclab) | Isaac Lab | HIM / PIM 高程图运控实现 | 与仓库同在 Isaac Lab 生态，复现路线 II 可直接对标 |
| [`wertyuilife2/go2_rl_robotlab`](https://github.com/wertyuilife2/go2_rl_robotlab) | Isaac Lab + MuJoCo | **MoE-CTS** 感知门控混合专家 + Sim2Sim | 若保留 CTS 骨架，可参考其感知门控专家与 MuJoCo 链路 |
| [`leggedrobotics/foothold-prediction-model`](https://github.com/leggedrobotics/foothold-prediction-model) | Isaac Lab | 围绕预测落脚点的局部高程 Patch 采样 | 精细窄踏面/高阶越障的高程采样进阶参考 |
| [`chengxuxin/extreme-parkour`](https://github.com/chengxuxin/extreme-parkour) | Isaac Gym + `rsl_rl` | `Scandots` → ConvNet-GRU 深度图 DAgger | 后续引入 `RealSense D435i` 前视补盲的成熟参考 |

---

## 三、以论文与开源标准严格审计 `cts-v4-perceptive-v1.md`

坦诚审计现有 [cts-v4-perceptive-v1.md](../consensus/cts-v4-perceptive-v1.md)，哪些是**自拼简化、缺少文献背书**，哪些是**必须保留的硬工程成果**：

### 暴露的 4 项科研严谨性缺口
1. **缺少显式特权重建监督（Belief Decoder / $\mathcal{L}_{\text{map}}$）**：Miki 2022 用 $\mathcal{L}_{\text{recon}}$ 重建真值特权信息，PIE 2024 用 $\mathcal{L}_{\text{vel}}+\mathcal{L}_{\text{foot}}+\mathcal{L}_{\text{map}}$ 显式监督地形与足端净空。`v1` 仅靠 `64` 维隐变量 MSE 蒸馏，没有任何文献证明该结构能保留窄踏面台阶边缘或逼迫门控学会识别传感器矛盾。
2. **前馈 `6` 帧（`100 ms`）难以替代 GRU 时序信念记忆**：Miki 2022 与 Lee 2024 均依赖 **GRU** 维持秒级历史与视觉-本体冲突记忆；当 V4.1 出现 `0.2–1.0 s` 丢帧或车身遮挡时，`100 ms` 滑动窗无法记住刚刚扫过的台阶边缘。
3. **缺少“最简标准开源基线”对照**：`v1` 的核心模块（无解码器前馈门控 64 维 CTS）既不是原版 CTS（盲走 Student），也不是原版 Miki 2022、Lee 2024、PIM 或 `robot_lab` 标准 Asymmetric PPO——发表或内部评审时难以解释“每个设计是从哪验证过来的”。
4. **扁平 MLP 对高程网格的平移不变性较弱**：Lee 2024 使用 CNN 处理局部空间高程网格（并关注足端周边局部高程）；`v1` 把 `187` 维高程直接送进扁平 MLP，面对 `0.28 m` 窄踏面相对网格的相位偏移泛化能力可能弱于 CNN/Patch 编码器。

### 无论选哪套论文基线都应 100% 保留的工程成果
- `11 × 17`（`ordering="xy"`，`k = 17 * iy + ix`）对称高程网格 + `valid` 有效位掩码；
- 双向专项窗 5 处正向硬编码修复（统一 `axis / s / u`、动态前导轮组、`MODE_REVERSE`、下楼正阶高 `abs(origin_z) / N`）；
- MuJoCo 射线防自碰方案（内存非世界几何移入组 2，修复实测 `6/187` 命中腿轮 bug）；
- 六类互斥过阶结局（单列 `contactless_pass`）+ 同本体历史反事实校验 + `V3.1 9000` Sim2Real 独立并行线。

---

## 四、面向 AS2W 的三套论文对标 V4 候选路线（供拍板升级 `v2`）

| 对比维度 | **路线 I（强烈推荐 · 科研最严谨）**<br>标准 Asymmetric PPO → Miki 2022 GRU+Decoder | **路线 II（单阶段高效 · 最贴合 `MID-360S`）**<br>严格复现 PIM (`arXiv:2411.14386`) | **路线 III（复用 CTS 基建 + 补齐监督）**<br>CTS 75:25 + PIE/Miki 显式重建头 |
|---|---|---|---|
| **直接对标文献 / 仓库** | `robot_lab` 标准感知基线 → Miki et al. (*Science Robotics* 2022) / Lee et al. (*Science Robotics* 2024) | Long et al. (`arXiv:2411.14386`) + `DongyangLin/HIM-PIM-isaaclab` + `smoggy-P/elevation_mapping_humanoid` | Wang et al. (`arXiv:2405.10830`) + PIE (`arXiv:2408.13740`) 显式重建 + `CTS-MoE` 参考 |
| **V4.0 Baseline 结构** | 零魔改 Asymmetric PPO：Actor 吃 `h_prop + CNN/MLP(height, valid)`，Critic 吃真值特权信息 | 单阶段 **PIM**：历史本体 + 高程图编码预测 $\hat{v}_{t+1}$ 与内部潜变量（对比+回归损失）+ Actor | 保留 75:25 并发 CTS，但为 Student 增加显式解码器头（重建真值 `clean_scan + lin_vel + clearance`） |
| **V4.1 鲁棒盲退机制** | 严格按 Miki 2022 公式上 **GRU Belief Encoder + Attention Gate $\alpha_t$ + Belief Decoder $\mathcal{L}_{\text{recon}}$** | 在 PIM 上叠加高程噪声/漂移/丢帧，或接入 Miki 2022 门控 | 叠加噪声/丢帧 + 门控（须同时与路线 I 的标准 Asymmetric PPO 对照） |
| **源码改造量** | V4.0 **极小**；V4.1 上 GRU 需为 [ppo.py](../../training/loco_rl/algorithms/ppo.py#L61-L64) 补充分布式 recurrent 支持（目前拒收 `is_recurrent`） | **中等**（仓库已有 `HistoryActorCritic` HIM 基因，无需双卡师生掩码） | **小**（直接复用 V3.1 CTS 双卡分布式训练与镜像链） |
| **科研可解释性** | ⭐⭐⭐⭐⭐ 每个模块与损失项均有顶刊逐公式出处，审稿/答辩最硬 | ⭐⭐⭐⭐ 单阶段快且与 `MID-360S + FAST-LIO` 实机链严丝合缝 | ⭐⭐⭐ 需额外跑标准 Asymmetric PPO 对照才能排除自拼架构质疑 |
| **推荐场景** | 追求严谨科研论文复现、最强盲退鲁棒性（含长时丢帧记忆） | 追求最快跑通 `MID-360S` 感知越障仿真到实机闭环 | 想最大程度复用 V3.1 CTS 代码与 `model_9000` 经验对比 |

---

## 五、V4.2 实机感知栈开源选型参考（提前对齐接口，本阶段不接入）

面向你们已有的 **`MID-360S` + `RealSense D435i`**：
1. **主链（360° 全向覆盖，天然支持正/倒双向越障）**：  
   `Livox-SDK2` → `FAST-LIO`（里程计 + 去畸变点云）→ `elevation_mapping_cupy`（推荐，带漂移补偿与可见性清理）或轻量 `smoggy-P/elevation_mapping_humanoid` → 在 `base_link` 偏航对齐坐标系下按 `11×17`、`0.10 m` 查询并输出 `[height, valid, timestamp]`。
2. **可选补盲（近场窄踏面边缘）**：后续若实测发现 `MID-360S` 在车头正下方存在近场盲区，再参考 `extreme-parkour` 或点云融合把 `D435i` 近场点云并入同一张 `elevation_mapping_cupy` 高程图，**避免策略直接耦合单向深度图导致倒向上楼失明**。
