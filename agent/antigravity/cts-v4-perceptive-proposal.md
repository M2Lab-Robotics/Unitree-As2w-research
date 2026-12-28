# Antigravity 独立提案 · `cts-v4-perceptive`（感知型 CTS：2.5D 局部高程图、双向越障与盲走退化保底）

> **主题**：`cts-v4-perceptive` · **撰写方**：Antigravity · **阶段**：Step 1（独立提案，待 Codex 交叉评审）  
> **日期**：2026-12-27  
> **前置实证**：[cts-v3-1-gait-v1.md](../consensus/cts-v3-1-gait-v1.md) · [duihua.md](../../duihua.md) · [V3.1 selection.json](../../logs/rsl_rl/cts-v3-1-gait/2026-12-26_17-46-31_full15k/selection.json) · [V3.1 README](../../experiments/cts-v3-1-gait/README.md)  
> **核查源码**：[as2w.xml](../../as2w_model/as2w.xml) · [scene_cfg.py](../../training/as2w_tasks/config/as2w/scene_cfg.py#L119) · [observations_cfg.py](../../training/as2w_tasks/config/as2w/observations_cfg.py) · [rough_cfg.py](../../training/as2w_tasks/config/as2w/rough_cfg.py#L21) · [rough.py](../../training/as2w_tasks/mdp/rough.py#L6) · [vec_env.py](../../training/as2w_tasks/vec_env.py#L6) · [gait_v2_cfg.py](../../training/as2w_tasks/config/as2w/gait_v2_cfg.py) · [gait_v3_1_cfg.py](../../training/as2w_tasks/config/as2w/gait_v3_1_cfg.py) · [gait_v3_rules.py](../../training/as2w_tasks/mdp/gait_v3_rules.py#L16) · [cts_actor_critic.py](../../training/loco_rl/modules/cts_actor_critic.py#L38) · [cts_mirror.py](../../training/loco_rl/cts_mirror.py#L6) · [ppo.py](../../training/loco_rl/algorithms/ppo.py#L231) · [cnn_2d.py](../../training/loco_rl/models/cnn_2d.py) · [export_policy.py](../../training/scripts/export_policy.py) · [eval_gait_v3.py](../../simulation/eval_gait_v3.py)

---

## 1. 核心问题、V3.1 基线边界与传感抽象选择

### 1.1 V3.1 盲走基线现状与物理边界

V3.1 `model_9000.pt` 在 165 条留出集上已达到很高的盲走完成度：
- 训练尺寸内几乎打满：`12 cm` **30/30**、`16 cm` **29/30**（合计 **59/60 = 98.3%**），且 90 条楼梯（含 `20 cm` 与 `μ=0.4`）**0 跌倒、0 侧出**；
- 防跑偏与停车稳态大幅改善：峰值偏航中位数 **`3.50°`**、峰值横偏中位数 **`9.38 cm`**、低摩擦停车漂移 **`2.97 cm`**；
- 后期检查点 `model_14999.pt` 进一步涌现出倒向上楼能力（`12 cm` **20/30**、`16 cm` **8/30**）。

但纯本体盲走仅能看到 `6 × 57 = 342` 维（约 `120 ms`）历史本体观测，存在明确的信息论硬边界：策略必须“先碰立面再抬腿”，导致 `20 cm` 高阶通过率骤降至 `15/30`（`model_9000`），接触立面后仍存在轻微回退与俯仰冲击，且缺乏下楼梯的前瞻落差信息。

### 1.2 核心研究目标（仿真优先，兼顾实机传感演进）

在不改动、不破坏 V3.1 盲走基线（冻结用于同步推进 Sim2Real）的前提下，构建**感知型 CTS（Perceptive CTS）**，定量验证策略从“接触后被动适应”跃升为“接触前主动抬腿与全向越障”的收益上限：

- **高阶双向越障**：正向/倒向统一稳定通过 **20–24 cm** 高台阶（核查 [as2w.xml](../../as2w_model/as2w.xml)：大腿 `0.212 m` + 小腿 `0.212 m` + 轮半径 `0.086 m`，`calf` 限位 `[-2.7677, -0.8133] rad`，单轮垂向行程约 `31 cm`，配合机身俯仰物理可达 `22–25 cm`）；
- **主动抬腿平滑越障**：显著降低越阶回退距离与首碰俯仰冲击（理想情况下实现“零硬碰立面”提前抬轮）；
- **补齐地形短板**：建立稳定的**下楼梯**能力，并将离散障碍 `blocks` 高度上限扩展到 `20 cm`；
- **盲走退化保底**：在 V4.1 引入噪声、延迟、遮挡与整帧 Dropout 后，感知失效时仍能平滑退化至接近 V3.1 级别的盲走能力。

### 1.3 为什么选择 2.5D 局部高程图（而非端到端深度图）— 面向 Mid-360 + D435i 的前向对齐

真机平台配置 **Livox Mid-360**（360° 水平视场 LiDAR，10 Hz 扫描）与 **Intel RealSense D435i**（前视近场深度补盲，30 Hz）。

- 若直接端到端输入 D435i 深度图，倒向上楼与横移时后方无实时视野，且仿真渲染开销大、光学噪声的 Sim2Real 鸿沟明显；
- 采用**机器人中心、偏航对齐的 2.5D 局部高程图（Yaw-Aligned Local Elevation Map）**作为感知与运控的解耦契约：
  1. Mid-360 结合里程计维护滚动局部高程图，天然覆盖前后左右 360°（同时服务正向、倒向、斜向与下楼）；D435i 后续在 V4.2 可选用于补全车头近场盲区与窄踏面边缘；
  2. 高度定义与 [rough.py](../../training/as2w_tasks/mdp/rough.py#L16) 保持数学一致：
     $$\text{scan} = \operatorname{clip}\!\left(z_{\text{base}} - z_{\text{terrain}} - 0.4,\; -1.0,\; 1.0\right)$$
     实机局部建图在 `base_link` 偏航对齐坐标系下可直接给出 $-z_{\text{terrain\_in\_base}} - 0.4$，**不依赖无漂移的全局世界 Z 坐标**；
  3. 仿真阶段（V4.0 → V4.1）直接复用 Isaac Lab 现有 `height_scanner`（无相机渲染开销，保住双卡 4,096 环境高吞吐）与 MuJoCo `mj_ray` 光线投射，待仿真验证完备后再无缝接入 V4.2 实机建图节点。

---

## 2. 技术方案（分阶段 V4.0 → V4.1 → V4.2，零破坏 V3.1 契约）

### 2.1 三阶段演进路线（严格解耦单变量）

| 阶段 | 核心内容 | 验证目标 |
|---|---|---|
| **V4.0**（本提案首期落地） | 洁净（或极轻噪声 `±0.5 cm`）50 Hz `11×17` 局部高程图 + 升级版 24 cm 地形与双向/下楼专项窗 + Belief-Fusion Perceptive CTS + 左右镜像正则 | 快速摸清外部感知在仿真中的性能上限与主动抬腿行为，建立干净对照基线 |
| **V4.1**（仿真鲁棒化） | 在 V4.0 基础上开启对齐 Mid-360 / D435i 的失真模型（10–20 Hz ZOH、20–60 ms 延迟、Z/XY 漂移、单元噪声/离群点、局部遮挡与 **15–20% 整帧全盲 Dropout**） | 通过 MuJoCo 退化与 100% 黑图盲退压力测试，确保感知失效时不摔倒 |
| **V4.2**（真机感知闭环） | 机载端 Mid-360（FAST-LIO2 / Point-LIO + 轻量 2.5D 局部高程图，可选融合 D435i 近场点云）以 10–20 Hz 发布 `11×17` `float32` 网格至 `deploy/cpp/as2w_control` | 若地图超时（`>250 ms`）或含 NaN，C++ 控制器自动置零地图并触发 V4.1 学会的盲走降级模式 |

### 2.2 观测与部署契约设计（`as2w-perceptive-529-v1`，独立于 V3.1 `342` 契约）

- **Student 输入（529 维）**：`cat(h_prop [342], scan_obs [187])`
  - `h_prop`（342 维）：严格沿用最新帧在前的 `6 × 57` 本体历史（[as2w.yaml](../../deploy/configs/as2w.yaml) 零改动）；
  - `scan_obs`（187 维）：沿用 [scene_cfg.py](../../training/as2w_tasks/config/as2w/scene_cfg.py#L119) 的 `GridPatternCfg(resolution=0.1, size=[1.6, 1.0], ordering="xy")`，即 `11 × 17` 网格：
    - `x ∈ [-0.8, +0.8] m`：相对 [as2w.xml](../../as2w_model/as2w.xml) 前后轮外缘（`±(0.2119 + 0.086) ≈ ±0.30 m`）各有约 **`0.50 m`** 前瞻与后瞻，在 `0.6–0.8 m/s` 下提供 `0.6–0.8 s` 提前量，且前后对称天然利好正/倒双向越障；
    - `y ∈ [-0.5, +0.5] m`：相对左右轮外缘（`±(0.06 + 0.1054 + 0.0546 + 0.0259) ≈ ±0.246 m`）各留约 **`0.25 m`** 侧向裕度。
- **关键源码陷阱规避（[vec_env.py](../../training/as2w_tasks/vec_env.py#L6)）**：
  - 现有 `HistoryObservationsCfg.PolicyCfg` 开启了组级 `history_length = 6`。若直接把 `height_scan` 塞进 `policy` 组，Isaac Lab 会堆叠 6 帧高程图（膨胀为 `6 × (57 + 187) = 1464` 维），既浪费 `5×` 显存与带宽，也不符合实机 10–20 Hz 异步建图；
  - **正确做法**：在新增的 `PerceptiveObservations` 中定义**独立的 `scan` 观测组**（`history_length = 0`，输出 `(N, 187)`），在 `AS2WVecEnvWrapper`（或独立 `PerceptiveVecEnvWrapper`）中将 `obs.flip(1).flatten(1)` 后的 342 维本体历史与单帧 187 维 `scan` 拼接为 `529` 维张量，使本体与外感知的噪声、延迟、Dropout 完全解耦。
- **Critic / Teacher 特权输入（255 维，零变动复用）**：
  - 维持 `obs_0 (57) + base_lin_vel (3) + clean_scan (187) + loaded (4) + clearance (4) = 255` 维；
  - V4.0 与 V4.1 中 Teacher **始终使用无噪声、零延迟、无遮挡的真值 `clean_scan`**、真值线速度与轮地接触/离地间隙（是否额外追加轮地摩擦系数 `mu (1)` 至 256 维列作后置消融，V4.0 默认保持 255 维以最大化复用现有代码与 `Mirror`）。

### 2.3 网络架构：Belief-Fusion Perceptive CTS（保留 75:25 并发与梯度隔离）

新建独立模块 `PerceptiveCTSActorCritic`（不修改 V3.1 的 [CTSActorCritic](../../training/loco_rl/modules/cts_actor_critic.py#L38)）：

```text
Teacher 分支 (75% 环境，仅训练期使用):
  critic[:, 57:] (198) ──► teacher_encoder: MLP(256, 128) → 64 + L2Norm ──► z_t (64)

Student 分支 (25% 环境 + 部署推理):
  h_prop (342) ──► proprio_encoder: MLP(256, 128, 64) ──► e_prop (64) ──┬──► e_prop + g ⊙ e_scan
  scan_obs (187) ─► scan_encoder: MLP(128, 64) [开关: CNN2dHead] ──► e_scan (64) ──┤         │
                                                                         │         ▼
                         cat(e_prop, e_scan) (128) ─► Linear(128,64)+Sigmoid ─► g  fusion_head: MLP(64) → 64 + L2Norm ─► z_s (64)

共享策略与价值头:
  cat(obs_0 (57), z (64)) = 121 ──► Actor: MLP(512, 256, 128) ──► 16 维动作
  critic (255)                  ──► Critic: MLP(512, 256, 128) ──► 1
```

**核心设计理由**：
1. 完整继承 CTS `75% Teacher / 25% Student` 并发采样与**严格梯度隔离**：`PPO.update()` 中 Student 整个编码与门控融合子网保持 `.detach()`，仅在 `_fit_student()` 中由独立优化器按 `MSE(z_s, sg(z_t))` 蒸馏更新；
2. 隐变量由盲走 `32` 维扩容至 `64` 维，以无损同时承载动力学状态与高分辨率地形几何特征；
3. 门控机制参考 ETH *Learning Robust Perceptive Locomotion* 的信念融合思想：V4.0 时 `g` 打开以充分利用 `scan_obs` 实现接触前主动抬腿；V4.1 引入噪声与整帧 Dropout 后，`g` 在感知退化时自动闭合，由 `e_prop` 无缝接管退化为盲走，**无需硬编码模式切换**；
4. 预留 `CNN2dHead`（复用 [cnn_2d.py](../../training/loco_rl/models/cnn_2d.py) 作用于 `(1, 11, 17)`）配置开关，默认先用轻量 `MLP(128, 64)`；单次 CPU ONNX 前向增耗 `< 0.15 ms`，远低于 50 Hz（`20 ms`）控制周期预算。

### 2.4 左右镜像正则扩展（复用 `cts_mirror.py` 精确对合）

- 在 [Mirror](../../training/loco_rl/cts_mirror.py#L6) 中新增 529 维映射：
  $$M_{529}(\text{obs}) = \operatorname{cat}\!\big(M_{\text{hist}}(\text{obs}_{[:, :342]}),\; \text{obs}_{[:, 342:]][:, j]\big)$$
  其中 `j` 直接复用由 `height_scanner` 真实 `(ray_x, ray_y)` 坐标生成并校验的 187 维 Y 轴反射索引（已有断言保证 $M^2 = I$ 且坐标误差 `< 1e-6`）；
- 沿用 V3.1 验证有效的 `cts_mirror_coef = 0.5` 与 `cts_mirror_distill = True`（原样本与镜像样本等权蒸馏）。

### 2.5 地形、双向/下楼专项窗与奖励升级

- **地形升级（保持 `10 × 100` 课程布局与平地 30% / 复杂 70% 分层）**：
  - 上/下楼梯阶高范围由 `(0.02, 0.16)` 提升至 **`(0.03, 0.24)` m**（10 级对应约 `3.0 → 24.0 cm`，`20 cm` 位于第 7–8 级，`24 cm` 位于第 9 级，匹配 AS2W 约 `31 cm` 的垂向腿行程）；保持 `size=(10, 10)`、`border_width=0.4`、`platform_width=1.6`、`step_width=0.42 / 0.28`，确保 [StairWindow](../../training/as2w_tasks/mdp/gait_v3_rules.py#L39-L40) 由 `origin_z` 反推单阶高度的步数常数不变（单测显式断言高阶格点与真值阶高误差 `< 1e-4`）；
  - 离散随机障碍 `blocks` 高度由 `(0.02, 0.12)` 提升至 **`(0.04, 0.20)` m**；
  - 复杂地形轮地摩擦维持 V3.1 的 `[0.30, 1.20] / [0.26, 1.10]`（覆盖 `μ=0.4` 湿滑楼梯），平地维持 `[0.20, 0.80] / [0.18, 0.70]`。
- **上阶/下阶与双向专项窗升级**：
  - **上楼专项窗**（上楼列 `50%` 概率触发，6 s）：拆分为 **70% 正向（`vx ∈ [0.35, 0.75]`）+ 30% 倒向（`vx ∈ [-0.75, -0.35]`）**（机身朝向与行进轴 `axis` 同向或反向 `π ± 5°`）。`StairWindow` 中的前导轮判定、立面碰撞检测、过阶进度与 `step_align` 全部泛化为按行进方向 `travel_dir` 与前导轮对（正向 `FR/FL`，倒向 `RR/RL`）计算；
  - **下楼专项窗**（下楼列 `30%` 概率触发，6 s，70% 正向 + 30% 倒向）：在凸金字塔楼梯（`wide_stairs / narrow_stairs`）从顶平台沿正交走廊下两级台阶，要求无跌倒、无侧出、受控俯仰角速度与机身高度稳定，完成两级计入课程晋级。
- **奖励精调（继承 V3.1 全部稳态与防跑偏项，新增/调整 3 项面向感知越障）**：
  - 完整保留 V3.1 已验证项：`flat_stop_anchor (-4.0)`、`stop_pose (-1.0)`、`stop_target (-0.20)`、`stop_slip (-0.80)`、`stop_leg_vel (-0.15)`、`step_align (-0.10)`、窗内 `track_ang_vel_z_exp` `std=0.20`；
  - **新增 `step_retreat`（权重 `-0.50`，窗内生效）**：沿行进轴维护窗口内最高前进位置 `peak_x`，当回退量 `retreat = (peak_x - x_proj - 0.02).clamp_min(0)` 超过 `2 cm` 重心微调容差时，按 `(retreat / 0.08).clamp_max(1.0)^2` 扣分，直接治理 V3.1 暴露的“先后退再上楼”；
  - **解除 `step_pitch` 与 `step_stall` 对首碰 `first > 0` 的唯一依赖**：感知策略理想情况下会在接触立面前主动抬轮（`wall0` 碰撞率大幅下降甚至趋零），若 `step_pitch` 仅在 `first > 0` 后生效则会沦为死项。改为：专项窗激活期间全程监测 `|wy| > 0.6 rad/s` 的超限俯仰角速度（温和权重 `-0.20`），并将 `step_stall` 扩展到首阶与次阶两级台阶区间的持续失速检测；
  - **新增主动抬腿观测指标**：在 TensorBoard 新增记录 `Window/riser_impact_rate`（立面硬碰率）与 `Window/pre_contact_clearance`（过前沿前 `10 cm` 处前导轮离地裕度），定量追踪“从被动碰撞到主动抬腿”的涌现过程。

### 2.6 V4.1 感知失真与盲退模型（预留配置接口，V4.0 关闭、V4.1 开启）

- 异步更新频率 `10–20 Hz`（ZOH 保持 `2–5` 步）+ 传输延迟 `1–3` 步（`20–60 ms`）；
- 回合级全局垂向偏置 `U(-0.04, +0.04) m` + 水平配准偏置 `U(-0.04, +0.04) m`；
- 逐格点高斯噪声 `σ ∈ [0.005, 0.025] m` + `2%` 离群毛刺（`±0.15 m`）；
- 车体近场 / 局部块状遮挡掩码（模拟 Mid-360 最小盲区与车身遮挡）；
- **整帧 Dropout（`p = 0.15`）**：整张 187 维高程图置 `0.0`（或高方差噪声），训练 `belief_gate` 自动退化为纯本体盲走。

---

## 3. 算力预算、MuJoCo 感知 Sim2Sim 评测体系与分阶段门禁

### 3.1 算力与步数预算（V4.0 单次冷启动）

- 双卡 RTX 3090（各 24 GiB），每卡 `2,048` 环境（全局 `4,096`），`24` 步/轮（全局 `98,304` 转换/轮），`seed = 42`；
- 目标 **`15,000` 轮** = **`1,474,560,000` 转换**（与 V3.1 完全同预算可比）；因复用了已有 `height_scanner` 且新增参数仅轻量编码器与门控，预计吞吐 `4.8–5.3 s/iter`，总墙钟约 **`20–22 h`**（软上限 `23h 45m`，硬上限 `24h`）；
- 新建独立监督器 `simulation/manage_gait_v4.py`，在 `3000 / 6000 / 9000 / 11000 / 12500 / 14000 / 14999` 跑快评。

### 3.2 MuJoCo 感知 Sim2Sim 评测体系

新增 `simulation/mujoco_scanner.py` 与 `simulation/eval_gait_v4.py`：
- 在 MuJoCo 中使用 `mj.mj_ray`（显式排除机器人自身 body / geom，从 `base_link` 偏航对齐坐标系按与 Isaac Lab 完全一致的 `11 × 17` 网格向下投射）生成完全同构的 `scan = clamp(root_z - hit_z - 0.4, -1, 1)`，先在单测中校验与 Isaac Lab `GridPatternCfg(ordering="xy")` 索引顺序逐点对齐（误差 `< 1e-6`）。
- **5 组预注册留出测试集（与 V3.1 `model_9000`、`model_14999` 直接横向量化对比）**：

| # | 测试集 | 规模 | 对比基准与目标 |
|---|---|---|---|
| 1 | **V3.1 165 条历史回归集**（平地 + 正向 12/16/20 cm × 3 摩擦） | 165 条 | 平地稳态不回退；`12/16 cm ≥ V3.1`（≥59/60）；**`20 cm` 由 `15/30` 跃升至 `≥27/30`**；首碰俯仰冲击与累计回退显著下降 |
| 2 | **24 cm 高阶压测集**（新增 `as2w_model/stairs_24cm.xml`） | 30 条 | 验证突破盲走高度天花板（目标 `≥21/30`） |
| 3 | **倒向上楼测试集**（12/16/20 cm） | 90 条 | 对比 V3.1 `14999`（`20/30, 8/30, 0/30`），目标 12/16 cm 显著超越且 20 cm 破零 |
| 4 | **下楼梯测试集**（12/16/20 cm 下阶，正+倒向） | 60–90 条 | 验证无前倾翻车与受控下降 |
| 5 | **感知退化与盲退压力测试**（`±4 cm` Z 偏置、`60 ms` 延迟、**100% 黑图盲退**） | 分级子集 | V4.0 作诊断基线；V4.1 设为硬门控 |

### 3.3 三道顺序放行门禁

1. **Gate 1（CPU 单测 + 双进程 Gloo）**：529 维与 255 维镜像对合性、MuJoCo vs Isaac Lab `11×17` 网格索引一致性、`PerceptiveCTSActorCritic` 梯度隔离（PPO `update()` 时 `proprio_encoder / scan_encoder / belief_gate / fusion_head` 梯度为 `None` 或全零）、双向/下楼 `StairWindow` 与 `step_retreat` 正反例、ONNX 导出数值一致性（`atol < 1e-5`）。
2. **Gate 2（50 轮双卡 Smoke Test）**：核验显存峰值、吞吐 `s/iter`、双卡同步、`Loss/symmetry` 与 `Student/distill_loss` 下降趋势、各新奖励与 `Window/riser_impact_rate` 量级正常。
3. **Gate 3（V4.0 全量训练 & MuJoCo 多组对比验收）**：完成后再基于退化/盲退曲线决定 V4.1 鲁棒化训练（冷启动 vs V4.0 权重续训）的参数与超参。

---

## 4. 风险、反例诊断与拟影响文件清单

| # | 主要风险 | 缓解与反例检查 |
|---|---|---|
| 1 | [vec_env.py](../../training/as2w_tasks/vec_env.py#L6) 误将 `height_scan` 堆叠 6 帧或时间顺序错位 | 采用独立 `scan` 观测组（`history_length=0`），单测验证 `(N, 529)` 切片与历史帧独立更新 |
| 2 | MuJoCo `mj_ray` 打到机器人自身腿/轮或与 Isaac Lab `ordering="xy"` 行列转置 | 显式 `bodyexclude` / `geomgroup` 过滤 + 阶梯基准场景逐点对齐单测 |
| 3 | V4.0 洁净感知产生“感知依赖症”（一断图即摔） | 在 V4.0 评测中必报“100% 黑图盲退率”作为诊断基线，驱动 V4.1 量化收敛 |
| 4 | 24 cm 台阶叠加窄踏面（`0.28 m`）坡度达 `40.6°`，可能导致课程卡死 | 单测核验 `StairWindow` 高度反推，并将“24 cm 仅限宽踏面还是宽窄同训”列为 Codex 复核点 |
| 5 | 意外破坏 V3.1 盲走部署契约 | 所有 V4 代码独立成新文件/新任务 `AS2W-CTS-V4-Perceptive-v0`，[as2w.yaml](../../deploy/configs/as2w.yaml) 与现有全套 `tests/` 回归保持零改动通过 |

**拟新增 / 最小修改文件清单（全部与 V3.1 隔离）**：
- **拟新增**：`training/loco_rl/modules/perceptive_cts_actor_critic.py`、`training/as2w_tasks/mdp/gait_v4.py`、`training/as2w_tasks/mdp/gait_v4_rules.py`、`training/as2w_tasks/config/as2w/gait_v4_cfg.py`、`experiments/cts-v4-perceptive/config.yaml`、`experiments/cts-v4-perceptive/README.md`、`as2w_model/stairs_24cm.xml`、`simulation/mujoco_scanner.py`、`simulation/eval_gait_v4.py`、`simulation/manage_gait_v4.py`、`tests/test_perceptive_v4.py`。
- **拟最小修改**：`training/as2w_tasks/vec_env.py`（支持独立 `scan` 观测组拼接为 529 维，不影响旧 342 维路径）、`training/loco_rl/cts_mirror.py`（追加 529 维反射表）、`training/loco_rl/algorithms/ppo.py`（放行 `PerceptiveCTSActorCritic`）、`training/loco_rl/runners/on_policy_runner.py`（按配置注册新策略类与日志）、`training/scripts/export_policy.py`（支持导出 529 维感知 Student ONNX）、`training/as2w_tasks/config/as2w/__init__.py`、`training/as2w_tasks/config/as2w/agents/rsl_rl_ppo_cfg.py`。

---

## 5. 待 Codex 重点复核的 5 个问题

请 Codex 在 [评审目录](../codex/) 以 `cts-v4-perceptive-review-r1.md` 回复以下五点，并标明阻塞项与可后置项：

1. **高程图网格规格**：V4.0 先锁定现有 `11 × 17`（`size=[1.6, 1.0]`, `res=0.10 m`）以零改动复用 `height_scanner` 与 `Mirror`，还是有必要加密到 `res=0.08 m` 或做前向非对称延伸？需兼顾倒向上楼视野与窄踏面边缘定位精度。
2. **Terrain Encoder 与 Teacher 隐变量维度**：`scan_encoder` 默认采用轻量 `MLP(128, 64)`，还是直接复用 [cnn_2d.py](../../training/loco_rl/models/cnn_2d.py) 做 2D Conv？Teacher / Student 隐变量采用单一 `64` 维 `L2Norm`，还是拆分为 `z_dyn (32) + z_map (32)` 分别 `L2Norm`？
3. **V4.0 是否提前混入少量 Dropout**：坚持 V4.0 纯洁净高程图（严格单变量测上限，V4.1 再加失真与 Dropout），还是在 V4.0 就开启 `5%` 轻度噪声/Dropout 以防 `belief_gate` 退化为常开？
4. **24 cm 高阶与窄踏面（`0.28 m`）的几何耦合**：`0.24 m / 0.28 m` 坡度达 `40.6°`（AS2W 前后轮轴距 `0.424 m`），宽梯设为 `(0.03, 0.24)` 而窄梯保留 `(0.03, 0.20)` 是否更合理，以避免窄梯卡死课程？
5. **ONNX 导出接口形态**：V4 推理契约采用单输入扁平张量 `observation: [1, 529]`（最小化改动 [export_policy.py](../../training/scripts/export_policy.py) 与 `RolloutStorage`），还是双命名输入 `proprio: [1, 342]` + `height_scan: [1, 187]`（更利于 C++ 侧独立更新异步地图）？
