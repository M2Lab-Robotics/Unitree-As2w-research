# CTS V4 感知型运动控制（与 V3.1 Sim2Real 并行）最终执行方案

> **主题**：cts-v4-perceptive · **版本**：v1 · **状态**：Agreed（双方完成 R1 交叉评审，用户授权由 Antigravity 最终定稿）
> **日期**：2026-12-28
> **来源**：[Codex 提案](../codex/cts-v4-perception-proposal.md) · [Antigravity 提案](../antigravity/cts-v4-perceptive-proposal.md) · [Codex R1 评审](../codex/cts-v4-perceptive-review-r1.md) · [Antigravity R1 评审](../antigravity/cts-v4-perceptive-review-r1.md)
> **签字记录**：Antigravity（2026-12-28 完成交叉评审、源码核验与最终定稿） · Codex（R1 全部五项建议与 P0-1~P0-5 阻塞项已逐项合入，正式长训前可做可选复签）

---

## 一、双向分歧裁决与逐项采纳 / 替代清单

| # | 议题 | 最终裁决（v1 默认值） | 采纳 / 替代理由与来源 |
|---|---|---|---|
| 1 | 主题名与文档路径 | 统一主题 `cts-v4-perceptive`，保留两份原提案路径不变 | 遵守 [agent/README.md](../README.md) 命名规范，不改写历史提案 |
| 2 | 高程网格布局 | **`11 行(y) × 17 列(x)`**，`10 cm` 对称网格（`±0.8 m × ±0.5 m`），显式锁定 `ordering="xy"`、`k = 17 * iy + ix`（左下 `(-0.8, -0.5)`，中心 `k = 93`，镜像 `k' = 17 * (10 - iy) + ix`） | Codex R1 撤回 `x` 优先分行方案并采纳本网格；后续先扫 `0 / 2.5 / 5 / 7.5 cm` 相位偏移再决定是否加密 |
| 3 | 缺失值与全盲隔离 | 双通道 `height (187) + valid (187)`（先从原始命中判定有限性，再清理/裁剪/无效填零）；网络内以 `has_valid = (valid.sum(-1, keepdim=True) > 0)` 显式屏蔽全失效地形支路 | 解决 [rough.py](../../training/as2w_tasks/mdp/rough.py#L17) `nan_to_num` 混淆及平地 `base_z = 0.4 m` 合法全零（`valid=1`）与丢图全零（`valid=0`）不可分问题，消除全失效时 MLP 偏置残留（Codex R1 P0-2） |
| 4 | 网络架构与梯度路径 | **64 维 Belief-Fusion 门控蒸馏 CTS**：`MLP(128, 64)`、单一 `64` 维 `L2Norm` 隐变量、Teacher `198` 维特权输入、Actor `121 = 57 + 64`、Student 四子网封装为单一可调用 `student_encoder`，PPO 路径严格 `.detach()` + 独立蒸馏 | Codex R1 撤回 PPO 直训共享地形支路方案；消除 75% Teacher 捷径及 V4.1 噪声地图分布偏移 |
| 5 | ONNX 输入契约 | **单输入扁平张量 `observation: float32[1, 716]`**（依次 `proprio 342 + height 187 + valid 187` → `action: float32[1, 16]`），契约名 `as2w-perceptive-716-v1`，异步缓存与拼接在模型外完成 | 采纳 Codex R1 建议：训练/导出共用布局，改动最小；因 [runtime.py](../../deploy/common/runtime.py#L63) 与 [policy.cpp](../../deploy/cpp/policy.cpp#L88) 均硬检 `inputs == 342`，旧部署入口**零改动自动拒收**。双输入接口后置至 V4.2 评估 |
| 6 | 首轮 A/B 初始化 | **同一随机初始化**的 A/B 严格因果对照（同 64 维门控网络、干净 Teacher、75:25 角色、原 V3.1 阶高与奖励、上楼专项正倒 `70:30`；A 组将 Student 的 height 与 valid 恒置零，含 Teacher 环境蒸馏输入；B 组提供真实扫描）；`9000` / `14999` 冻结作外部盲走参照 | 采纳 Codex R1 P0-1：64 维融合架构无法直接零填充 `9000` 的 89 维 Actor 首层（特征语义不同）。直接引用已归档的 [2026-12-27-cts-v3-1-gait.md](../../docs/experiments/2026-12-27-cts-v3-1-gait.md)，**不再重复补评 `11000 / 12500 / 14000`** |
| 7 | V4.0 噪声与 Dropout | V4.0 关闭额外地图噪声与随机失效，保留原本体观测噪声；全盲、错图、后方遮挡仅在评测期注入 | 保持 V4.0 因果验证干净；延迟、遮挡、连续失效留到 V4.1 专项训练 |
| 8 | 扩展阶段阶高（V4.0b） | 宽梯（`0.42 m`）最高 `24 cm`、窄梯（`0.28 m`）最高 `20 cm`（窄梯 `24 cm` 仅作分布外测试），按正倒与上下分四组 | 避免 `0.24 / 0.28 = 40.6°` 窄梯卡死课程；V4.0a 仍沿用 V3.1 `0.02–0.16 m` |
| 9 | MuJoCo 射线防自碰 | 内存将非世界几何划入组 2（不改 XML），按地形白名单组投射，并断言所有命中 `geom_bodyid == 0` | Codex R1 P0-3 实测复现：`stairs_12cm.xml` 在默认组 0 加 `bodyexclude=base_link` 仍有 **`6/187`** 命中非世界刚体；移至组 2 后为 **`0/187`** |
| 10 | 基线口径与设备命名 | `V3.1 9000` 在 `selection.json` 为 `eligible=false`（`drift` 未过对 V3 门槛，删除“停车已改善”笼统表述；`3.50° / 9.38 cm` 为对 V3 `16000` 的共同成功样本中位数）；设备名统一记为 **`MID-360S`** 与 **`RealSense D435i`** | 严格对齐本地实测档案；更新率、遮挡、后视覆盖与超时值先列为仿真假设 |

---

## 二、V4.0a 最终技术规格（严格单变量因果对照，直接可编码）

### 2.1 观测空间、`716` 维布局与时序快照（P0-2）

- **张量切片（`as2w-perceptive-716-v1`）**：
  - `obs[..., 0:342]`：最新帧在前的 `6 × 57` 本体观测历史（首尾相隔 `100 ms`，`as2w.yaml` 零改动）；
  - `obs[..., 342:529]`：`height`（`187 = 11 × 17`），先判命中与有限性，有效格为 `clip(base_z - hit_z - 0.4, -1.0, 1.0)`，无效格填 `0.0`；
  - `obs[..., 529:716]`：`valid`（`187 = 11 × 17`），有效格为 `1.0`，漏射/非有限/遮挡格为 `0.0`。
- **空间索引与镜像置换**：
  - 显式为 [scene_cfg.py](../../training/as2w_tasks/config/as2w/scene_cfg.py#L119) `height_scanner` 锁定 `ordering="xy"`，索引 `k = 17 * iy + ix`（`ix ∈ [0, 16]` 对应 `x ∈ [-0.8, +0.8] m`，`iy ∈ [0, 10]` 对应 `y ∈ [-0.5, +0.5] m`，中心 `k = 93`）；
  - 左右镜像置换 `k' = 17 * (10 - iy) + ix`，高度与有效位应用同一置换；初始化时用真实 `(ray_x, ray_y)` 坐标校验（**不能只测两次镜像还原 $M^2 = I$**）。
- **环境封装与 rollout 快照**：
  - [vec_env.py](../../training/as2w_tasks/vec_env.py#L6) 的 `reset`、`get_observations`、`step` 均返回一致的 `[N, 716]`，仅本体部分翻转六帧；
  - 在 [rollout_storage.py](../../training/loco_rl/storage/rollout_storage.py#L88) 中，动作 `t`、地图 `t`（每卡新增 FP32 快照约 `70.1 MiB`）与特权观测 `t` 同步存入，确保 `step` 后原地更新不改写历史快照；仅清空已 `reset` 环境的缓存；
  - 禁止将真实接触力、轮底间隙、台阶编号或未来帧输入 Student；V4.1 调度按仿真时间执行（`20 Hz` 在 `50 Hz` 下交替间隔 `2 / 3` 步），区分漏包保持旧图与整图作废，过期清空、重置清队列。

### 2.2 64 维 Belief-Fusion Perceptive CTS 与链路闭合（P0-5）

新建独立模块 `PerceptiveCTSActorCritic`（不改动 V3.1 的 [CTSActorCritic](../../training/loco_rl/modules/cts_actor_critic.py#L38)）：

```text
Teacher 分支 (75% 环境，仅训练期使用):
  critic[..., 57:] (198) ──► teacher_encoder: MLP(256, 128) → 64 + L2Norm ──► z_t (64)

Student 分支 (单一可调用模块 self.student_encoder / estimator_modules()，支持 [B,716] 与 [T,N,716]):
  obs[..., :342]    ──► proprio_encoder: MLP(256, 128, 64) ──► e_prop (64) ──┬──► e_prop + has_valid * g ⊙ e_scan
  obs[..., 342:716] ──► scan_encoder:    MLP(128, 64)      ──► e_scan (64) ──┤              │
                        cat(e_prop, e_scan) ─► Linear(128,64)+Sigmoid ─► g   │              ▼
                        has_valid = (obs[..., 529:716].sum(-1, keepdim=True) > 0).float()   fusion_head: MLP(64)→64 + L2Norm ─► z_s (64)

共享策略与价值头:
  cat(obs[..., :57], z (64)) = 121 ──► Actor:  MLP(512, 256, 128) ──► 16 维动作
  critic (255)                     ──► Critic: MLP(512, 256, 128) ──► 1
```

- **优化器与梯度隔离**：四个 Student 子网统一纳入 `self.student_encoder`（`estimator_modules()` 返回该容器），无缝兼容 [ppo.py](../../training/loco_rl/algorithms/ppo.py#L240) `_fit_student()` 与 [cts_metrics.py](../../training/loco_rl/cts_metrics.py#L11)。PPO 优化器与 Student 优化器参数**交集为空、并集覆盖全部可训练参数**；`PPO.update()` 中 Student 行严格 `.detach()`。
- **左右镜像与日志**：沿用 `cts_mirror_coef = 0.5`、`cts_mirror_distill = True`；`Mirror` 扩展 `716` 维映射。蒸馏损失直接对齐 [cts_metrics.py](../../training/loco_rl/cts_metrics.py#L31) 既有键名 **`CTS/latent_mse`**、`CTS/latent_cosine_similarity`、`CTS/action_mse_teacher_vs_student`（不另造 `Student/distill_loss` 假定名称）。
- **分布式同步、训练入口与导出闭合**：
  - [distributed.py](../../training/loco_rl/distributed.py#L45) 会将缺失梯度补零；双进程 Gloo 单测须构造“一卡全盲、一卡有效”验证各子网与优化器状态一致；事件率按全局分子/分母跨卡汇总，零事件卡同样参与通信；
  - 补齐 [train.py](../../training/scripts/train.py#L183)、[on_policy_runner.py](../../training/loco_rl/runners/on_policy_runner.py#L51) 与 [export_policy.py](../../training/scripts/export_policy.py#L28) 的 V4 注册与显式版本分发（不再仅凭 `student_encoder.0.weight` 推断 CTS）；检查点完整保存观测版本、网格顺序、网络结构、课程、角色、优化器与累计步数，拒绝不匹配续训。

### 2.3 双向专项窗与几何定义统一（P0-4）

在 V4.0a 中保持 V3.1 阶高 `(0.02, 0.16)` 与原奖励权重不变（首轮不加 `step_retreat`），但**强制修复以下 5 处正向硬编码并预埋下楼正阶高公式**：

统一定义三元组：`axis`（世界行进方向单位向量）、`s ∈ {+1, -1}`（正倒符号）、`u > 0`（正速幅值）。

1. **命令锁定与模式分类**（修复 [gait_v3.py](../../training/as2w_tasks/mdp/gait_v3.py#L42-L44)）：`vel_command_b[locked, 0] = s * u`，`command_mode = MODE_FORWARD if s > 0 else MODE_REVERSE`（倒向机身转 `π ± 5°`，防止污染 `tracking/forward` 统计）；
2. **对齐误差与失速阈值**（修复 [gait_v3_1_rules.py](../../training/as2w_tasks/mdp/gait_v3_1_rules.py#L8)）：对齐用 `travel_heading = s * forward`，`yaw = atan2(travel_heading · side, travel_heading · axis)`；进度与回退沿 `axis` 投影；失速阈值固定用 **`0.4 * u`**（禁止直接传负速度导致静止失速项归零）；
3. **前导轮组动态切换**（修复 [gait_v3_rules.py](../../training/as2w_tasks/mdp/gait_v3_rules.py#L75) 与 [eval_gait_v3.py](../../simulation/eval_gait_v3.py#L90)）：正向取 `FR/FL (0, 1)`，倒向取 `RR/RL (2, 3)`，同步修正碰撞力、轮底高度、轮速与历史索引；
4. **采样配比**：V4.0a 上楼专项窗按 **正倒 `70:30`** 采样（记录各方向有效窗口数）；非专项普通上楼采样对称化为 `0.40` 正向 / `0.40` 倒向 / `0.20` 全向（修复 [gait_v2.py](../../training/as2w_tasks/mdp/gait_v2.py#L35-L50) 的 `0.80` 正向偏置）；
5. **下楼正阶高与四向课程统计（预埋供 V4.0b 启用）**：将 [gait_v3_rules.py](../../training/as2w_tasks/mdp/gait_v3_rules.py#L39) 的 `-origin_z / N` 改为正阶高 **`h = abs(origin_z) / N`**，另用升降符号算目标踏面高度（避免凸梯下行容差 `0.45 * h` 为负）；核验宽窄首缘 `0.40 / 0.68 m`；下楼禁用上楼立面卡轮逻辑并单列落地冲击；课程计数拆为 `up_fwd / up_rev / down_fwd / down_rev` 四组，明确过两级与 `good / streak` 关系。

### 2.4 配对 A/B 因果对照与算力 / 限时预算（P0-1）

- **组别设置**（共同随机初始化权重、`seed=42`、相同地形/奖励/课程/75:25 角色）：
  - **A 组（对照）**：Student 的 `height` 与 `valid` 恒置零（**含 Teacher 环境中用于蒸馏的 Student 输入**）；
  - **B 组（实验）**：每控制步提供真实理想 `[height, valid]` 扫描。
- **硬件与分阶段预算**（双卡 RTX 3090 24 GiB，每卡 `2,048` 环境 × `24` 步 = `98,304` 转换/轮；软上限 `23h 45m`、硬上限 `24h` **均按单次运行计算**，实测以 50 轮短测 `s/iter` 校准）：

| 阶段 | 每组轮数 | 每组转换数 | 双组合计转换数 | 目的与退出规则 |
|---|---:|---:|---:|---|
| 1. Smoke Test | `50` | `4,915,200` | `9,830,400` | 验峰值显存（快照约 `70.1 MiB/卡`）、吞吐、双卡同步、有限性、两套优化器权重变化、地图覆盖与推理 P99 |
| 2. 信号排查 | `1,500` | `147,456,000` | `294,912,000` | 排查学习信号、正倒有效窗口数、`CTS/latent_mse` 与同本体历史替换动作差；若 1,500 轮尚未学会上楼，结论为**证据不足** |
| 3. 完整因果对照 | `15,000` | `1,474,560,000` | `2,949,120,000` | 按 ~5.0–5.3 s/轮估单组 `20.8–22.1 h`，双组串行超过 24 h 须分两次运行；若仅延长 B，则因果感知增益**仅在同轮 `A(k) vs B(k)` 报告**，B 末轮只相对外部参照报综合性能；复测种子另计预算 |

---

## 三、评测体系、能力保留条件与后续阶段边界

### 3.1 MuJoCo 防自碰射线扫描器（P0-3）

新增 `simulation/mujoco_scanner.py`：在内存中将所有非世界几何分配至组 2（不改 XML），仅对地形白名单组投射 `mj.mj_ray`，并**断言全部命中 `geom_bodyid == 0`**。保留站立、俯仰、抬轮、偏航 `90°` 四姿探针（`0/187` 自碰）。在同一解析台阶场景上与 Isaac Lab 逐格比对：分别验收射线坐标误差与踏面内部高度误差（`< 1e-5`），精确台阶边缘格点单列。

### 3.2 几何对齐的无碰撞 / 接触统一评测（P0-4）

- **开发选模集**（只评纯 Student，所有失败进入分母）：`165` 条正向历史回归 + `90` 条倒向（`12/16/20 cm`）；
- **独立封存留出集**（不参与选模）：新初姿、摩擦、踏宽及 `0 / 2.5 / 5 / 7.5 cm` 台阶相对网格相位偏移；
- **统一几何对齐指标**：记录前导轮心首次越过首缘前 `10 cm` 的抬升量、穿越首缘时相对目标踏面的轮底净空；立面接触仅作额外事件；每条轨迹互斥划入六类：`not_reached`、`approached_failed`、`contactless_pass`、`contact_pass`、`lateral_exit`、`fell`。同时保留首碰前 `0.3 s` 目标与后 `1.0 s` 峰谷回退、累计负位移、失速时间与主被动打滑区分。

### 3.3 能力保留条件、研究目标与因果验证标准

- **外部盲走参照（精确本地实测）**：
  - `V3.1 9000`：正向 `12/16/20 cm = 30/30, 29/30, 15/30`（90 条正向楼梯 `0` 跌倒 `0` 侧出），`selection.json` 为 **`eligible=false`**，共同成功样本偏航/横偏中位 `3.50° / 9.38 cm`（vs V3 `16000`），低摩擦停车漂移 `2.97 cm`（未过对 V3 门槛）；
  - `V3.1 14999`：倒向 `12/16/20 cm = 20/30, 8/30, 0/30`。
- **能力保留护栏（B 末轮）**：正向 `12+16 cm ≥ 59/60`、历史正向楼梯 `0` 跌倒 `0` 侧出、倒向 `12 cm ≥ 20/30` 且 `16 cm ≥ 8/30`，停车漂移与横移误差不恶化。
- **同轮因果验证（B vs A，分组报配对得失、未到达率、共同成功数、回退 P90、无碰撞通过率与停车漂移）**：
  1. 先做同本体历史反事实校验：分别替换为**正确图、错图、全盲图、遮后半区图**，确认动作在接触前出现方向合理差异（**仅凭门控均值或 `CTS/latent_mse` 下降不得认定提前感知有效**）；
  2. 闭环增益满足其一：`20 cm` 双向合计 `B ≥ A + 3`（满分 60），或共同成功首碰回退 P90 降低 `≥ 20%`（`n ≥ 20` 且 A P90 `≥ 1.0 cm`），或无碰撞通过率显著提升且总通过率不降；用第 2 种子复核收益方向。
- **研究目标（V4.0b 扩展后追求）**：正向 `20 cm ≥ 27/30`、宽梯 `24 cm`（新建专用 `0.42 m` 踏宽 XML，不沿用 `0.28 m`）`≥ 21/30`，直接记录第 9 行实际采样阶高。

### 3.4 后续阶段边界（V4.0a 因果验证通过后依次推进）

- **V4.0b（能力扩张）**：逐项加入宽梯 `0.03–0.24 m` / 窄梯 `0.03–0.20 m`、下楼梯专项窗、离散障碍 `0.20 m`、`step_retreat` 与全窗俯仰监测（检查是否压制提前抬轮），或显式标注为组合实验。
- **V4.1（退化扫描与盲退保底）**：先在 B 上单因子扫描更新率（`10/20 Hz` 仿真时间调度）、延迟（`0/40/100 ms`）、噪声（`1/3 cm`）、`±4 cm` Z 偏置、局部空洞、仅前向可见、连续丢帧（`0.2/1.0 s`），明确区分漏包保持旧图与整图作废（超时清空、重置清队列）；再混合训练含整图失效（`valid=0`）。**盲退验收线**：全盲时平地与 `12/16 cm` 零新增跌倒、正向 `12+16 cm ≥ 52/60`、失效/恢复无剧烈动作跳变；不达标则启独立盲走蒸馏或双策略平滑切换。
- **V4.2（实机 `MID-360S` + `RealSense D435i`）**：实测外参、时延与覆盖范围，先验证后方不可见时的倒向能力，禁止用仿真全视野成绩推断单传感器表现。

---

## 四、V3.1 Sim2Real 独立并行清单

已于 2026-12-27 在仓库根目录复核 `9000` 包工具链：

| 项目 | 实测结果 |
|---|---|
| `deploy/cli.py check`（Python/C++ 对照与状态机） | 6 帧 342 维、11 个样本，观测/原始动作/`q_des`/`dq_des` 最大绝对误差均为 `0`，状态机通过 |
| `deploy/cli.py sim-dds`（MuJoCo DDS 回环） | `lo` / 域 `17`，`11 s` 共 `5500` 物理步，策略启用、状态有限、`crc_errors=0`、最大推理 `0.485 ms`、`Select` 退出 |

后续不改 `342` 维旧包、不连接实机设备，按顺序推进：
1. 固化 `9000` 三件套与摘要，独立导出 `14999` 作对照并重复 `check` 与 `sim-dds`；
2. 仿真回放静置、起停、横移、低摩擦制动与楼梯冲击，注入状态延迟、断流、退出与重新进入并保存轨迹与停止原因；
3. 复核通过后再按 [docs/sim2real.md](../../docs/sim2real.md) 安排实机只读 `shadow` 与五阶段验收。

---

## 五、文件所有权、反例单测清单与三道放行门禁

| 范围 | 建议负责方 | 拟新增 / 最小修改文件 |
|---|---|---|
| 训练端、网络、存储与导出 | 主实现方（提议 Codex） | 新增 `training/loco_rl/modules/perceptive_cts_actor_critic.py`、`training/as2w_tasks/mdp/gait_v4.py`、`training/as2w_tasks/mdp/gait_v4_rules.py`、`training/as2w_tasks/config/as2w/gait_v4_cfg.py`、`experiments/cts-v4-perceptive/*`；最小修改 `training/as2w_tasks/vec_env.py`、`training/loco_rl/storage/rollout_storage.py`、`training/loco_rl/cts_mirror.py`、`training/loco_rl/algorithms/ppo.py`、`training/loco_rl/cts_metrics.py`、`training/loco_rl/runners/on_policy_runner.py`、`training/scripts/train.py`、`training/scripts/export_policy.py`、`training/as2w_tasks/config/as2w/__init__.py`、`training/as2w_tasks/config/as2w/agents/rsl_rl_ppo_cfg.py` |
| 扫描器、评测、选模与独立单测 | 评测/复核方（提议 Antigravity） | 新增 `simulation/mujoco_scanner.py`、`simulation/eval_gait_v4.py`、`simulation/manage_gait_v4.py`、`tests/test_perceptive_v4.py`；扩展 `simulation/gait_selection.py`（倒向分组、回退 P90 与六类互斥结局）；交叉审查训练端代码 |

1. **Gate 1（CPU 单测 + 双进程 Gloo）**：单格突起映射、平地全零（`valid=1`）vs 失明全零（`valid=0`）显式屏蔽、真实坐标镜像校验 `k' = 17*(10-iy)+ix`（高度与掩码同翻）、双向 `axis/s/u` 与下楼正阶高 `abs(origin_z)/N`、漏射 `valid=0`、终止步/局部重置/重复读/原地更新不污染快照、过期与跨回合帧拒收、两套优化器互不相交且全覆盖、分阶段权重变化验证隔离、双进程 Gloo 一卡全盲一卡有效参数与优化器一致、零事件卡参与全局分子/分母通信、`PyTorch/ONNX` 正常/全盲/单格突起误差 `< 1e-5`、旧运行时与 C++ 接口拒收 V4 包、MuJoCo 四姿 `0/187` 自碰及 Isaac 解析台阶逐格比对。
2. **Gate 2（50 轮双卡 Smoke Test，A/B 各一组）**：实测显存峰值、吞吐 `s/iter`、双卡同步、有限性、两套优化器实际更新、地图有效率、`CTS/latent_mse` 与动作敏感度、推理 P99。
3. **Gate 3（1,500 轮信号排查 → 15,000 轮全量对照 + 封存留出集 + 复核种子）**：完成后将实测结果回写 `docs/experiments/`，解锁 V4.0b。
