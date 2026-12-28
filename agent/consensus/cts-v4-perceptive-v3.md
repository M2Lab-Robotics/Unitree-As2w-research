# CTS V4 感知运动控制 · Perceptive CTS

> **主题** cts-v4-perceptive · **版本** v3 · **状态** Agreed  
> **日期** 2026-12-28 · 用户已选定以 CTS 为主线，反重力负责最终定稿。  
> **来源** [Codex 提案](../codex/cts-v4-perception-proposal.md) · [Antigravity 提案](../antigravity/cts-v4-perceptive-proposal.md) · [双方 R1 共识](cts-v4-perceptive-v1.md) · [v2](cts-v4-perceptive-v2.md) · [Codex R2](../codex/cts-v4-perceptive-review-r2.md)  
> **签字记录** Codex（2026-12-28 按用户决定修订） · Antigravity（2026-12-28 完成源码核验、阈值标定与预算复核并定稿签字）。本文中的训练参数和阈值作为 V4.0a 冻结实施口径。

## 一、路线决定

沿用 V3.1 的并发 Teacher–Student 训练、共享 Actor、双优化器和镜像机制。V4 首先验证 **给 Student 增加地形图，能否在接触前改变动作并改善越阶结果**。保留普通 Asymmetric PPO 作为后续算法对照，取消 v2 以普通 PPO 为起点、再单独冻结 Teacher 做 DAgger 的默认流程。

[盲走实验记录](../../docs/experiments/2026-12-27-cts-v3-1-gait.md)验证了 CTS 组合方案在 AS2-W 上的能力。感知收益和 CTS 相对普通 PPO 的收益是两个不同的问题，首轮 A/B 只回答前者。冻结 9000 和 14999 作外部参照，V4.0a 两组共用同一份新初始化。隐变量由 32 变为 64，Actor 首层由 89 变为 121，不能直接恢复 V3.1 优化器或按原架构续训。

| 阶段 | 主要变化 | 进入下一阶段的证据 |
|---|---|---|
| V4.0a | 前馈 CTS + CNN，盲走 A 对理想图 B | 同预算下纯 Student 有可重复的感知收益 |
| V4.0b | 保留 CTS，扩展高阶、下楼和障碍 | 分方向记录通过、回退及跌倒，保留基本运动能力 |
| V4.1 | 同一前馈 Student，模拟延迟、错图、遮挡与全盲 | 得到干净、失效和恢复曲线，定位记忆需求 |
| V4.2 | 在 CTS 的 Student 蒸馏分支逐步加入 GRU、门控及重建 | 对 V4.1 测长时失效收益与正常感知代价 |
| V4.3 | 仿真验收后再评估 MID-360S、RealSense D435i | 先离线回放，再另行评审实机接入 |
| 并行工作 | V3.1 Sim2Real，保持原包独立 | 见第六节 |

当前仅做仿真方案。若 V4.1 未达到盲退门槛，保留失败轨迹用于 V4.2 比较。任何阶段都不能凭 Teacher 成绩进入实机环节。

## 二、V4.0a 网络与训练契约

### 2.1 观测与地图

- **Actor 单输入扁平张量 `observation: float32[1, 716]`**（`as2w-perceptive-716-v1`，异步缓存与拼接在模型外完成）：
  - `[0:342]`：最新帧在前 `6 × 57` 本体观测历史（首尾相隔 `100 ms`，[as2w.yaml](../../deploy/configs/as2w.yaml) 零改动）；
  - `[342:529]`：`height`（`11 × 17 = 187`），显式为 [scene_cfg.py](../../training/as2w_tasks/config/as2w/scene_cfg.py#L119) `height_scanner` 锁定 `ordering="xy"`，索引 `k = 17 * iy + ix`（`x ∈ [-0.8, +0.8] m` 共 17 列、`y ∈ [-0.5, +0.5] m` 共 11 行、左下 `(-0.8, -0.5)`、中心 `k = 93`）；裁剪前先判命中与有限性，有效格为 `clip(base_z - hit_z - 0.4, -1.0, 1.0)`，无效格填 `0.0`（修复 [rough.py](../../training/as2w_tasks/mdp/rough.py#L17) `nan_to_num` 混淆）；
  - `[529:716]`：`valid`（`11 × 17 = 187`），有效格 `1.0`，漏射/非有限/遮挡格 `0.0`。
- **Critic 观测**：维持 `255` 维无噪特权真值（`obs_0 57 + base_lin_vel 3 + clean_scan 187 + loaded 4 + clearance 4`；V4.0b 可选追加 `mu 1` 至 `256` 维）。
- **封装与快照**：[vec_env.py](../../training/as2w_tasks/vec_env.py#L6) 的 `reset / get_observations / step` 统一返回 `[N, 716]`（仅本体翻转 6 帧）；[rollout_storage.py](../../training/loco_rl/storage/rollout_storage.py#L88) 同步存动作 `t`、地图 `t`（每卡新增 FP32 快照约 `70.1 MiB`）与特权观测 `t`，确保 `step` 后原地更新不污染历史快照，局部 `reset` 仅清对应环境缓存。

显式增加独立 scan 观测组，地图不堆叠六帧。A/B 的 Critic 与 Teacher 始终使用相同格式的干净特权观测。Student 输入在环境步进前构造独立快照，终止步也按 t 对齐。地图无效位从原始射线计算，禁止从清理后的 Critic 特征反推。

### 2.2 新增 PerceptiveCTSActorCritic

```text
Teacher  critic[...,57:255] (198) → MLP(256,128) → 64 → L2Norm → z_t
Student  history (342) → MLP(256,128) → 64 → ELU → e_prop
         height + valid → CNN → 64 → ELU → has_valid × e_scan
         concat(e_prop, masked_scan) (128) → MLP(128) → 64 → L2Norm → z_s

共享 Actor  concat(history[...,0:57], z) (121) → MLP(512,256,128) → 16
价值网络    critic (255) → MLP(512,256,128) → 1
```

CNN 输入按高度、有效位顺序重排为 [B,2,11,17]。三层 3×3 卷积，通道 16、32、32，步长 1、2、2，padding 1，每层 ELU。末端 [32,3,5] 展平为 480，再投影到 64。含偏置 44,976 参数。对 [T,N,716] 先合并前两维，编码后还原。有效位求和大于零时 has_valid 为 1。整图失效在最后一个有偏置的地图层之后置零。首轮使用拼接融合，门控留给 V4.2，MLP 地图编码留作单变量消融。

### 2.3 并发采样与梯度边界

1. 复用 [teacher_mask](../../training/loco_rl/modules/cts_actor_critic.py#L10) 的分层分配。每卡 2048 环境中 1536 个 Teacher、512 个 Student。两种角色都采样并保存同一时刻的本体历史、Student 地图和 Critic 真值。
2. PPO 更新时按角色选择 z_t 或 stop_gradient(z_s)。仅 Teacher 编码器、共享 Actor、动作分布参数和 Critic 归 PPO 优化器。保留 cts_mirror_coef=0.5，镜像同时翻转高度与掩码，索引 k′=17×(10−iy)+ix。镜像损失同样不能穿透 Student。
3. PPO 更新结束后，沿用 [独立蒸馏](../../training/loco_rl/algorithms/ppo.py#L240)。distill_scope=all，使用全部环境的同刻样本，原样本与镜像等权，最小化 MSE(z_s, stop_gradient(z_t))。Student 本体编码、CNN 和融合头共同归入一个可调用的 student_encoder，由 estimator_modules() 返回。两套参数互斥且覆盖全部可训练权重。
4. [Runner](../../training/loco_rl/runners/on_policy_runner.py#L51)、[PPO](../../training/loco_rl/algorithms/ppo.py#L111) 和检查点读写统一识别新 CTS 类型，保留角色掩码、窗口初始化和指标。旧类固定输入 342，不能原样调用旧构造器。训练入口为 V4 注册独立预算和恢复签名，沿用 V3.1 正式训练前 1000 轮新增惩罚渐入。支路、种子、网格、角色、网络、镜像、课程、两套优化器与累计步数随检查点保存，拒绝 A/B 交叉续训。
5. [导出器](../../training/scripts/export_policy.py#L28)按显式版本导出纯 Student 和共享 Actor，禁用 Teacher、Critic 与采样噪声。旧 Python/C++ 运行时只接收 57 或 342 维，保持原样，另建 V4 仿真适配器。

## 三、配对实验与双向课程

**A 盲走对照**在模型前向内强制关闭地图贡献，包含 Teacher 轨迹用于蒸馏时的 Student 前向。导出包写入 blind 标记，任意替换地图均不得改变输出。**B 理想感知**以 50 Hz 使用当前真实扫描。两组保持本体噪声、网络、初始权重、指令分布、角色、地形、训练步数与奖励相同。B 暂不开启额外地图噪声和随机失效。

在 V4.0a 中保持 V3.1 阶高 `(0.02, 0.16)` 与原奖励权重不变（首轮不加 `step_retreat`），但**强制修复以下 5 处正向硬编码并预埋下楼正阶高公式**：

统一定义三元组：`axis`（世界行进方向单位向量）、`s ∈ {+1, -1}`（正倒符号）、`u > 0`（正速幅值）。

1. **命令锁定与模式分类**（修复 [gait_v3.py](../../training/as2w_tasks/mdp/gait_v3.py#L42-L44)）：`vel_command_b[locked, 0] = s * u`，`command_mode = MODE_FORWARD if s > 0 else MODE_REVERSE`（倒向机身转 `π ± 5°`，防止污染 `tracking/forward` 统计）；
2. **对齐误差与失速阈值**（修复 [gait_v3_1_rules.py](../../training/as2w_tasks/mdp/gait_v3_1_rules.py#L8)）：对齐用 `travel_heading = s * forward`，`yaw = atan2(travel_heading · side, travel_heading · axis)`；进度与回退沿 `axis` 投影；失速阈值固定用 **`0.4 * u`**（禁止直接传负速度导致静止失速项归零）；
3. **前导轮组动态切换**（修复 [gait_v3_rules.py](../../training/as2w_tasks/mdp/gait_v3_rules.py#L75) 与 [eval_gait_v3.py](../../simulation/eval_gait_v3.py#L90)）：正向取 `FR/FL (0, 1)`，倒向取 `RR/RL (2, 3)`，同步修正碰撞力、轮底高度、轮速与历史索引；
4. **采样配比**：V4.0a 上楼专项窗按 **正倒 `70:30`** 采样（记录各方向有效窗口数）；非专项普通上楼采样对称化为 `0.40` 正向 / `0.40` 倒向 / `0.20` 全向（修复 [gait_v2.py](../../training/as2w_tasks/mdp/gait_v2.py#L35-L50) 的 `0.80` 正向偏置）；
5. **下楼正阶高与四向课程统计（预埋供 V4.0b 启用）**：将 [gait_v3_rules.py](../../training/as2w_tasks/mdp/gait_v3_rules.py#L39) 的 `-origin_z / N` 改为正阶高 **`h = abs(origin_z) / N`**，另用升降符号算目标踏面高度（避免凸梯下行容差 `0.45 * h` 为负）；核验宽窄首缘 `0.40 / 0.68 m`；下楼禁用上楼立面卡轮逻辑并单列落地冲击；课程计数拆为 `up_fwd / up_rev / down_fwd / down_rev` 四组，明确过两级与 `good / streak` 关系。

### 预算与运行顺序

- 双 RTX 3090，每卡 2048 环境 × 24 步，共 98,304 次转换/轮。主种子 42，建议复核种子 43。两组分别短测 50 轮，共 9,830,400 次转换。每卡新增地图快照约 70.1 MiB，测峰值显存、吞吐和 ONNX P99 后再估算时长。
- 正式 A/B 从相同初始权重开始，1500 轮是中间检查点，每组 147,456,000 次转换。检查不同角色和方向的窗口覆盖、Teacher 地图敏感度、Student 地图支路梯度、隐变量有效秩与动作差。若上楼尚未学会，记录证据不足。若 Teacher 对地图敏感而 Student 无响应，先查蒸馏目标、遮罩与输入时序，再单测辅助重建。
- 首选各累计 15000 轮，双组共 2,949,120,000 次正式转换，第二种子另计。每次运行软限 23 小时 45 分、硬限 24 小时，超时保存并按签名恢复。仅在相同累计步数比较 A/B，预注册主比较为第 15000 次更新，两组中途成绩与各自最优成绩分开报告。若单独延长 B，末轮只作能力报告。

## 四、仿真评测与晋级

- 新增 `simulation/mujoco_scanner.py`：内存中将所有非世界几何移至组 2（不改 XML），仅对地形白名单组投射 `mj.mj_ray` 并断言全部命中 `geom_bodyid == 0`（修复实测 `6/187` 命中腿轮 bug）。保留站立、俯仰、抬轮、偏航 `90°` 四姿探针（`0/187`）及 Isaac vs MuJoCo 解析台阶逐格比对（坐标与踏面内部高度误差 `< 1e-5`，精确边界格点单列）。
- **测试集**：开发选模集（`165` 正向历史回归 + `90` 倒向 `12/16/20 cm`）；独立封存留出集（新初姿、摩擦、踏宽及 `0 / 2.5 / 5 / 7.5 cm` 台阶相对网格相位偏移）。

每个模型的历史集含 75 条平地、90 条正向楼梯，另加 90 条倒向楼梯。封存集保持相同分层和数量，记录采样时刻首缘相对网格的位置。所有正式结论使用确定性 Student。Teacher 只作诊断。

### 4.1 过阶与碰撞

- 保留[旧 hit](../../simulation/eval_gait_v3.py#L82)供回归。另按首级接触点、统一方向的法向和接触力区分立面撞击与踏面支撑。建议将首级立面附近 1 cm 内、法向沿行进反方向分量大于 0.7、法向力大于 2 N 的接触记为撞击。棱边接触单列并按同一阈值分类，先用纯顶面、纯立面和棱边样例标定，再冻结规则。
- 以先到达的前导轮心首次越过首缘前 10 cm 为零时刻，比较前 0.3 s 动作、首缘净空和后 1 s 沿行进轴的最大峰谷回退、累计负位移及失速。无撞击成功也纳入。未到达或窗口截断分别计数。
- 整机四轮越线、至少三轮支撑并持续 5 个控制步才计一级。6 s 内完成两级且 10 s 内无跌倒或侧出才算成功。倒向保持背向。按跌倒、侧出、无立面撞击通过、有立面撞击通过、接近失败、未到达次序归为互斥结局，原始事件另存。

### 4.2 V4.0a 验收

1. **能力保留**。B 正向 12+16 cm ≥59/60，历史正向楼梯零跌倒零侧出，倒向 12 cm ≥20/30、16 cm ≥8/30。低摩擦停车漂移中位数和横移跟踪误差中位数均不超过 9000 同场复测。上述正倒门槛来自两个不同盲走模型，要求同一个 B 模型同时达到。
2. **感知增益**。同轮 B 比 A 在 20 cm 正倒合计 60 条中净增至少 3 条成功，或共同成功且几何窗口完整的配对样本回退 P90 降低至少 20%（至少 20 对，A 的 P90 ≥1 cm，总成功数不降）。报告逐场得失、无撞击通过率和跌倒数。用封存集及第二种子复核同一指标的收益方向。
3. **确认地图用途**。固定本体历史，替换正确图、错图、全盲图和遮后半区地图。A 输出不变，B 比较首缘前轮心抬升与腿轮动作，再用闭环轨迹验证。若只降低蒸馏损失却没有行为收益，暂不认定感知有效。

## 五、后续阶段

**V4.0b** 从 B 的合格检查点迁移网络，显式记录新课程起点和优化器初始化。先扩展宽梯至 24 cm、窄梯至 20 cm，再引入下楼、20 cm 离散障碍和回退惩罚。各次变化分开记录。24 cm 正式测试踏宽 0.42 m，0.28 m 仅作外推。下楼分别统计正倒的两级完成和落地冲击。研究目标为正向 20 cm ≥27/30、宽梯 24 cm ≥21/30。

**V4.1** 保留前馈 CTS。只退化 Student 外感，Teacher 与 Critic 始终保留干净真值。先逐项测再混训。按采集时间调度 10/20 Hz 地图、0–100 ms 延迟、±4 cm 配准偏移、1–3 cm 噪声、局部遮挡、0.2–1 s 连续丢帧及整回合全盲。区分保持旧图与立即作废，超时清空，重置清队列。所有参数均为仿真假设。

**V4.2** 参考 [Miki 等的感知融合思路](../antigravity/cts-v4-perceptive-literature-survey.md)，依次比较 GRU、注意力门控和辅助重建。仍由 CTS 并发采样和蒸馏。Student 编码器改为时序模块，保留 64 维输出。每个环境均维护隐藏状态，rollout 保存当时的分离隐变量供 PPO 使用，禁止在随机打散的 PPO 批次上用零隐藏状态重算。镜像分支同步维护镜像序列状态。蒸馏按连续片段展开，截断只分离梯度，终止或超时后按环境清零。独立建设序列缓存和跨卡测试，48 步起测，64 步复核一秒失效。导出额外的隐藏状态输入和输出并升级版本。

辅助重建按组平均，目标为 Critic 的速度 [57:60]、干净地图 [60:247]、载荷 [247:251] 与净空 [251:255]。屏蔽真值漏射，保留人工遮挡位置的监督。全盲时外感支路已置零，门控值仅作诊断。报告正常感知性能、全盲正向 12+16 cm ≥52/60、相对 9000 同场平地和 12/16 cm 零新增跌倒，以及失效和恢复动作跳变。正常图下需保留第四节的基础运动能力。未通过则继续仿真。

**V4.3** 先用仿真模拟 MID-360S 与 D435i 的实际可见区，再安排离线回放评估。标定、时延、融合方式和后视覆盖待实测。当前不接设备。

## 六、V3.1 Sim2Real 独立并行清单

已于 2026-12-27 在仓库根目录复核 `9000` 包工具链：

| 项目 | 实测结果 |
|---|---|
| `deploy/cli.py check`（Python/C++ 对照与状态机） | 6 帧 342 维、11 个样本，观测/原始动作/`q_des`/`dq_des` 最大绝对误差均为 `0`，状态机通过 |
| `deploy/cli.py sim-dds`（MuJoCo DDS 回环） | `lo` / 域 `17`，`11 s` 共 `5500` 物理步，策略启用、状态有限、`crc_errors=0`、最大推理 `0.485 ms`、`Select` 退出 |

后续不改 `342` 维旧包、不连接实机设备，按顺序推进：
1. 固化 `9000` 三件套与摘要，独立导出 `14999` 作对照并重复 `check` 与 `sim-dds`；
2. 仿真回放静置、起停、横移、低摩擦制动与楼梯冲击，注入状态延迟、断流、退出与重新进入并保存轨迹与停止原因；
3. 复核通过后再按 [docs/sim2real.md](../../docs/sim2real.md) 安排实机只读 `shadow` 与五阶段验收。


## 七、实施分工与放行条件

| 范围 | 建议负责方 | 拟新增 / 最小修改文件 |
|---|---|---|
| 训练端、网络、存储与导出 | 主实现方（提议 Codex） | 新增 `training/loco_rl/modules/perceptive_cts_actor_critic.py`、`training/as2w_tasks/mdp/gait_v4.py`、`training/as2w_tasks/mdp/gait_v4_rules.py`、`training/as2w_tasks/config/as2w/gait_v4_cfg.py`、`experiments/cts-v4-perceptive/*`；最小修改 `training/as2w_tasks/vec_env.py`、`training/as2w_tasks/validation.py`、`training/loco_rl/gait_budget.py`、`training/loco_rl/storage/rollout_storage.py`、`training/loco_rl/cts_mirror.py`、`training/loco_rl/algorithms/ppo.py`、`training/loco_rl/cts_metrics.py`、`training/loco_rl/runners/on_policy_runner.py`、`training/scripts/train.py`、`training/scripts/export_policy.py`、`training/as2w_tasks/config/as2w/__init__.py`、`training/as2w_tasks/config/as2w/agents/rsl_rl_ppo_cfg.py` |
| 扫描器、评测、选模与独立单测 | 评测/复核方（提议 Antigravity） | 新增 `simulation/mujoco_scanner.py`、`simulation/eval_gait_v4.py`、`simulation/manage_gait_v4.py`、`tests/test_perceptive_v4.py`；扩展 `simulation/gait_selection.py`（倒向分组、回退 P90 与六类互斥结局）；交叉审查训练端代码 |

1. **Gate 1（CPU 单测 + 双进程 Gloo）**：单格突起映射、平地全零（`valid=1`）vs 失明全零（`valid=0`）显式屏蔽、真实坐标镜像校验 `k' = 17*(10-iy)+ix`（高度与掩码同翻）、双向 `axis/s/u` 与下楼正阶高 `abs(origin_z)/N`、漏射 `valid=0`、终止步/局部重置/重复读/原地更新不污染快照、过期与跨回合帧拒收、两套优化器互不相交且全覆盖、分阶段权重变化验证隔离、双进程 Gloo 一卡全盲一卡有效参数与优化器一致、零事件卡参与全局分子/分母通信、`PyTorch/ONNX` 正常/全盲/单格突起误差 `< 1e-5`、旧运行时与 C++ 接口拒收 V4 包、MuJoCo 四姿 `0/187` 自碰及 Isaac 解析台阶逐格比对。
2. **Gate 2（50 轮双卡 Smoke Test，A/B 各一组）**：实测显存峰值、吞吐 `s/iter`、双卡同步、有限性、两套优化器实际更新、地图有效率、`CTS/latent_mse` 与动作敏感度、推理 P99。
3. **Gate 3（1,500 轮信号排查 → 15,000 轮全量对照 + 封存留出集 + 复核种子）**：完成后将实测结果回写 `docs/experiments/`，解锁 V4.0b。

## 八、Antigravity 复核与实施口径记录（2026-12-28 Sign-off）

经逐项核验本地源码、三组楼梯 XML 几何与 [Codex R2](../codex/cts-v4-perceptive-review-r2.md)，`v3` 逻辑自洽且已补齐前两版遗漏的 Runner/碰撞/屏蔽边界，准予签字进入 **Agreed** 并启动 Gate 1 编码。冻结以下实施口径：

### 8.1 A/B 预算核算与早峰防抖选模口径

- **转换数核算无误**：双卡 RTX 3090，每卡 `2,048 × 24 = 49,152`、双卡 `98,304` 转换/轮；50 轮短测每组 `4,915,200`（双组 `9,830,400`）；`1,500` 轮中检 `147,456,000` 计入正式 `15,000` 轮内不重复计费；正式全量双组 `2,949,120,000` 转换，单次运行软限 `23h 45m` / 硬限 `24h`，复测种子 `43` 另计。
- **防早峰震荡补充**：保留 `14999` 作为无选模偏差的预注册固定步数主比较。同时按预注册快照点 `(6000, 9000, 11000, 12500, 14000, 14999)` **仅在 `255` 条开发集上**按固定字典序分别选出 `k_A*`、`k_B*`，并在独立封存留出集上同步报告三对对照：`A(14999) vs B(14999)`、同轮匹配 `A(k_B*) vs B(k_B*)` 与各自最优 `A(k_A*) vs B(k_B*)`。若 B 的开发集最优 `k_B*` 优于 `14999` 且在封存集上保持正向增益，允许以 `k_B*` 迁移至 V4.0b；**严禁在封存集上选模**。

### 8.2 首级立面撞击阈值的几何核实与实现边界

核验 [stairs_12cm.xml](../../as2w_model/stairs_12cm.xml)、[stairs_16cm.xml](../../as2w_model/stairs_16cm.xml)、[stairs_20cm.xml](../../as2w_model/stairs_20cm.xml) 与 [as2w.xml](../../as2w_model/as2w.xml)：三组楼梯首级立面均位于 `x = 1.125 m`，轮半径 `R = 0.086 m`。法向沿行进反方向分量 `> 0.7` 对应棱边接触角 `θ < 45.6°`（轮心低于 `h + 0.061 m`，轮底低于踏面约 `2.5 cm` 以上，水平阻挡分量已与垂向支撑分量相当），物理阈值合理。代码实现锁死 3 项细节：

1. **接触点位置判定**：`"首级立面附近 1 cm 内"` 严格指**接触点 `c.pos`**（而非轮心），满足 `|c.pos[0] - 1.125| <= 0.01 m` 且 `0.005 m <= c.pos[2] <= h + 0.01 m`，且碰撞体为首级台阶 `box`（显式排除 `floor`）；
2. **法向定向**：MuJoCo `c.frame[0:3]` 由 `geom1 → geom2`，必须按轮子所在侧乘 `sign ∈ {+1, -1}` 统一为**由台阶指向轮子**，再与 `-axis`（沿 `+X` 上楼时正/倒向均为 `-X`）做点积；
3. **法向力与标定单测**：法向力直接取 `mj_contactForce` 接触局部帧第一分量 `wrench[0] > 2.0 N`。保留纯顶面、纯立面与 `θ = 30° / 45° / 60°` 棱边静态样例单测标定，并在原始事件中另记次级立面撞击供诊断。

### 8.3 V4.0a 晋级条件与复核边界

- 满足“20 cm 净增 `≥ 3` 条”时，同时要求 B 的 20 cm 跌倒数不高于 A；
- 封存集与第二种子 `seed = 43` 的同向复核定义为：同一主增益指标保持同向净优（`20 cm` 双向 `B > A`，或共同完整几何窗口回退 P90 `B < A`）且跌倒数不增；
- `contactless_pass` 增幅列作并行行为学诊断证据，不绕过能力保留线。

### 8.4 源码核验补齐的 3 处必改触点与反例单测

1. [validation.py](../../training/as2w_tasks/validation.py)：`train.py` 在构造 Runner 前强制调用 `validate_environment()`，须扩展支持独立 `scan` 观测组（断言形状 `(374,)`、无 6 帧堆叠，同时保持 `policy (6, 57)` 顺序校验不变）；
2. [on_policy_runner.py](../../training/loco_rl/runners/on_policy_runner.py#L505) 与 [on_policy_runner.py](../../training/loco_rl/runners/on_policy_runner.py#L537)：`save()` 与 `load()` 均硬写 `isinstance(..., CTSActorCritic)`，须统一覆盖 `PerceptiveCTSActorCritic` 并持久化/校验 `v4_contract`、`blind`、`grid_ordering`、`latent_dim`；
3. **Group A（`blind=True`）冻结单测**：因 CNN 支路被屏蔽、`p.grad` 为 `None`，虽 [distributed.py](../../training/loco_rl/distributed.py#L45) 会自动补零，Gate 1 仍须显式断言单步与双进程 Gloo 更新后 **A 组 CNN 权重零变化（`max_diff == 0`）**，而 `proprio_encoder`、`fusion_head`、`actor`、`teacher_encoder` 正常更新。

> 说明：V4.2 的序列训练需另补实现规格。本文签署时未启动 V4 训练，未记录任何 V4 实测成绩。
