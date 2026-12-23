# AS2W 轮足机器人 CTS（Concurrent Teacher-Student）下一代 Baseline 设计方案

> **撰写方**：Antigravity  
> **日期**：2026-12-23  
> **目标仓库**：`Unitree-As2w-research`（Isaac Lab 2.2.1 + `loco_rl` + MuJoCo Sim2Sim + C++ 实机部署）  
> **硬件约束**：双卡 RTX 3090（24 GB × 2），默认目标规模 4096 环境（2048 envs/GPU）  
> **参考文献**：Wang et al., *CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion* ([arXiv:2405.10830](https://arxiv.org/pdf/2405.10830))

---

## 1. 背景与当前 HIMLoco 瓶颈分析

对照当前仓库实现（`training/loco_rl/modules/history_actor_critic.py`、`training/as2w_tasks/config/as2w/all_terrain_cfg.py`、`training/as2w_tasks/mdp/rough.py`），现有 `him-allterrain`（`RoughActorCritic`）在 AS2W 轮足全地形任务上存在三个结构性短板：

1. **纯盲走探索效率低**：Actor 始终无法利用 `height_scanner` 等特权信息。轮足机器人在平地上倾向于“锁腿滚轮子”，在台阶/障碍前缺乏有效探索信号来发现“滚轮 + 主动抬腿越阶”的协调策略。
2. **SwAV 自监督表征与轮足任务不匹配**：`RoughActorCritic` 通过 SwAV 对比学习从 `history(t)` 预测 `state(t+1)`，在“15% 静止 + 30% 平地 + 55% 复杂地形”的混合分布下容易出现表征塌缩或对轮地接触/打滑不敏感，且 `torch.no_grad()` 截断了 PPO 对编码器的引导。
3. **历史窗口与评测口径偏窄**：`6` 帧（50 Hz 下仅 `0.12 s`）难以覆盖轮足前轮触阶到后轮跟进及轮子打滑的动态过程；同时现有 `eval_allterrain.py` 采用 20 列 / 40 环境联合评测，对占比仅 4% 的窄楼梯存在覆盖不足问题，且缺乏真实越阶成功率、滑移与能耗等指标。

**核心选型结论**：在不开销过高的世界模型/视觉感知前提下，采用 **CTS（Concurrent Teacher-Student）** 作为下一代主 Baseline——单阶段同时训练 Teacher 与 Student，共享 Actor 与 Critic，计算开销与 HIMLoco 同量级，且保留后续面向轮足做“可推断特权信息 + 轮地接触/滑移状态估计 + 自适应师生调度”的完整科研延展空间。

---

## 2. 总体原则与双卡资源规划

1. **原版复现与改进严格解耦**：第一版（`cts-vanilla`）不修改现有奖励函数、不叠加辅助估计头、不改变 6 帧部署契约，先干净验证 CTS 相对 `him-allterrain` 的净收益；后续所有改进坚持单变量消融。
2. **公平对照口径**：统一按**累计仿真步数（`total_env_steps = iter × num_gpus × num_envs_per_gpu × 24`）**对比收敛速度与最终指标，现有高轮数 `him-allterrain` 权重作为性能参照上限。
3. **双卡 RTX 3090 资源分配（75% Teacher : 25% Student）**：
   严格按 CTS 原论文比例（6144 : 2048 = 75% : 25%）等比缩放到双卡 4096 环境（每卡 2048 envs）：

| 环境角色（按 `all_terrain.py` 地形列） | 比例 | Teacher（75%） | Student（25%） | 合计（双卡） | 单卡分配（2048） |
|---|---:|---:|---:|---:|---:|
| 静止站立（`standing`） | 15% | 462 | 154 | 616 | 231 T + 77 S |
| 平地运动（`flat_moving`） | 30% | 921 | 307 | 1228 | 461 T + 153 S（或 460/154） |
| 复杂地形（`complex`） | 55% | 1689 | 563 | 2252 | 844 T + 282 S（或 845/281） |
| **总计** | **100%** | **3072** | **1024** | **4096** | **1536 T + 512 S** |

> **显存预检预案**：历史双卡验收（`docs/experiments/2026-12-08-dual-gpu-ppo.md`）在平地 `AS2W-Flat-v0` 验证了 `2048 envs/GPU`。`AS2W-AllTerrain` 增加了复杂网格地形与 187 射线 `height_scanner`，须在 Phase 0（20–50 iter Smoke Test）确认 RTX 3090 24 GB 峰值显存；若显存紧张，按相同 75:25 比例回退至 `1536 envs/GPU`（3072 总环境）或 `1024 envs/GPU`（2048 总环境）。

---

## 3. 核心架构与算法设计（`CTSActorCritic`）

### 3.1 观测契约核实与输入拆分

经核查 `training/as2w_tasks/config/as2w/observations_cfg.py`、`rough_cfg.py`、`scene_cfg.py` 与 `mdp/rough.py`，现有 255 维 Critic 观测的精确切片如下：

| 切片范围 | 维度 | 内容 | 来源 |
|---|---:|---|---|
| `[0:57]` | 57 | 当前帧无噪声本体观测（`ang_vel`, `gravity`, `cmd`, `dof_pos`, `dof_vel`, `last_action`） | `ObservationsCfg.CriticCfg` |
| `[57:60]` | 3 | 真实机身线速度 `base_lin_vel` | `VelocityCriticCfg` |
| `[60:247]` | 187 | 局部高程扫描 `height_scanner`（`1.6×1.0 m`, 分辨率 `0.1 m` → `17×11`） | `rough.terrain_state` |
| `[247:251]` | 4 | 四轮触地状态 `loaded`（法向接触力 `> 1 N`） | `rough.terrain_state` |
| `[251:255]` | 4 | 四轮底面离地高度 `clearance` | `rough.terrain_state` |

- **Teacher Encoder 输入（默认 198 维纯特权）**：取 `critic_obs[:, 57:]`（去除与共享 Actor 重复的 57 维本体观测），使 Teacher Encoder 专注于压缩环境与特权状态。
- **可配置对照开关**：提供 `teacher_obs_mode: "privileged" | "full"`（198 维 vs 255 维），用于后续对照验证本体信息是否有助于解释高程图。
- **Student Encoder 输入（第一版 342 维）**：沿用现有 `6 × 57` 历史观测（`newest_to_oldest`），100% 兼容现有 ONNX/MuJoCo/C++ 推理契约。
- **独立 Critic 输入**：始终保留完整 **255 维**（后续实验即使裁减 Teacher 的高程图，Critic 仍保留完整特权信息以保证低方差价值估计）。

### 3.2 网络结构（纯前馈，原生兼容多卡 PPO 与无状态 ONNX）

```text
Teacher 分支 (75% envs)                       Student 分支 (25% envs)
┌─────────────────────────────┐               ┌─────────────────────────────┐
│ 纯特权观测 priv_t (198维)     │               │ 历史本体观测 obs_hist_t      │
│ vel(3)+scan(187)+cnt(4)+h(4)│               │ 6×57 = 342维 (Phase 1)       │
└──────────────┬──────────────┘               └──────────────┬──────────────┘
               ↓                                             ↓
    Teacher Encoder (MLP)                         Student Encoder (MLP)
        198 → 256 → 128 → 32                          342 → 256 → 128 → 32
               ↓                                             ↓
          z_T (32维)  ═════════ 同时间步 t→t 蒸馏 MSE ═════════► z_S (32维)
               │                  (detach z_T)               │
               └──────────────────────┬──────────────────────┘
                                      ↓
                       拼接当前帧本体 obs_t (57维)
                           输入: [obs_t, z] (89维)
                                      ↓
                     共享 Actor Backbone (MLP, ELU)
                         89 → 512 → 256 → 128 → 16
                                      ↓
                              16维动作 (12腿+4轮)

独立 Critic (MLP, ELU): 完整 critic_obs_t (255维) → 512 → 256 → 128 → 1
```

> **推理与部署导出**：`act_inference(obs)` 与 ONNX 导出**仅包含 `Student Encoder + 共享 Actor`**，输入 `[1, H×57]`、输出 `[1, 16]`，不导出 Teacher Encoder 与 Critic，无 RNN 隐状态依赖。

### 3.3 按地形列分层分配 `is_teacher_mask`

由于 `BalancedVelocityCommand` 依据 `env.scene.terrain.terrain_types`（列编号 `0..99`）划分静止/平地/复杂地形，每张 GPU 初始化 `is_teacher_mask`（形状 `[num_envs]`, `torch.bool`）时必须执行**列内分层分配**：
1. 遍历每个 `col ∈ [0, num_cols)`，取出落在该列的环境索引列表 `idx_col`。
2. 在 `idx_col` 内用固定种子打乱，并结合跨列全局累加计数器分配 `3/4` 为 Teacher、`1/4` 为 Student（采用 Bresenham/累积余数取整），确保：
   - 单个列内比例最接近 3:1；
   - 静止、平地、各复杂子地形内部均严格满足 75% : 25%；
   - 每张卡精确为 `1536 Teacher + 512 Student`（当 `num_envs = 2048`）。

### 3.4 关键算法机制：时间对齐、梯度隔离与分布式同步

1. **严格同时刻对齐（修复 `ppo.py:214` 的移位陷阱）**：
   - 现有 `PPO._fit_estimator()`（`training/loco_rl/algorithms/ppo.py:214`）将 `history[t]` 与 `privileged_observations[t+1]` 配对（服务于 HIMLoco 下一帧预测）。
   - CTS 蒸馏**严禁复用该移位逻辑**，必须严格配对同一时刻 `t` 的 `(observations[t], privileged_observations[t])`：
     $$\mathcal{L}_{\text{distill}} = \frac{1}{|B|} \sum_{i \in B} \left\| E_S(o_{t,i}^H) - \text{sg}\big(E_T(p_{t,i})\big) \right\|_2^2$$
2. **RolloutStorage 身份持久化**：
   - 在 `RolloutStorage` 中新增 `is_teacher` 布尔缓冲区 `[T, N, 1]`。
   - `mini_batch_generator()` 在打乱索引 `batch_idx` 时同步切出 `is_teacher_batch`，确保每个样本在 PPO 多轮 mini-batch 更新时走与采样时一致的分支（Teacher 走 `E_T`，Student 走 `E_S`）。
3. **PPO 与蒸馏的严格梯度隔离**：
   - **优化器分离**：
     - `self.optimizer`（`lr = 5e-4`, adaptive KL）：仅管理 `teacher_encoder + actor + std + critic` 参数，**明确排除 `student_encoder`（及后续辅助头）**。
     - `self.estimator_optimizer`（`lr = 1e-3`, fixed）：专门管理 `student_encoder`（及后续辅助头）参数。
   - **PPO 更新阶段**：
     - 对 `is_teacher_batch == True` 样本：`z = teacher_encoder(priv_batch)`（可导，PPO 梯度更新 `E_T` 和共享 `Actor`）。
     - 对 `is_teacher_batch == False` 样本：`with torch.no_grad(): z = student_encoder(obs_batch)`（`E_S` 冻结，PPO 梯度仅更新共享 `Actor` 与 `Critic`）。
     - 反向传播后调用 `average_gradients(self.policy_parameters)` 再裁剪并步进。
   - **蒸馏更新阶段**（在 PPO epochs 结束后执行，独立跑 `distill_epochs` / `num_mini_batches`）：
     - `with torch.no_grad(): z_t = teacher_encoder(priv_batch)`
     - `z_s = student_encoder(obs_batch)`
     - 计算同时间步 `MSE(z_s, z_t)`，反向传播后调用 `average_gradients(self.estimator)`（跨双卡同步 `student_encoder` 梯度），裁剪并更新 `estimator_optimizer`。
   - **样本范围开关**：支持 `distill_scope: "all" | "student_only"`。默认建议 `"all"`（利用全部 4096 环境的同时刻数据训练 `E_S`，效率为 `student_only` 的 4 倍，且能覆盖 Teacher 探索到的高难状态），同时可在 consensus 阶段与 Codex 核对原论文采样口径。
4. **防隐变量塌缩与决策差距监控**：
   - 首版 `cts-vanilla` 默认不做强制 unit-sphere L2 Normalize（避免 32 维逐元素 MSE 数值过小且掩盖尺度异常，同时保留 `latent_norm: "none" | "layernorm" | "l2"` 开关）。
   - 每次更新在 TensorBoard 中记录以下核心诊断量（经 `distributed.py` 跨卡聚合）：
     - `CTS/latent_std_teacher`、`CTS/latent_std_student`（各维度标准差均值，检测塌缩或尺度爆炸）
     - `CTS/latent_cosine_similarity`、`CTS/latent_mse`
     - `CTS/latent_effective_rank`（对 `[B, 32]` 中心化隐变量做 SVD，计算谱熵有效秩 $\exp(-\sum p_i \log p_i)$，直接监控表征维度利用率）
     - `CTS/action_mse_teacher_vs_student`（在同一批状态上分别运行 `E_T + Actor` 与 `E_S + Actor`，直接量化控制决策差距）
     - **分组性能曲线**：`Teacher/*` 与 `Student/*` 各自的复杂地形平均等级、速度跟踪率、摔倒率、回合长度（绝不混在一起汇报）。

---

## 4. 首版 `cts-vanilla` 起始配置与代码改动清单

### 4.1 `experiments/cts-vanilla/config.yaml` 起始配置

```yaml
task: AS2W-AllTerrain-CTS-v0
play_task: AS2W-AllTerrain-CTS-Play-v0
num_envs: 2048          # 每卡 2048，双卡总计 4096 (3072 Teacher + 1024 Student)
max_iterations: 6000
seed: 42
ppo:
  learning_rate: 0.0005
  entropy_coef: 0.005
```

算法与网络默认参数（写入 `AllTerrainCTSRunnerCfg`）：
- `policy.class_name = "CTSActorCritic"`
- `teacher_ratio = 0.75`，`teacher_obs_mode = "privileged"`（198 维），`history_frames = 6`，`latent_dim = 32`，`latent_norm = "none"`
- `teacher_encoder_hidden_dims = [256, 128]`，`student_encoder_hidden_dims = [256, 128]`
- `actor_hidden_dims = [512, 256, 128]`，`critic_hidden_dims = [512, 256, 128]`，`activation = "elu"`
- `estimator_lr = 1e-3`，`distill_scope = "all"`，`num_steps_per_env = 24`，`num_learning_epochs = 5`，`num_mini_batches = 4`，`desired_kl = 0.01`，`save_interval = 100`
- 奖励函数、地形分布（15% 静止 / 30% 平地 / 55% 复杂）、课程机制与 `him-allterrain` 保持完全一致，从零训练。

### 4.2 最小侵入代码清单

| 文件 | 变更类型 | 说明 |
|---|---|---|
| `training/loco_rl/modules/cts_actor_critic.py` | 新增 | `CTSActorCritic`，包含 `teacher_encoder`、`student_encoder`、共享 `actor`、独立 `critic`、支持 `act_teacher` / `act_student` / `act_mixed`、`distillation_metrics()` 与纯 Student 推理 `act_inference()` |
| `training/loco_rl/storage/rollout_storage.py` | 修改 | 可选保存 `is_teacher`（默认兼容旧任务不启用），`mini_batch_generator` 随 batch 返回 `is_teacher_batch` |
| `training/loco_rl/algorithms/ppo.py` | 修改 | 支持 CTS 分支路由、PPO 阶段冻结 `student_encoder`、新增同时刻 `_fit_cts_student()` 及诊断指标收集、多卡梯度平均 |
| `training/loco_rl/distributed.py` | 修改 | 在 `gather_training_metrics()` 中聚合 `CTS/*` 及 `Teacher/*`、`Student/*` 分组指标 |
| `training/loco_rl/runners/on_policy_runner.py` | 修改 | 注册 `CTSActorCritic`，构建按地形列分层的 `is_teacher_mask`，分开统计 Teacher/Student 回合指标并写入 TensorBoard |
| `training/as2w_tasks/config/as2w/` | 修改 | 注册 `AS2W-AllTerrain-CTS-v0` / `Play-v0` 与 `AllTerrainCTSRunnerCfg` |
| `training/scripts/export_policy.py` | 修改 | 识别 `CTSActorCritic` checkpoint，仅加载并导出 `student_encoder + actor` 到 ONNX，写入相同 `policy.json` 契约 |
| `tests/test_cts.py` | 新增 | CPU 单元测试：分层 75:25 掩码验证、同时刻对齐验证、梯度隔离验证（PPO 不改 `E_S`、蒸馏不改 `E_T`/`Actor`）、多卡 Gloo 参数同步、ONNX 数值一致性 |

---

## 5. 分阶段迭代实验矩阵（严格单变量）

### Phase 0：离线验证 + 双卡 Smoke Test
- 运行 `pytest tests/test_cts.py` 验证数学、梯度隔离与 ONNX 导出。
- 双卡 RTX 3090 运行 `20~50` iter：核实 `2048 envs/GPU` 峰值显存、全局 FPS、`Teacher/Student` 分组指标与 `CTS/latent_*`、`CTS/action_mse_teacher_vs_student` 曲线是否正常。

### Exp 1：`cts-vanilla`（核心 Baseline 确立）
- 双卡 4096 环境跑满 `6000` iter（约 `5.90 × 10^8` env steps）。
- 同累计步数对比 `him-allterrain`（及高轮数 HIM 权重参照）。
- **可选小对照 Exp 1b**：切换 `teacher_obs_mode = "full"`（255 维），验证 198 维拆分是否更优。

### Exp 2：`cts-local` & `cts-blind`（可推断特权信息对照）
- **研究假设**：Teacher 依赖远处未接触台阶的高程信息会制造盲走 Student 无法消除的蒸馏误差（不可推断误差）。
- **三组对照**（Critic 始终保持完整 255 维，仅改变 Teacher 的地形观测范围）：
  1. `CTS-Full`：完整 187 点高程扫描（即 Exp 1）。
  2. `CTS-Local`：仅保留 4 个轮子附近局部邻域高度特征（如每轮周边 3×3 或局部坡度/轮前近距高度）+ 速度 + 接触 + 离地高度。
  3. `CTS-Blind`：Teacher 完全不看高程图，仅使用真实线速度、4 轮接触、4 轮离地高度与动力学参数（摩擦、负载等）。
- 重点观察三组的 `CTS/action_mse_teacher_vs_student` 与 **Student 真实越阶成功率** 的权衡关系。

### Exp 3：`cts-wheel`（轮足专属状态估计，V1 → V4 逐项消融）
在 `student_encoder` 共享表征后挂载轻量线性/两层辅助头（**仅训练时监督，暂不改变 Actor 输入维度**）：

| 子实验 | 辅助监督任务 | 监督信号来源与掩码设计 |
|---|---|---|
| `CTS-V1` | 仅 Latent MSE | 同 Exp 1/2 最优特权配置 |
| `CTS-V2` | + 机身线速度（3 维） | `base_lin_vel`，MSE |
| `CTS-V3` | + 轮子接触状态（4 维） | `net_forces_w[:, wheel_ids, 2] > 1 N`，BCEWithLogits |
| `CTS-V4` | + 轮子纵向/切向滑移速度（4 维）+ 离地高度（4 维） | 轮地接触点相对地面的切向速度 $v_{\text{slip}, i} = v_{\text{wheel\_center}, i}^{\text{tangential}} - \omega_{\text{wheel}, i} r_w$，**仅在有效触地（`loaded == 1`）时计算滑移损失**；离地高度用 Smooth-L1/MSE |

> **梯度尺度校核**：每新增一个辅助任务，先通过日志监控各 loss 分项的梯度范数比例（`grad_norm(latent)` vs `grad_norm(vel)` vs `grad_norm(contact)` vs `grad_norm(slip)`），基于梯度量级动态标定权重，不盲设固定比例。

### Exp 4：`cts-history`（历史长度与时序结构渐进验证）
按单变量顺序逐步推进：
1. `6 帧 MLP`（`0.12 s`, 342 维）
2. `12 帧 MLP`（`0.24 s`, 684 维）
3. `20 帧 MLP`（`0.40 s`, 1140 维）
4. `20 帧轻量 TCN / 1D-CNN`（沿时间轴卷积，参数更少、推理延迟仍 `< 0.5 ms`）

> 扩展到 `H > 6` 时，同步将 `deploy/common/runtime.py`、`training/as2w_tasks/validation.py` 和 `export_policy.py` 中对 `HISTORY_FRAMES == 6` 的硬编码校验改为读取 `policy.json` 中的 `history_frames` 字段，保持部署链统一。

### Exp 5：`cts-final`（组合与部署加固）
- 组合 Exp 2–4 中经数据验证有效的改进。
- 可选验证**动态师生比例调度**（前期 75:25 $\to$ 中期 50:50 $\to$ 后期 25:75）对 Student 末期精细适应的增益。
- 在 MuJoCo（`flat` / `rough`）完成 Sim2Sim 全项验收，必要时针对动作延迟（1 步 20 ms）、力矩/摩擦随机化做短程微调，交付 C++ 实机部署。

---

## 6. 升级后的评测体系设计（`training/scripts/eval_benchmark.py`）

保留原 `eval_allterrain.py` 以兼容既有实验记录，新增独立标准基准脚本 `eval_benchmark.py`，解决原评测 20 列/40 环境对小比例楼梯覆盖不足以及指标片面的问题：

1. **分地形独立评测**：为每类地形（静止、平地全向、随机起伏、正/反坡、离散障碍、宽上/下楼梯、窄上/下楼梯）**单独构造单一地形场景**，每类不少于 **50 个独立环境**，在 **3 个固定随机种子**（`42, 100, 2026`）下汇总均值与标准差。
2. **完整指标矩阵**（同时显式区分 `success`、`fell` 与 `timeout`）：

| 能力维度 | 量化指标 |
|---|---|
| 静止站立 | 10 s 水平位置漂移（m）、轮速 RMS（rad/s）、机身滚转/俯仰波动（deg） |
| 平地全向运动 | 前/后/左/右/转向速度跟踪误差、指令阶跃响应时间 |
| 上/下楼梯 | **真实越阶通过成功率**（行进距离与累计爬升高度双判据）、最大可通过阶高（cm）、下楼最大俯仰角、摔倒率 vs 超时卡死率 |
| 离散越障 | 最大可通过障碍高度、通过时间、通过率 |
| 轮足协调 | 触地滑移率、轮子空转时长占比（高轮速低机速占比） |
| 抗扰动 | 定幅外推冲击下的存活率、恢复稳定时间、最大可承受冲量 |
| 能耗与动作质量 | 平均机械功率 $\frac{1}{T}\sum |\tau \dot{q}|$、单位距离能耗（CoT）、动作变化率、关节力矩饱和率 |

---

## 7. 待与 Codex 对齐的讨论点（供 `agent/consensus/` 汇总决策）

以下 5 个工程与算法细节建议在读取 Codex 方案后重点对比并达成一致：

1. **蒸馏样本范围（`distill_scope`）**：`cts-vanilla` 默认用全部 4096 环境的同时刻样本蒸馏，还是严格仅用 1024 个 Student 环境的 on-policy 样本蒸馏？
2. **PPO Advantage 归一化方式**：Teacher（75%）与 Student（25%）的轨迹回报分布可能存在均值/方差差异，Advantage 是在全量 4096 环境中统一全局标准化，还是按 Teacher / Student 各自组内标准化？
3. **隐变量输出层设计**：`E_T` 和 `E_S` 的 32 维输出采用无约束线性层、ELU/Tanh 激活，还是 LayerNorm？
4. **轮地滑移速度的精确物理计算**：在 Isaac Lab 中是否需要考虑轮轴朝向（body frame 纵向 $v_x - \omega_w r$ 与侧向 $v_y$ 分别建模，还是合成切向滑移速度）以及轮半径 $r_w = 0.086\text{ m}$（核对 `rough.py:13`）？
5. **楼梯通过成功判据**：`eval_benchmark.py` 在 `MeshPyramidStairsTerrainCfg`（10×10 m）中如何定义单回合“成功爬完/下完楼梯”的几何阈值（如径向位移与高度变化阈值）？
