# AS2W 轮足机器人 CTS 第一版共识方案（v1）

> **日期**：2026-12-23  
> **来源文档**：[Codex 提案](../codex/cts-proposal.md) · [Antigravity 修订方案](../antigravity/cts_design_proposal.md) · [Antigravity 初始归档](../antigravity/cts-proposal.md)  
> **目标**：在双卡 RTX 3090 算力预算下，先复现一个干净、可解释、可公平对照的 **CTS（Concurrent Teacher-Student）** Baseline（`cts-vanilla`），再按单变量推进面向轮足的专项改进。

---

## 1. 核心问题与验收原则

1. **第一版要回答的核心问题**：
   在 AS2W 现有 `50 Hz`、`6` 帧本体历史（`342` 维）与 `16` 维动作（12 腿位置 + 4 轮速度）契约下，**仅引入 CTS 的同时刻隐变量蒸馏**，能否让**纯 Student 策略**在复杂地形（特别是楼梯）的真实通过率显著优于 HIMLoco，同时保持平地全向跟踪与原地站稳质量？
2. **铁律**：
   - **Teacher 分数只作诊断，最终结论只看纯 Student 策略**（推理与 ONNX 导出绝不包含 Teacher Encoder）。
   - **原版复现与轮足改进严格分离**：第一版 `cts-vanilla` 不改奖励函数、不叠加辅助状态估计头、不做动态师生比例、不改 6 帧部署契约。
   - **公平预算对照**：历史高轮数 HIM 续训权重（经历过配置演变）仅作实用参考；算法净收益必须与**同起点、同累计仿真步数**的新 `him-allterrain`（从零训练）在统一基准上对比。

---

## 2. 第一版（`cts-vanilla`）核心技术规格

### 2.1 硬件规模、地形分布与 75:25 分层抽样

- **计算规模**：双卡 RTX 3090（24 GB × 2），默认目标每卡 `2048` 环境（总计 `4096` 环境，每次更新采集 `4096 × 24 = 98,304` 环境步）。
  - *显存预检*：由于 `AllTerrain` 包含复杂网格与 187 射线 `height_scanner`，Phase 0 短跑优先实测 2048/卡 峰值显存；若显存触顶，保持 75:25 比例同口径回退至 `1536/卡` 或 `1024/卡`。
- **任务与地形分布**：完全沿用 [all_terrain_cfg.py](../../training/as2w_tasks/config/as2w/all_terrain_cfg.py) 的 `15%` 静止站立 / `30%` 平地运动 / `55%` 复杂地形、奖励权重及课程机制。
- **师生比例（固定 75% Teacher : 25% Student）**：对齐 [CTS 原论文第 IV 节](https://arxiv.org/pdf/2405.10830#page=5)（6144 : 2048），防止训练初期未收敛的 Student 隐变量污染共享 Actor 优化。
- **按地形列确定性分层分配**：按 [all_terrain.py](../../training/as2w_tasks/mdp/all_terrain.py#L27-L30) 的 `terrain_types`（100 列）在**每列内部**分层抽样（跨列累积余数平衡），确保静止、平地与每一类复杂子地形内均满足 75:25，两卡精确合计如下：

| 环境分组 | 占比 | Teacher（75%） | Student（25%） | 双卡合计 | 单卡（2048） |
|---|---:|---:|---:|---:|---:|
| 静止站立 | 15% | 462 | 154 | 616 | 231 T + 77 S |
| 平地运动 | 30% | 921 | 307 | 1228 | 卡 0 为 461 T + 153 S，卡 1 为 460 T + 154 S |
| 复杂地形 | 55% | 1689 | 563 | 2252 | 卡 0 为 844 T + 282 S，卡 1 为 845 T + 281 S |
| **总计** | **100%** | **3072** | **1024** | **4096** | **1536 T + 512 S** |

### 2.2 网络架构与输入拆分

核实 [scene_cfg.py](../../training/as2w_tasks/config/as2w/scene_cfg.py#L119-L125) 与 [rough.py](../../training/as2w_tasks/mdp/rough.py#L7-L16)，当前 255 维 Critic 观测由 `57 维无噪本体 + 3 维 base_lin_vel + 187 维 height_scanner + 4 维轮接触 loaded + 4 维离地高度 clearance` 组成。

```text
Teacher 分支 (75% envs)                        Student 分支 (25% envs)
┌──────────────────────────────────┐           ┌────────────────────────────┐
│ 纯特权观测 critic_obs[:, 57:]     │           │ 历史本体观测 6×57 (342维)   │
│ vel(3)+scan(187)+cnt(4)+clear(4) │           │ newest_to_oldest           │
│ 共 198 维 (可切换 255 维作对照)    │           └─────────────┬──────────────┘
└────────────────┬─────────────────┘                         ↓
                 ↓                                 Student Encoder (MLP)
      Teacher Encoder (MLP)                            342 → 256 → 128 → 32
         198 → 256 → 128 → 32                                ↓
                 ↓                                      L2 Normalize
            L2 Normalize                                     ↓
                 ↓                                       z_S (32维)
             z_T (32维) ══════ 同时刻 t→t 蒸馏 MSE ═══════════▲
                 │                (detach z_T)               │
                 └─────────────────────┬─────────────────────┘
                                       ↓
                        拼接当前帧本体 obs_t (57维) → 89维
                                       ↓
                       共享 Actor (MLP, ELU): 89 → 512 → 256 → 128 → 16
                                       ↓
                                16维动作输出

独立 Critic (MLP, ELU): 完整 critic_obs_t (255维) → 512 → 256 → 128 → 1
```

**已对齐的关键设计决议**：
- **Teacher 输入**：首版默认 `teacher_obs_mode = "privileged"`（198 维，去除与共享 Actor 重复的 57 维本体）；保留 `"full"`（255 维）作为单变量对照开关，检验本体姿态是否有助于解释高程图。
- **隐变量归一化**：首版无多任务权重冲突，统一对 32 维隐变量做 **L2 Normalize**（对齐原论文与 Codex 提案），并保留 `latent_norm: "l2" | "layernorm" | "none"` 开关；同时通过诊断指标监控恒定向量塌缩（后续 Exp 3 引入辅助任务时按梯度范数重标定损失权重）。
- **纯前馈结构**：保持 `is_recurrent = False`，零改动兼容现有多卡分布式 PPO 与无状态 ONNX/MuJoCo/C++ 推理链。

### 2.3 同时刻对齐、梯度隔离与分布式同步（核心代码红线）

1. **严禁复用 HIM 的 `t → t+1` 移位逻辑**：
   [ppo.py:214](../../training/loco_rl/algorithms/ppo.py#L214) 的 `_fit_estimator()` 是用 `history(t)` 预测 `state(t+1)`。CTS 必须独立构造**同一时刻 `t`** 的配对 `(obs_t, critic_obs_t)` 计算蒸馏损失：
   $$\mathcal{L}_{\text{distill}} = \frac{1}{|B|} \sum_{i \in B} \left\| E_S(o_{t,i}^H) - \text{sg}\big(E_T(p_{t,i})\big) \right\|_2^2$$
2. **RolloutStorage 身份持久化**：
   在 [rollout_storage.py](../../training/loco_rl/storage/rollout_storage.py) 中记录每条 transition 的 `is_teacher` 掩码 `[T, N, 1]`；`mini_batch_generator` 打乱样本后携带 `is_teacher_batch`，确保 PPO 更新时每条样本严格回到采样时所属编码器。
3. **优化器与梯度彻底隔离**：
   - `self.optimizer`（`lr = 5e-4`, adaptive KL）：只包含 `teacher_encoder + actor + std + critic`，**排除 `student_encoder`**。
   - `self.estimator_optimizer`（`lr = 1e-3`, fixed）：只管理 `student_encoder`。
   - **PPO 更新阶段**：Teacher 样本走可导 `E_T`；Student 样本对 `E_S` 输出做 `detach()`（仅更新共享 `Actor` 与 `Critic`）。
   - **蒸馏更新阶段**：在 PPO epochs 完成后独立执行，对 `E_T` 输出做 `detach()`，仅更新 `student_encoder`，并在双卡间执行 `average_gradients`。
   - **蒸馏样本范围**：默认使用全量 `4096` 环境的同时刻 `(obs_t, priv_t)`（在 Student 仅占 25% 时提供 4× 蒸馏样本并覆盖 Teacher 高难状态），同时提供 `distill_scope: "all" | "student_only"` 配置开关。
   - **Advantage 归一化**：首版沿用 [distributed.py](../../training/loco_rl/distributed.py) 的 `global_standardize`；若监控显示师生回报均值差导致 Student 优势系统性偏负，再启用 `advantage_norm = "per_group"` 开关。

### 2.4 第一版超参配置（`experiments/cts-vanilla/config.yaml`）

```yaml
task: AS2W-AllTerrain-CTS-v0
play_task: AS2W-AllTerrain-CTS-Play-v0
num_envs: 2048
max_iterations: 6000
seed: 42
ppo:
  learning_rate: 0.0005
  entropy_coef: 0.005
```

固定配套参数（`AllTerrainCTSRunnerCfg`）：
`teacher_ratio = 0.75`，`teacher_obs_mode = "privileged"`，`latent_dim = 32`，`latent_norm = "l2"`，`distill_scope = "all"`，`estimator_lr = 1e-3`，`num_steps_per_env = 24`，`num_learning_epochs = 5`，`num_mini_batches = 4`，`desired_kl = 0.01`，`save_interval = 100`。

---

## 3. 可解释诊断与升级后的评测体系

### 3.1 训练期强制监控指标（TensorBoard，双卡聚合）

除现有奖励与课程日志外，新增以下**防塌缩与信息鸿沟诊断指标**：
- **隐变量健康度**：`CTS/latent_std_teacher`、`CTS/latent_std_student`、`CTS/latent_cosine_similarity`、`CTS/latent_mse`、`CTS/latent_effective_rank`（SVD 谱熵有效秩，专门防 L2 Norm 下的恒定向量塌缩）。
- **控制决策差距**：
  - `CTS/action_mse_teacher_vs_student`（相同仿真状态下，两分支动作均值 MSE）
  - `CTS/action_mse_pre_contact` vs `CTS/action_mse_in_contact`（按轮子触地前后拆分动作差，直接判定是否存在“Teacher 提前抬腿、Student 撞阶才反应”的信息鸿沟）。
- **师生分组指标**：独立记录 `Teacher/*` 与 `Student/*` 的复杂地形平均等级、各子地形等级、速度跟踪率、摔倒率与 `total_env_steps`。

### 3.2 正式评测基准（新增 `training/scripts/eval_benchmark.py`）

保留现有 [eval_allterrain.py](../../training/scripts/eval_allterrain.py) 兼容旧记录，新建独立标准评测脚本解决“20 列 / 40 环境对 4% 窄楼梯覆盖不足”与“指标片面”的问题：
- **采样设计**：对每类地形（静止、平地全向、随机起伏、正/反坡、离散障碍、宽上/下楼梯、窄上/下楼梯）**单独构造单一地形场景**，每类不少于 **50 个独立环境**；先单种子在 `1500 / 3000 / 6000` 轮筛选，有希望的候选再补 **3 个随机种子**（如 `42, 100, 2026`）。
- **核心指标**：
  - **静止**：10 s 位置漂移、轮速 RMS、滚转/俯仰波动
  - **平地**：全向速度跟踪误差、指令响应时间
  - **上/下楼梯与越障**：真实通过成功率（明确区分**成功 / 摔倒 / 超时卡死**）、最大可通过阶高/障碍高度、下楼最大俯仰角、通过时间
  - **轮足协调与能耗**：触地滑移率、轮子空转时长占比、机械功率与单位距离能耗（CoT）、动作变化率、力矩饱和率
  - **抗扰动**：定幅冲击恢复时间与最大可承受扰动

---

## 4. 代码改动清单与执行节奏

### 4.1 Phase 0：代码落地与离线/短跑验收
1. 新增 `training/loco_rl/modules/cts_actor_critic.py`（`CTSActorCritic`，`act_inference` 仅走 Student 分支）。
2. 修改 `rollout_storage.py`、`ppo.py`、`distributed.py`、`on_policy_runner.py`，完成身份持久化、同时刻蒸馏、梯度隔离、多卡同步与分组诊断日志。
3. 注册 `AS2W-AllTerrain-CTS-v0` / `Play-v0`、`AllTerrainCTSRunnerCfg` 与 `experiments/cts-vanilla/config.yaml`。
4. 更新 `training/scripts/export_policy.py` 支持仅导出 `student_encoder + actor` 到 ONNX；编写 `tests/test_cts.py` 验证分层 75:25 掩码、同时刻对齐、梯度隔离、双卡 Gloo 同步与 ONNX 数值一致性。
5. 双卡 RTX 3090 运行 `20~50` 轮 Smoke Test：核实峰值显存（2048/卡 或回退值）、吞吐 FPS 与日志曲线。

### 4.2 Phase 1：第一版基线对照（`cts-vanilla` vs 同起点 `him-allterrain`）
- 跑满 `6000` 轮（约 `5.90 × 10^8` env steps），在 `1500 / 3000 / 6000` 轮节点运行 `eval_benchmark.py`（纯 Student）和 MuJoCo 快速验证。
- 视需要补跑一组单变量对照：`teacher_obs_mode = "full"`（255 维 vs 198 维）。
- **故障排错分支**：
  - 若 `action_mse_pre_contact >> action_mse_in_contact` 且教师显著领先学生 $\rightarrow$ 确认信息鸿沟，直接进入 `cts-local / cts-blind`。
  - 若教师与学生都不抬腿 $\rightarrow$ 先排查动作限幅、地形生成、探索噪声与奖励分项，再单变量测试姿态/高度约束，不盲目调奖励。

### 4.3 Phase 2+：后续单变量演进路线（每轮只改一个因素）

| 顺位 | 实验名 | 单一变更点 | 验证目标 |
|---:|---|---|---|
| 1 | `cts-local` / `cts-blind` | 限制 Teacher 高程扫描为轮周局部 / 无高程（Critic 仍保持 255 维） | 缩小盲走不可推断误差 |
| 2 | `cts-wheel`（V1→V4） | 在 `E_S` 依次叠加：速度 $\to$ 接触 $\to$ **有效接触下轮地切向滑移** + 离地高度（仅训练监督，按梯度范数配权） | 量化轮足专属状态估计收益 |
| 3 | `cts-history` | `6 帧 MLP` $\to$ `12 帧 MLP` $\to$ `20 帧 MLP` $\to$ 同长度 `TCN` | 先验证时序收益，再决定是否扩展部署接口 |
| 4 | `cts-final` | 组合已验证有效项（暂缓动态比例，待上述收敛后再评估）+ MuJoCo/延迟鲁棒加固 | 最终部署版本 |

---

## 5. 共识状态说明

- 本稿融合了 [Codex 提案](../codex/cts-proposal.md) 与 [Antigravity 修订方案](../antigravity/cts_design_proposal.md) 的全部核心设计：75:25 分层比例、198 维纯特权首选（255 维作对照）、同时刻蒸馏与梯度隔离、L2 归一化配合有效秩与触地前后动作差诊断、双卡 RTX 3090 预算、严格单变量实验路线以及分地形独立评测体系。
- Codex 已复核双方独立提案，接受全量同帧蒸馏、跨卡全局优势标准化与 L2 归一化。第 6 节补充工程验收细节。当前交付为设计文档，尚未执行 Phase 0。

## 6. 第一版实施口径与复核记录

以下逐项回应 [Antigravity 第 7 节](../antigravity/cts_design_proposal.md)。前 3 项为首版默认值，后 2 项为 Codex 补充的测量方案，实施时须用回放校验。

1. **样本和时间对齐**　每次更新用 4096 × 24 = 98,304 对同帧样本蒸馏一遍，分 4 个 mini-batch。学生组单独蒸馏只有 24,576 对，样本量增至四倍不代表训练加速四倍。[原估计器](../../training/loco_rl/algorithms/ppo.py#L214)构造下一帧目标，CTS 应直接读取动作前同一索引的历史和特权观测。测试覆盖回合重置、样本打乱以及参数冻结时 PPO 新旧概率比接近 1。
2. **分层与优势**　先确定第 2.1 节各卡各角色的名额，再在角色内按地形列人数分摊。各列先向下取整，再按小数余数从大到小补齐，平局用固定种子打散。两卡分别核对 1536 名教师和 512 名学生。优势统一跨卡标准化，分组记录标准化前均值、标准差、KL 和裁剪比例。
3. **隐变量**　两支线性投影后沿 32 维特征轴做 L2 归一化，分母下限 1e-6。蒸馏 MSE 对批次和特征维一起取平均。另记归一化前范数及两组各自的蒸馏误差，避免把恒定向量误判为学习成功。
4. **轮地滑移（后续消融）**　在世界系用轮心速度加轮体完整角速度叉乘轮心至接触点的向量，再减去地面接触点速度。去掉法向分量，用轮轴与接触法向的叉积确定滚动方向并统一符号，分别记录纵向和侧向投影。仅对有效接触且法向可靠的轮监督。0.086 m 是[离地计算](../../training/as2w_tasks/mdp/rough.py)使用的半径，实施前核对碰撞几何。用纯滚动、空转、侧滑样例做验证。
5. **楼梯通过判定**　按实际网格提取中心平台、末阶边界和目标平台高度。沿固定中心线从中心向外测，按实测高差区分上下行。[当前楼梯配置](../../training/as2w_tasks/config/as2w/all_terrain_cfg.py#L39)的外缘预留仅 0.4 m。评测时向外延长同高落脚平台并同步调整越界边界，保持阶数、阶高、踏面宽度不变。机身与四轮中心沿指定方向均越过末阶且进入目标平台投影后切零指令，留在平台内并保持未摔倒 1 秒才计成功。分别测试差一轮未过、侧向绕行和越线即摔等反例。越界单列，禁止从自动 reset 后状态判分。该专项测试与原地形快检分开报告。

正式对比固定等级 2、4、6，各策略复用相同地形、起点、朝向、目标指令、超时和评测种子。各楼梯类型及等级分别报告成功数、有效回合总数和配对差异。每组从零训练 6000 次更新对应 589,824,000 个环境步，以实际采样量核对预算。
