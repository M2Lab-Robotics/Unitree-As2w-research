> 历史参考，已由 [Antigravity 独立提案](cts_design_proposal.md) 更新。

# Antigravity 方案来源稿 · AS2W CTS

> 根据用户在本次讨论粘贴的方案归档，来源归属按对话推定。保留原始六卡假设、教师比例及待验证判断，省略工具记录与结尾问句，文件链接改为相对路径。此稿不代表 Antigravity 已审阅[第一版合并稿](../consensus/cts-v1.md)。

下面是一套直接贴合当前仓库架构（Isaac Lab 2.2.1 + `loco_rl` 6 卡分布式 PPO + `eval_allterrain.py` + ONNX/MuJoCo 部署契约）的 **CTS（Concurrent Teacher-Student）完整实验与落地方案**。

---

### 一、CTS 核心设计（适配当前 `loco_rl` 与多卡契约）

结合你们的代码，有 **3 个必须提前对齐的工程约束**：
1. **保持纯前馈网络（`is_recurrent = False`）**：[ppo.py](../../training/loco_rl/algorithms/ppo.py#L57-L60) 的多卡分布式 PPO 仅支持前馈策略，且当前 ONNX/MuJoCo/C++ 运行时为无隐状态单输入 `[1, H×57]`。因此 Student 编码器优先用 **MLP（Phase 1）$\rightarrow$ 轻量 1D-CNN/TCN（Phase 2）**，原生兼容 6 卡训练和现有部署链。
2. **Teacher / Student 环境必须按地形分层切分（避坑点）**：[all_terrain.py](../../training/as2w_tasks/mdp/all_terrain.py#L27-L30) 是按 `terrain_types` 划分站立/平地/复杂地形的，**绝不能**按环境索引前一半/后一半切分，否则会出现 Teacher 全在平地、Student 全在楼梯的严重 bug。必须按地形列分层（或固定种子随机打乱后按列均匀采样）生成固定的 `is_teacher_mask`，保证每类地形中 Teacher : Student 比例一致（推荐 **25% Teacher : 75% Student**，即每卡 `256 : 768`）。
3. **统一 Actor 接口 + 全量样本蒸馏**：
   - **Teacher 编码器 $E_T(c_t)$**：输入现有 255 维特权观测（含 `height_scanner`、4 轮接触、离地间隙、线速度）$\rightarrow$ MLP `[256, 128] -> z_T (32维)`，输出做 **L2 Normalize**（防止 latent 塌缩或幅值爆炸）。
   - **Student 编码器 $E_S(o_t^H)$**：输入本体历史 `H × 57` $\rightarrow$ 输出 `z_S (32维, L2 Normalize)`，并挂轻量辅助头预测 `base_lin_vel (3维)` + `wheel_contact (4维)`。
   - **共享 Actor $\pi(o_t, z)$**：无论 Teacher 还是 Student，都只吃 `[当前帧 57 + latent 32] = 89` 维 $\rightarrow$ `[512, 256, 128] -> 16` 维动作。这样消除了“Teacher 用真值速度、Student 用估计速度”导致的分布偏移。
   - **梯度流与 Loss（关键）**：
     - Teacher 样本：`z_T` 参与 PPO，更新 **`E_T` + 共享 `Actor` + `Critic`**。
     - Student 样本：`z_S.detach()` 送入共享 `Actor` 参与 PPO，更新 **共享 `Actor` + `Critic`**（让共享 Actor 主动适应盲走信息限制，消除信息鸿沟，同时避免早期噪声大的 RL 梯度冲毁 `E_S`）。
     - **全量 100% 样本**（Teacher 和 Student 都有 $o_t^H$ 与 $c_t$）：计算蒸馏损失更新 `E_S`：
       $$\mathcal{L}_{\text{est}} = w_z \|z_S - \text{sg}(z_T)\|_2^2 + w_v \|\hat{v}_t - v_t\|_2^2 + w_c \text{BCE}(\hat{c}_t, c_t)$$
       其中 $\text{sg}(\cdot)$ 表示 `detach()`（保证 $E_T$ 只受 RL 驱动，不被蒸馏拉向零向量）。

---

### 二、代码最小改动清单

| 模块 | 文件 | 改动内容 |
|---|---|---|
| 网络模块 | 新增 `training/loco_rl/modules/cts_actor_critic.py` | 实现 `CTSActorCritic`（支持 `encoder_type="mlp"` / `"tcn"`），`act_inference(obs)` 仅走 Student 分支（`E_S + Actor`） |
| 存储与 PPO | [rollout_storage.py](../../training/loco_rl/storage/rollout_storage.py), [ppo.py](../../training/loco_rl/algorithms/ppo.py) | Storage 新增 1-bit `is_teacher` 标志；`PPO.act` 按 mask 路由 Teacher/Student；`PPO.update` 复用 `estimator_optimizer` 机制在全量样本上更新 `E_S` 并做多卡梯度平均 |
| Runner 与日志 | [on_policy_runner.py](../../training/loco_rl/runners/on_policy_runner.py) | 注册 `CTSActorCritic`，初始化分层 `is_teacher_mask`；**分开上报 Teacher / Student 的地形等级、跟踪率、摔倒率**，以及 `Latent MSE` / `Vel MSE` / `Contact BCE` |
| 任务与实验 | [all_terrain_cfg.py](../../training/as2w_tasks/config/as2w/all_terrain_cfg.py), [rsl_rl_ppo_cfg.py](../../training/as2w_tasks/config/as2w/agents/rsl_rl_ppo_cfg.py), `experiments/cts-allterrain-h6/` | 注册 `AS2W-AllTerrain-CTS-v0` / `Play-v0`；Phase 2 再新增 `H=20` 的 `cts-allterrain-h20` |
| 导出与评测 | [export_policy.py](../../training/scripts/export_policy.py), [eval_allterrain.py](../../training/scripts/eval_allterrain.py), [runtime.py](../../deploy/common/runtime.py) | 导出时仅导出 `student_encoder + actor`；Phase 2 扩展 `H=20` 时将 `runtime.py` 中对 `HISTORY_FRAMES == 6` 的校验放宽为读取 metadata 的 `history_frames` |

---

### 三、分阶段实验路线图（控制变量 + 明确止损线）

#### Phase 0：离线校验 + 多卡 Smoke Test（< 15 分钟）
- **目的**：在烧卡前排除工程 bug。
- **验收项**：
  1. CPU 单元测试：`is_teacher_mask` 在站立/平地/复杂地形比例均接近 25%；`z_T` 不接收蒸馏梯度；`CTSActorCritic` 导出 ONNX 后与 PyTorch 输出误差 `< 1e-4`。
  2. 6 卡跑 `50` iterations：确认吞吐 FPS 与 HIMLoco 相当、多卡无死锁、TensorBoard 能分别看到 `Teacher/*` 与 `Student/*` 指标，且 `Latent MSE` 稳定下降。

#### Phase 1（Exp 1）：严格同口径基线对照 —— `cts-allterrain-h6` vs `him-allterrain`
- **目的**：**严格控制变量**，沿用 `AllTerrainEnvCfg` 的全部地形、奖励、课程和 `6 × 57` 观测契约，只将算法从 HIMLoco 换成 CTS，验证 CTS 的净收益。
- **关键超参**：
  - 6 GPU × 1024 envs（每卡 256 Teacher + 768 Student），从零训练 `4000~6000` iter（每 250 iter 存盘）
  - `lr = 1e-3`（adaptive, `desired_kl = 0.01`），`estimator_lr = 1e-3`，`entropy_coef = 0.005`
  - `latent_dim = 32`，损失权重 $w_z = 1.0, w_v = 1.0, w_c = 0.2$
- **中途诊断止损点（约 1500–2000 iter 时看日志）**：
  - **情况 A（健康）**：Teacher 复杂地形平均等级快速爬升（如 `> 4.0`），Student 紧随其后（差距 `< 1.0` 级）$\rightarrow$ 继续训满。
  - **情况 B（Teacher 都爬不动）**：说明瓶颈不在算法，而在 [all_terrain_cfg.py](../../training/as2w_tasks/config/as2w/all_terrain_cfg.py#L78-L90) 的奖励权重（例如当前 `base_height_l2 = -8.0`、`flat_orientation_l2 = -1.0`、`joint_margin = -3.0` 对爬楼梯俯仰和抬腿约束偏强）$\rightarrow$ **立即暂停**，先在 Teacher 端放宽复杂地形的姿态/高度惩罚再重跑，省下大量 GPU 时间。
  - **情况 C（Teacher 很高但 Student 严重掉队）**：增大信息约束——给 Teacher 的 `height_scanner` 加 `±0.03 m` 噪声或把 Teacher 比例从 25% 降到 15%。
- **定量评测**：用 [eval_allterrain.py](../../training/scripts/eval_allterrain.py) 在固定难度行 **`--level 2`、`--level 4`、`--level 6`**（`--num-envs 40 --seed 42`，5 种指令模式）下，直接对比 `cts-allterrain-h6`（纯 Student 推理）与 `him-allterrain`（`model_6750.pt` 及 v2 权重）的：
  - 复杂地形（尤其 `wide_stairs` / `narrow_stairs` / `blocks`）`fall_rate`、`mean_tracking`、`max_tilt_deg`
  - 平地全向（`standing / forward / reverse / lateral / turning`）`mean_vel_err_xy`、`mean_action_rate`

#### Phase 2（Exp 2）：面向轮足的核心升级 —— 长历史 TCN + 动力学特权信息（`cts-allterrain-h20`）
在 Phase 1 跑通后，针对轮足跨阶痛点做**一轮聚焦升级**：
1. **延长历史窗口 + 换 TCN 编码器**：
   - 将 Student 历史从 `H = 6`（`0.12 s`）拉长到 **`H = 20`（`0.40 s`）**，覆盖前轮磕台阶到后轮跟进的完整过程。
   - Student Encoder 改为 2 层轻量 1D-CNN（如 `Conv1d(57→64, k=5, s=2) → Conv1d(64→64, k=3, s=2) → Flatten → MLP(→32)`），推理耗时仍在 sub-ms 级。
2. **扩充 Teacher 特权观测（Dynamics Privileged Info）**：
   - 在现有 255 维 Critic/Teacher 观测基础上，追加地面摩擦系数、机身附加质量、电机强度/PD 偏移与外推扰动等真值（约 +15~20 维），让 `z_T -> z_S` 同时编码**地形几何 + 物理动力学特征**。
3. **同基准验收**：同样用 `eval_allterrain.py` 在 `level 2 / 4 / 6` 对比 `cts-allterrain-h20` vs `cts-allterrain-h6` vs `him-allterrain`，形成三组清晰的实验对照表。

#### Phase 3（Exp 3）：Sim2Sim（MuJoCo）验证与 Sim2Real 加固微调
1. 将 Phase 2 胜出检查点通过 `export_policy.py` 导出纯 Student ONNX，用 `python as2w.py sim <export_dir> --scene flat/rough` 在 MuJoCo 中逐项验收：
   - 原地站稳漂移、前进/倒退/横移/原地转向响应；
   - 粗糙地形与台阶连续攀爬时的机身倾角、动作抖动（`action_rate`）与关节力矩是否触顶。
2. 若 MuJoCo 中出现明显掉点或高频抖动，再基于该权重做短程鲁棒性 Fine-tune（`1500~2000` iter，`--reset-optimizer`，降低 `lr` 到 `3e-4`、`entropy_coef` 到 `0.002`，补充动作 1 帧延迟和域随机化微调）。

---

### 四、关键排错速查表

| 训练现象 | 根因判断 | 调整手段 |
|---|---|---|
| `Latent MSE` 极快降到接近 0，但策略退化 | `z_T` 塌缩或漏了 `detach()` | 检查 `z_T` 是否在蒸馏 loss 中 `detach()`，确认对 `z_T`/`z_S` 做了 L2 Norm |
| Teacher 等级高，Student 始终低 2 级以上 | 信息鸿沟过大 | 给 Teacher 的 `height_scanner` 加噪声（`±0.02~0.04 m`），或下调 Teacher 占比至 `15%~20%` |
| Teacher/Student 在楼梯上都停在低等级 | 奖励约束压制越阶动作 | 检查复杂地形组的 `base_height_l2`（当前 `-8.0`）与 `flat_orientation_l2`，适当放宽或仅对平地组施加高权重 |
| 仿真跟踪好但 MuJoCo 抖动/打滑 | 策略噪声或动作突变过大 | 后期把 `entropy_coef` 降到 `0.002`，适度提高 `action_rate_l2` 并加入 1 步控制延迟 |
