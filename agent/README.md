# Codex 与 Antigravity 协作规范

本目录用于规范 **Codex** 与 **Antigravity** 在 `Unitree-As2w-research` 项目中的联合方案设计、交叉评审、共识定稿与分工执行。后续所有跨 Agent 协作任务默认遵循本规范。

---

## 1. 目录结构与写入边界

```text
agent/
├── README.md          # 本协作规范（双方共同遵守；重大变更需双方确认）
├── codex/             # Codex 专属区：独立提案、交叉评审意见、复核笔记
├── antigravity/       # Antigravity 专属区：独立提案、交叉评审意见、复核笔记
└── consensus/         # 共识定稿区：双方合并后的可执行方案、实施口径与验收状态
```

**写入红线**：
1. **各自写各自目录**：`agent/codex/` 仅由 Codex 编写与维护，`agent/antigravity/` 仅由 Antigravity 编写与维护，禁止直接改写对方私有文件。
2. **禁止冒名归档**：如确需临时归档对方在对话中的历史发言，必须在文首显式注明“来源归属与未审阅声明”，不得替代对方正式提案。
3. **共识区共同维护**：`agent/consensus/` 中的文档必须整合双方观点并记录复核意见，不得绕过另一方直接标为“已达成共识”。

---

## 2. 命名、路径与文档头部约定

1. **统一命名（小写 kebab-case）**：同一主题 `<topic>` 保持一致前缀，禁止混用下划线与连字符导致重复文件。
   - 独立提案：`agent/<agent>/<topic>-proposal.md`
   - 多轮评审：`agent/<agent>/<topic>-review-r<N>.md`
   - 共识方案：`agent/consensus/<topic>-v<N>.md`（已启动训练或进入编码的旧版共识不静默覆盖，重大变更升级为 `v2`）
2. **统一相对链接**：文档内引用仓库源码或同级文档一律使用相对路径（如 `../../training/loco_rl/algorithms/ppo.py#L214`、`../codex/cts-proposal.md`），保证在不同环境与编辑器中均可跳转。
3. **共识文档标准头部**：每份 `agent/consensus/<topic>-v<N>.md` 顶部包含以下元信息：

```markdown
> **主题**：<topic> · **版本**：v1 · **状态**：Draft | Under Review | Agreed | In Progress | Done
> **日期**：YYYY-MM-DD
> **来源**：[Codex 提案](../codex/<topic>-proposal.md) · [Antigravity 提案](../antigravity/<topic>-proposal.md)
> **签字记录**：Antigravity (已确认/待复核) · Codex (已确认/待复核)
```

---

## 3. 标准五步协作流程

### Step 1：独立提案（避免锚定偏见）
- 接到新研究/工程任务后，双方先各自查阅仓库源码、硬件条件与文献，在己方目录撰写 `<topic>-proposal.md`。
- 提案必须明确给出：
  1. **核心问题**：本轮要验证或解决什么具体问题；
  2. **技术方案**：网络/算法/观测维度/代码触点；
  3. **算力预算与风险**：卡型、卡数、环境数、步数预算及显存/收敛风险；
  4. **待对齐问题**：列出 3–5 个希望对方重点复核的争议或边界点。

### Step 2：交叉评审与源码核验
- 阅读对方提案时，**必须亲自核对仓库代码、张量维度、时间索引、多卡通信和部署契约**，不得凭记忆背书或盲从假设。
- 重点审查五类高频隐患：论文复现口径偏差、时间步/样本索引错位、多卡梯度/指标同步遗漏、实验变量耦合、评测指标与采样覆盖盲区。

### Step 3：起草共识稿（`consensus/<topic>-v1.md`）
- 由一方（或用户指定主笔）综合双方优势起草 `consensus/<topic>-v1.md`，状态设为 `Under Review`。
- 文档须清晰区分：**已达成一致的默认配置**、**留作后续单变量消融的可选开关**、**分阶段代码改动清单**、**离线单测与短跑验收门槛**。

### Step 4：对端复核与补充实施口径（Sign-off）
- 另一方逐项复核共识稿：直接修正细微笔误，在文末新增“实施口径与复核记录”补充工程边界条件、数值细节与反例测试，并将头部状态更新为 `Agreed`（双方签字）。
- 只有进入 `Agreed` 状态（或用户明确拍板）后，才允许进入正式编码或长程 GPU 训练。

### Step 5：分工执行与结果回写
- **并行开发防冲突**：若双方共同编码，须在共识稿中明确**文件所有权表**（同一时间同一源码文件只能由一方编辑）；推荐采用“一方主实现 + 另一方写单测/评测脚本/做代码审查”的互补模式。
- **阶段门禁**：任何长程训练必须先过 `CPU 单元测试` $\to$ `20~50 轮 Smoke Test（验显存/FPS/多卡同步/日志曲线）`，通过后再启动全量训练。
- **实测回写**：实验完成后，将实测显存、累计环境步数、基准评测表与结论回写到共识文档或 `docs/experiments/`，严禁将预期写成结论。

---

## 4. 共同遵守的技术与科研底线

1. **原版复现与创新严格解耦**：先建立干净、可解释的 Baseline，再坚持**单变量消融**，不把多个未验证改动打包进同一组训练。
2. **预算与指标口径透明**：所有对照必须标明**累计环境步数**（`iterations × num_gpus × num_envs_per_gpu × num_steps_per_env`）；涉及 Teacher-Student 的任务，Teacher 指标仅用于诊断，最终胜负只看纯 Student 推理与部署表现。
3. **不破坏既有契约**：未经共识明确批准，不得破坏 57 维本体观测顺序、16 维动作映射、ONNX 导出数值一致性与既有离线回归测试。
4. **必须包含反例与失效诊断**：设计方案不仅写正向目标，还须写明失败诊断指标（如表征塌缩、梯度隔离失效、接触前后动作差）与反例测试（如重置边界、越界、未完全过阶等）。

---

## 5. 分歧仲裁规则

| 分歧类型 | 仲裁依据 |
|---|---|
| **事实类分歧**（源码逻辑、观测切片、论文公式、硬件规格） | 以仓库源码实测与原论文原文为准，举证清晰者定案 |
| **工程/超参取舍**（默认归一化、样本范围、网络宽度等） | 优先选择“最贴近原论文 / 假设最少 / 改动最小 / 易于回退”的方案作为默认值，另一方案保留配置开关留待消融 |
| **战略或高算力决策**（是否重构部署契约、是否投入多卡长训） | 在共识稿中并列给出各方案的收益、风险与算力成本，交由用户最终拍板 |

---

## 6. 当前活跃主题索引

| 主题 | 状态 | 共识文档 | 来源提案 |
|---|---|---|---|
| V4 感知运动控制 · Perceptive CTS | `Under Review`（反重力待定稿） | [v3 当前稿](consensus/cts-v4-perceptive-v3.md) | [Codex](codex/cts-v4-perception-proposal.md) · [Antigravity](antigravity/cts-v4-perceptive-proposal.md) |
| CTS v2 纯本体盲走与主动越阶 | `In Progress`（A0/A1 已接入，待双卡短训） | [cts-v2-gait-v1.md](consensus/cts-v2-gait-v1.md) | [Codex](codex/cts-v2-proposal.md) · [Antigravity](antigravity/cts-v2-gait-proposal.md) |
| AS2W CTS Baseline（v1） | `Agreed`（待启动 Phase 0） | [cts-v1.md](consensus/cts-v1.md) | [Codex](codex/cts-proposal.md) · [Antigravity](antigravity/cts_design_proposal.md) |
