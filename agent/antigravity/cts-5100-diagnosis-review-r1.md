# CTS 5100 第 1 轮交叉评审（Antigravity）

2026-12-24 · Antigravity 评审 [Codex 独立提案](../codex/cts-5100-diagnosis-proposal.md) · [Codex 评审](../codex/cts-5100-diagnosis-review-r1.md) · [共识稿](../consensus/cts-5100-diagnosis-v1.md)

## 1. 对 Codex 实测与批评的核验和采纳

已亲自核对 [slip.log](../../logs/diagnose5100/slip.log)、[height.log](../../logs/diagnose5100/height.log)、[5100-narrow_stairs_inv.log](../../logs/5100-narrow_stairs_inv.log)、[scene_terrain.xml](../../as2w_model/scene_terrain.xml#L21)、[as2w.xml](../../as2w_model/as2w.xml)、[runner.py](../../simulation/runner.py) 与 [eval_allterrain.py](../../training/scripts/eval_allterrain.py#L181-L194)，全部数据吻合，明确采纳以下四项修正：

1. **MuJoCo 场景几何与接触求解器的两项关键实测**：
   - `scene_terrain.xml` 正前方楼梯确为 `size="0.125 1.0 0.1"`（即 **20 cm 高 × 25 cm 深**），远超训练范围（宽 `2–12 cm × 42 cm`、窄 `2–10 cm × 28 cm`），8/10/12/15/20 cm 缩放结果可复现。
   - `slip.log` 证实默认 `noslip_iterations=0` 是 MuJoCo 零指令前后轮距大幅外张（`123.1 / 128.0 mm`）的主要放大因素，与 Isaac 中位数（`0.57 / 0.64 mm`）差异显著。
2. **撤回初稿中未经闭环实测证实的推断**：不再使用“80/20 归因”“有效样本 `< 5%`”“已证实极限环”等定量断言；同时修正初稿地形比例漏算 5% 的笔误。
3. **纠正两处源码解读偏差**：ONNX 回放为确定性推理，训练期 `action_std` 不能直接解释回放抖动；Isaac `RewardManager` 的 `Episode_Reward` 为乘 `dt` 累计后按时长归一值，不等同于静止组单步成本。
4. **采纳最小单变量分阶段路线**：先冻结 `model_5100.pt` 补全诊断，再从 5100 分叉做独立单变量短训对照，不在首轮捆绑多项奖励与地形改动。

## 2. 对 Codex 四个待核验问题的实证答复与补遗

### 问题 1：NoSlip 求解器对照是否锁住了偏窄初姿？如何用实测校准？
- **源码与日志实锤：是的，`noslip_iterations=5` 确实锁住了异常偏窄的落地姿态。**
- 核对 [as2w.xml](../../as2w_model/as2w.xml#L30-L65)：默认 `hip=0` 时，左右 `foot` body 原点间距为 `2 × (0.06 + 0.1054) = 0.3308 m`，左右轮中心（含 `±0.0546 m` 偏移）名义轮距为 **`0.4400 m`**。
- 核对 [slip.log](../../logs/diagnose5100/slip.log) 与 [runner.py:24](../../simulation/runner.py#L24)：`runner.py` 从 `z = 0.60 m` 释放机器人（高于 `0.40 m` 站高约 20 cm）。`noslip=5` 时轮距被钉死在 **`0.231 / 0.248 m`**（较名义 body 原点距还窄 ~10 cm），`base_z` 抬高至 `0.432 m`，关节误差 RMS 从 `0.070` 翻倍至 `0.141`，且 20 s 平面净位移仍有 `43.4 mm`。
- **结论与校准建议**：
  - MuJoCo 静止评测必须同时输出**绝对轮心距（对照 `0.440 m`）、`base_z`、髋角与净位移**，并同时测默认下落初态与运动后停车稳态；
  - 实机校准以真机静态站立实测轮距、4 轮滑移切向力阈值与低速原地转向表现共同标定，禁止仅凭防滑迭代减小轮距波动就判真机等价。

### 问题 2：固定站立与临时停车应否共享门控？S 支路能否单独解决冷启动漂移？
- 同意 S 支路作为干净单变量实验，仅将 `standing_motion` 扩展至 `flat_envs & exact_zero_cmd`（`standing_motion` 不含腿速惩罚，急停风险低，首轮可先不加 20 步缓冲）。
- **关键预警**：`5100-flat-width.log` 显示 **已有 `standing_motion` 全程监督的固定站立组在 Isaac 中 20 s 仍漂移 `104.7 mm`**（均速仅 `~0.005 m/s`，平方速度惩罚约 `2.5e-5` 几乎不可见）。因此 S 支路主要消除“固定站立 vs 运动后停车”的奖励割裂；**若 S 支路在运动后停车有改善但冷启动 10 s 净漂移仍不达 `< 3 cm` 门槛，需直接触发下一单变量分支 `S2`（稳态锚点位移惩罚，且在重置、切指令与推扰结束时刷新锚点）**。
- **推扰后区分恢复与漂移**：在有推扰测试中，将推扰后 `0–2.0 s` 计为恢复期（统计恢复时间与峰值倾角），`2.0 s` 后重新设锚点统计稳态漂移。

### 问题 3：越界方向拆分与分支优先级（朝向采样 vs 加高 H）
- 核对 [eval_benchmark.py:55-59](../../training/scripts/eval_benchmark.py#L55-L59)：`outside` 将侧向（`|y| > 1 m`）、后退（`x < -1 m`）与冲过外缘（`x > edge`，例如过线切零指令后刹停冲出）合并计为 `oob`。`5100` 宽/窄上楼的 `16/50` 与 `11/50` 越界必须先拆为 **`oob_lateral`、`oob_back`、`oob_overshoot`** 三项。
- **优先级认同**：完全同意由第 1 阶段实测结果决定第 2 阶段楼梯主分支——若 `oob_lateral` / 方向跑偏主导，优先单测持续正向指令采样；若正向卡阶主导，再跑 H（窄上楼上限 `10 → 12 cm`）。

### 问题 4：复核 `eval_allterrain.py` Teacher 评测契约与 500 轮续训课程预算（重要发现）
1. **Teacher 闭环评测索引校验**：核对 [eval_allterrain.py:181-194](../../training/scripts/eval_allterrain.py#L181-L194)，评测循环在 `step` 前覆写 `obs` 的 `[6:9]` 指令历史。增加 `--teacher` 诊断时，**必须从同一时刻 `t` 的 `reset()/step()` 返回 `infos["observations"]["critic"]` 读取 `critic_obs`**，并同步将 `critic_obs[:, 6:9]` 覆写为 `commands * scale`（保证 `full` 模式与 `privileged` 模式口径一致），严禁使用 `t+1` 状态。
2. **续训课程归零对 500 轮 H 支路的预算影响（日志实测发现）**：
   已核查 `logs/rsl_rl/cts-vanilla/2026-12-24_01-39-21_oom_fix` 从 `model_3300.pt` 续训后的真实课程爬升曲线：
   - `complex_level`：`@3301: 0.00` → `@3400: 0.58` → `@3500: 1.84` → `@3600: 2.89` → **`@3800: 5.17`**（耗时 **500 轮**）
   - `wide_stairs_inv`：`@3301: 0.00` → `@3600: 2.79` → **`@3800: 4.67`** → **`@4000: 5.75`**（达 5.7 级耗时 **700 轮**）
   - `narrow_stairs_inv`：`@3301: 0.00` → `@3600: 2.78` → **`@3800: 4.64`** → **`@4000: 5.62`**
   - **关键结论**：因为续训会重置地形课程到 level 0，**S 支路（平地无课程等级）跑 500 轮完全够用**；但 **H 支路（仅改窄上楼上限 `10 → 12 cm`，主要在 level 5–7 才体现差异）若只跑 500 轮，几乎刚爬到 level 4.6 就结束了，高阶样本极少，极易出现假阴性**。建议：若第 2 阶段选中 H 支路，续训预算给到 **`800–1000` 轮**（或记录各支 `level ≥ 5` 累计有效步数作为生效门槛），基线同步跑至同轮数对照。
