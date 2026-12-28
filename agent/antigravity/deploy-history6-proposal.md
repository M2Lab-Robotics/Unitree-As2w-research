# Antigravity 提案 · `deploy/` 工具简化与 6 帧历史观测适配

> **主题**：`deploy-history6` · **撰写方**：Antigravity · **阶段**：Step 1（实施提案，供 Codex 执行）  
> **日期**：2026-12-24  
> **核查源码**：[inference_runtime.hpp](../../deploy/cpp/inference_runtime.hpp) · [inference_runtime.cpp](../../deploy/cpp/inference_runtime.cpp) · [policy.hpp](../../deploy/cpp/policy.hpp) · [policy.cpp](../../deploy/cpp/policy.cpp) · [control.cpp](../../deploy/cpp/control.cpp) · [shadow.cpp](../../deploy/cpp/shadow.cpp) · [runtime.py](../../deploy/common/runtime.py) · [config.py](../../deploy/common/config.py) · [sim_to_real.py](../../deploy/python/sim_to_real.py) · [remote_switcher.py](../../deploy/remote_switcher.py) · [export_policy.py](../../training/scripts/export_policy.py) · [vec_env.py](../../training/as2w_tasks/vec_env.py) · [control_test.cpp](../../tests/cpp/control_test.cpp) · [test_deployment.py](../../tests/test_deployment.py) · [as2w.yaml](../../deploy/configs/as2w.yaml)

核心原则：**不放松任何现有实机安全护栏、不破坏旧 57 维平地策略和 `.deps/start-sim2real.sh` 兼容性**，在此前提下同时补齐 6 帧历史观测并大幅简化使用方式。

---

## 1. 现状痛点

1. **C++ 推理链硬编码 57 维**：[inference_runtime.cpp](../../deploy/cpp/inference_runtime.cpp) 写死输入必须是 `[1, 57]`；[policy.cpp](../../deploy/cpp/policy.cpp) 未读取 `policy.json` 的历史元数据，也没有 6 帧滑动缓冲。
2. **Python 实机入口人为锁死历史策略**：[runtime.py](../../deploy/common/runtime.py) 已实现 6 帧滑窗，但默认 `allow_history=False` 拒绝非 MuJoCo 调用，导致 [sim_to_real.py](../../deploy/python/sim_to_real.py) 不能跑 6 帧策略；且切入 RL 时未显式调 `runtime.reset()`。
3. **命令行过于冗长、校验重复**：每次都要同时传 `--policy .../policy.onnx --config .../policy.yaml --hardware ...`；[remote_switcher.py](../../deploy/remote_switcher.py) 与 [sim_to_real.py](../../deploy/python/sim_to_real.py) 重复写了 DDS / `sim_only` 校验；C++ 编译和本地双进程仿真需要记很长的命令。

---

## 2. 部分 A：6 帧历史观测适配方案（自动兼容 1 帧 57 维 & 6 帧 342 维）

### 2.1 统一契约（不要改 `as2w.yaml` / `policy.yaml` 结构）

- 保持 [as2w.yaml](../../deploy/configs/as2w.yaml) 与导出 `policy.yaml` 的单帧契约不变（`num_observations: 57`、`observations_history: []`），避免破坏 `config_sha256` 和所有旧导出策略。
- 以 [export_policy.py](../../training/scripts/export_policy.py) 已生成的同目录 `policy.json` 作为唯一真相源（参考本次导出的 [policy.json](../../policies/cts-v2-step-a1/2026-12-24_07-17-47_smoke_a1/29/policy.json)）：
  - **单帧策略**：`history_frames` 缺省为 `1`，`inputs = 57`。
  - **6 帧历史策略（CTS / HIMLoco）**：必须同时满足：
    - `history_frames == 6`（与 `HISTORY_FRAMES` 一致）
    - `history_order == "newest_to_oldest"`（与 [vec_env.py](../../training/as2w_tasks/vec_env.py) 的 `obs.flip(1).flatten(start_dim=1)` 对齐，最新帧在 `[0..56]`）
    - `history_initialization == "repeat_first_frame"`（首帧复制填满 6 槽，且首帧 `previous_action = 0`）
    - `inputs == 57 * history_frames`（即 `342`）
- 缺失或不符合上述任一字段时，Python 与 C++ 必须**直接报错拒绝加载**，禁止静默猜测顺序。

### 2.2 C++ 推理与策略层改造

- **[inference_runtime.hpp](../../deploy/cpp/inference_runtime.hpp) & [inference_runtime.cpp](../../deploy/cpp/inference_runtime.cpp)**：
  - `ONNXModel(const std::string& path, size_t expected_inputs)`：移除硬编码 `57`，严格校验 ONNX 输入为 `float32 [1, expected_inputs]`、输出为 `float32 [1, 16]`；`forward()` 校验 `input.size() == expected_inputs_`；暴露 `size_t input_size() const`。
- **[policy.hpp](../../deploy/cpp/policy.hpp) & [policy.cpp](../../deploy/cpp/policy.cpp)**：
  - 构造时从 `policy.json` 读取并校验 `history_frames`、`inputs`、`history_order`、`history_initialization`，用 `57 * history_frames_` 构造 `ONNXModel`。
  - 新增成员 `int history_frames_ = 1`、`std::vector<float> history_`、`bool history_initialized_ = false`，并暴露 `history_frames()` 和 `input_size()`。
  - `Policy::reset()`：清零 `previous_`、`filtered_`、`history_`，并将 `history_initialized_ = false`（确保 warm-up 之后，以及 `RLFSMStateRLLocomotion::Enter() -> InitRL()` 每次切入/重入 RL 时，都不会残留旧帧）。
  - `Policy::step(...)`：
    1. 按现有严格顺序构造 57 维当前帧 `frame`（先 clip 再 scale）；
    2. 若 `history_frames_ == 1`：直接送入 `model_->forward`；
    3. 若 `history_frames_ > 1`：
       - `!history_initialized_` 时将 `frame` 重复拷贝 `history_frames_` 次填满 `history_` 并置位 `history_initialized_ = true`；
       - 否则用 `std::copy_backward` 将旧帧整体右移 57 位，把最新 `frame` 写入 `history_[0..56]`；
       - 将 `history_`（342 维）赋给 `output.observation` 并送入 `model_->forward`。
- **[control.cpp](../../deploy/cpp/control.cpp) & [shadow.cpp](../../deploy/cpp/shadow.cpp)**：
  - 在 `[SUMMARY]` JSON 中增加 `history_frames` 和 `input_size`，方便现场核对加载的是 1 帧还是 6 帧策略。

### 2.3 Python 侧同步打通

- **[runtime.py](../../deploy/common/runtime.py)**：
  - 默认允许校验通过的 6 帧历史策略（`allow_history=True` 默认值或保留参数兼容旧调用方，移除 `"History policies require the MuJoCo runtime"` 阻断）。
- **[sim_to_real.py](../../deploy/python/sim_to_real.py)**：
  - 按 `A` 正式启用 RL 策略的瞬间显式调用 `runtime.reset()`（与 C++ `RLFSMStateRLLocomotion::Enter()` 保持完全一致）；
  - `[SUMMARY]` 增加 `history_frames` 和 `input_size`。

---

## 3. 部分 B：简化 `deploy/` 使用体验

### 3.1 支持“策略目录（Bundle）”自动解析，去掉重复校验

- **Python 公共模块**（放在 [config.py](../../deploy/common/config.py) 或新增 `deploy/common/bundle.py`）：
  - `resolve_policy_bundle(policy_or_dir, config=None)`：
    - 传入导出目录（如 `policies/cts-v2-step-a1/.../29`）→ 自动定位同目录 `policy.onnx`、`policy.yaml`、`policy.json`；
    - 只传 `--policy .../policy.onnx` 省略 `--config` → **自动取同目录 `policy.yaml`**（不再错误回退到仓库默认 `deploy/configs/as2w.yaml`）；
    - 显式传入 `--config` 时保持兼容。
  - `validate_dds_target(interface, hw, *, sim_bridge, domain_id)`：把 [remote_switcher.py](../../deploy/remote_switcher.py) 和 [sim_to_real.py](../../deploy/python/sim_to_real.py) 重复的网口 / domain / `sim_only` 安全校验收口成一处。
- **C++ 侧**（在 [policy.hpp](../../deploy/cpp/policy.hpp) 提一个小 helper，供 [control.cpp](../../deploy/cpp/control.cpp)、[shadow.cpp](../../deploy/cpp/shadow.cpp) 复用）：
  - `--policy` 同时接受目录或 `.onnx` 文件；省略 `--config` 时自动补全同目录 `policy.yaml`（显式 `--config` 仍完全兼容）。

### 3.2 新增统一简洁入口 `deploy/cli.py`

所有子命令支持 `--dry-run`（只打印真实底层命令），默认实机硬件配置自动查找 `deploy/configs/hardware.local.yaml`（不存在则报错提示从模板核验）：

| 子命令 | 作用 | 示例 |
| --- | --- | --- |
| `build` | 自动探测 `.deps/unitree_sdk2`、`.deps/onnxruntime-*`、`.deps/cpp_downloads/*` 并编译 `.deps/build-cpp` | `.venv/bin/python deploy/cli.py build` |
| `check <bundle>` | 离线体检策略三件套（SHA256、`history_frames`、维度），若已编译顺带跑 `as2w_control_test` 并校验 Python/C++ 前向一致性 | `.venv/bin/python deploy/cli.py check policies/.../29` |
| `sim-dds <bundle>` | 一键拉起本地隔离的 `as2w_sim_bridge`（`lo` + 非零 domain）+ `as2w_control --sim-bridge` 双进程闭环验收 | `.venv/bin/python deploy/cli.py sim-dds policies/.../29` |
| `shadow <bundle>` | 封装 `as2w_shadow` 只读影子推理（零发力） | `.venv/bin/python deploy/cli.py shadow policies/.../29 --interface enp131s0` |
| `switch <bundle>` | 封装 `remote_switcher.py` 遥控器一键待机/切入 RL | `.venv/bin/python deploy/cli.py switch policies/.../29` |
| `run <bundle> --stage hold\|air\|ground` | 封装阶段 ②/③/④ 的安全参数预设（`--execute --takeover --hold-current --control-mode pd` + 自动时间戳 `--trace` 路径） | `.venv/bin/python deploy/cli.py run policies/.../29 --stage air --seconds 15 --policy-seconds 5` |

- 原有底层入口（`as2w_control`、`as2w_shadow`、`remote_switcher.py`、`deploy/python/sim_to_real.py`、`.deps/start-sim2real.sh`）**全部保留并向后兼容**。

---

## 4. 关键避坑点

1. **不要改动安全边界**：`as2w_shadow` 绝不能引入任何 `LowCmd` 发布器；实机模式拒绝 `lo` 与 `sim_only: true`；`--sim-bridge` 锁定 `lo` + 非零 `domain_id` + `sim_only: true`；所有配置校验必须在初始化 DDS 之前完成。
2. **不要改 `as2w.yaml` 的 `num_observations` / `observations_history`**：否则 `config_sha256` 会变，导致已有导出策略全部校验失败。
3. **测试必须覆盖非零权重的 6 帧模型**：[test_deployment.py](../../tests/test_deployment.py) 里的合成 ONNX 权重目前是全 0，无法暴露历史帧排布顺序错误（如 `oldest_to_newest` 写反）；新增测试必须使用**不同帧权重不同**的合成 342 维 ONNX（或真实导出模型），逐帧比对 Python 与 C++ 的 `observation`、`raw_action`、`q_des`、`dq_des`（误差 `< 1e-5`）。
4. **C++ `control_test.cpp` 兼容两种维度**：[control_test.cpp](../../tests/cpp/control_test.cpp) 第 45 行目前检查 `i=41..56`，适配后应同时测试 1 帧（57 维）与 6 帧（342 维，含 `repeat_first_frame`、滑窗顺序 `newest_to_oldest`、以及 `GetDown -> Passive -> GetUp -> RLLocomotion` 重入重置历史）。

---

## 5. 验收清单

1. **Python 单元测试全绿**：`.venv/bin/python -m pytest tests -q -m "not sdk"`（覆盖 1 帧 & 6 帧契约、非法 metadata 拒绝、`resolve_policy_bundle`、`deploy/cli.py --dry-run`、`sim_to_real` 切入重置）。
2. **C++ 编译与单测通过**：`deploy/cli.py build` 通过，`as2w_control_test` 同时通过 1 帧策略和本次刚导出的 6 帧 CTS 策略 [policies/cts-v2-step-a1/2026-12-24_07-17-47_smoke_a1/29](../../policies/cts-v2-step-a1/2026-12-24_07-17-47_smoke_a1/29)。
3. **Python ↔ C++ 6 帧逐帧等价**：相同 10 步实测/合成状态序列下，C++ `Policy::step` 与 Python `PolicyRuntime.step` 输出差异 `< 1e-5`。
4. **本地 DDS 双进程闭环通过**：用 `deploy/cli.py sim-dds policies/cts-v2-step-a1/2026-12-24_07-17-47_smoke_a1/29` 跑通 6 帧策略的 C++ 双进程仿真，确认 `[SUMMARY]` 中 `history_frames == 6`、`input_size == 342`、`crc_errors == 0` 且有限无报错。
5. **文档同步更新**：精简更新 [deploy/README.md](../../deploy/README.md) 与 [docs/sim2real.md](../../docs/sim2real.md) 中的快速命令与 6 帧说明。
