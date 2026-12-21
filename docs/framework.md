# 源码集成与模块职责

## 从一次实验读懂代码

1. [as2w.py](../as2w.py) 读取 [实验配置](../experiments/README.md)，把多卡（`--gpus N`）与续训参数传给单卡或多卡训练脚本，并在 `train / play` 时自动注入 `.deps/host-libs` 与 `.deps/runtime`。
2. [train.py](../training/scripts/train.py) 创建 Isaac Lab 环境、选择 PPO runner，按实验名保存运行记录和配置快照。
3. [export_policy.py](../training/scripts/export_policy.py) 使用训练网络定义和本次快照，生成同一目录下的 ONNX、YAML、JSON。
4. [MuJoCo 主循环](../simulation/runner.py) 负责场景、物理步和键盘。策略提供 `step` 生成关节目标，`reset` 清空策略状态。单帧和外部 HIMLoco 各用自己的推理入口。
5. [实机入口](../deploy/README.md) 独立启动，C++ 读取经过校验的 AS2W 单帧策略。

## 源码来源

本项目已撤销先前的 Git 子模块方案，改为选择需要的源码直接复制并适配。运行不需要相邻的三个上游仓库。

| 来源 | 采用内容 | 本地位置 |
|---|---|---|
| LocoWheeledLegged `015b823` | PPO/runner/网络/存储、训练回放入口、奖励、动作滤波、地形、机器人配置、遥控器与 actor 定义 | `training/loco_rl/`、`training/as2w_tasks/`、`training/scripts/`、`deploy/common/` |
| robot_lab `26acb22` | 轮关节位置屏蔽函数，以及腿位置/轮速度分组方式 | `training/as2w_tasks/mdp/robot_lab_observations.py`；资产与动作配置中应用腿轮分组 |
| rl_sar `376d42c` | robot_lab 部署配置结构、观测项顺序、关节映射与动作尺度表达方式 | `deploy/configs/as2w.yaml`，运行时实际读取 |

`deploy/common/config.py` 统一训练和部署的配置校验；`deploy/common/runtime.py` 负责 Python 策略推理。MuJoCo 入口位于 `simulation/`，Python SDK 参考部署位于 `deploy/python/`，导出入口位于 `training/scripts/`。rl_sar 当前的 C++ 控制器没有复制进 Python 运行链路，也没有声称它提供了本项目的 Python MuJoCo 后端。

逐个复制文件的上游路径、源文件 SHA256 与集成后的 SHA256 记录在 `docs/imported-files.json`；准确提交记录在 `references.lock.json`。

## 明确的适配

- 将 LocoWheeledLegged 的任务包改为本地 `as2w_tasks`，保留 `loco_rl` 算法实现与文件原有版权声明。
- 单卡与多卡使用 `training/loco_rl/` 中同一个 Runner 和 PPO；多卡（`--gpus N` / `--nproc N`）启用跨进程统计、梯度同步和日志汇总，实现位于 `training/loco_rl/distributed.py`。`PPO` 默认取消 Critic 硬截断，单/多卡 `load()` 统一从 `iter + 1` 续训并支持 `--reset_optimizer`。
- 在 57 维无历史 MLP 基线之外，阶段性实验新增了六帧历史编码网络 `HistoryActorCritic` 与独立优化估计器的 `RoughActorCritic`（支持 Isaac Lab 与 Python MuJoCo 回放）；实机 `deploy/` C++ 部署链路仍保持已验证的 57 维单帧 MLP 契约。
- Go2W 模型引用改为厂家 AS2W URDF，关节名去除 `_joint` 后缀，机身名改为 `base_link`。
- 基线采用 57 维无历史观测、16 维动作；没有直接沿用 LocoWheeledLegged 的多帧观测。其旧检查点不能直接用于此基线。
- 采用平地任务与 TensorBoard 日志；当前域随机化和执行器延迟范围以 `docs/training.md` 和任务配置为准。
- 统一原始动作、EMA/IIR 滤波、目标缩放和限幅的顺序。Isaac Lab 的 `clip` 是对处理后的目标限幅，训练任务已据共享配置换算，避免小腿目标错误截到 -1rad。
- MuJoCo 与实机共用同一个 Python 策略运行时；各自仅负责状态来源与指令落点。
- sim-to-real 使用 AS2W 已接收状态对应的 `unitree_hg` 消息结构，但具体电机模式、索引和控制权流程仍待交付资料核实。

## 版权与许可记录

复制文件保留原有声明。robot_lab、rl_sar 的 Apache-2.0 文本与 RSL-RL 的 BSD-3-Clause 文本放在 `licenses/`。LocoWheeledLegged 当前根目录没有独立 LICENSE，其中部分文件带有原项目版权/许可标识；这里只如实记录其来源，不将这些文件统一重新许可。后续对外分发时需核实其未明确声明部分的许可范围。

## 当前边界

平地训练、策略导出与 MuJoCo Sim2Sim 已有团队验收记录；双卡同步 PPO 已通过双 RTX 3090 短测、恢复与导出检查，尚不代表双卡策略长期收敛验收。复杂地形与真实硬件闭环仍待验证。最新范围见 README 和 `docs/experiments/`；模型查看使用 MuJoCo 场景，早期 scripts/ 脚本已删除。
