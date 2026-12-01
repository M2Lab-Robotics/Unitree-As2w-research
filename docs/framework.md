# 源码集成与模块职责

## 实际文件放入本仓库

本项目已撤销先前的 Git 子模块方案，改为选择需要的源码直接复制并适配。运行不需要相邻的三个上游仓库。

| 来源 | 采用内容 | 本地位置 |
|---|---|---|
| LocoWheeledLegged `015b823` | PPO/runner/网络/存储、训练回放入口、奖励、动作滤波、地形、机器人配置、遥控器与 actor 定义 | `training/loco_rl/`、`training/as2w_tasks/`、`training/scripts/`、`deploy/common/` |
| robot_lab `26acb22` | 轮关节位置屏蔽函数，以及腿位置/轮速度分组方式 | `training/as2w_tasks/mdp/robot_lab_observations.py`；资产与动作配置中应用腿轮分组 |
| rl_sar `376d42c` | robot_lab 部署配置结构、观测项顺序、关节映射与动作尺度表达方式 | `deploy/configs/as2w.yaml`，运行时实际读取 |

新增的 `deploy/common/runtime.py`、两个部署入口及导出入口负责将所选模块接起来，并针对 AS2W 适配。rl_sar 当前的 C++ 控制器没有复制进 Python 运行链路，也没有声称它提供了本项目的 Python MuJoCo 后端。

逐个复制文件的上游路径、源文件 SHA256 与集成后的 SHA256 记录在 `docs/imported-files.json`；准确提交记录在 `references.lock.json`。

## 明确的适配

- 将 LocoWheeledLegged 的任务包改为本地 `as2w_tasks`，保留 `loco_rl` 算法实现与文件原有版权声明。
- Go2W 模型引用改为厂家 AS2W URDF，关节名去除 `_joint` 后缀，机身名改为 `base_link`。
- 基线采用 57 维无历史观测、16 维动作；没有直接沿用 LocoWheeledLegged 的多帧观测。其旧检查点不能直接用于此基线。
- 改为平地任务、TensorBoard 日志和无执行器延迟的初始配置，部分域随机化暂关闭。
- 统一原始动作、EMA/IIR 滤波、目标缩放和限幅的顺序。Isaac Lab 的 `clip` 是对处理后的目标限幅，训练任务已据共享配置换算，避免小腿目标错误截到 -1rad。
- MuJoCo 与实机共用同一个 Python 策略运行时；各自仅负责状态来源与指令落点。
- sim-to-real 使用 AS2W 已接收状态对应的 `unitree_hg` 消息结构，但具体电机模式、索引和控制权流程仍待交付资料核实。

## 版权与许可记录

复制文件保留原有声明。robot_lab、rl_sar 的 Apache-2.0 文本与 RSL-RL 的 BSD-3-Clause 文本放在 `licenses/`。LocoWheeledLegged 当前根目录没有独立 LICENSE，其中部分文件带有原项目版权/许可标识；这里只如实记录其来源，不将这些文件统一重新许可。后续对外分发时需核实其未明确声明部分的许可范围。

## 当前边界

代码集成与本地合成模型测试已完成，不等于训练和实机通过。已补服务器固定版本安装入口，GPU实际验收待进行；当前无训练好的 AS2W 权重、无真实硬件闭环验收。模型查看使用 MuJoCo 场景；早期 scripts/ 脚本已删除。
