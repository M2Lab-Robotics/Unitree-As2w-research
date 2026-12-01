# Unitree-As2w-research

M2Lab 的宇树 AS2W 轮足机器人运动控制项目。从现有 URDF 和网格开始，逐步完成模型验证、强化学习训练、MuJoCo 验证和实机部署。

## 当前进度：第 1 步，确认模型与参考版本

已保留原始 `as2w_model/`，增加无需额外依赖的模型静态检查。当前还没有 AS2W 训练任务、已训练策略或实机控制程序。

```bash
git clone https://github.com/M2Lab-Robotics/Unitree-As2w-research.git
cd Unitree-As2w-research
python3 scripts/check_model.py
```

检查程序只读取文件，不连接机器人、不修改模型，不需要 ROS、Isaac Lab、MuJoCo 或激活特定环境。通过静态检查不代表模型动力学或实机映射已验证。

## 目录

```text
as2w_model/            原始 URDF 与 STL 网格
docs/model.md         模型清点、关节顺序和待确认事项
scripts/check_model.py 模型静态检查入口
references.lock.json  本次参考的上游提交与具体文件
```

## 参考项目

- [fan-ziqi/robot_lab](https://github.com/fan-ziqi/robot_lab)：学习机器人资产、Go2W 轮足任务、观测/动作和 PPO 训练配置的组织方式。
- [fan-ziqi/rl_sar](https://github.com/fan-ziqi/rl_sar)：学习策略配置、关节映射、状态机、MuJoCo 验证和实机部署结构。

具体参考版本见 [references.lock.json](references.lock.json)。这两个仓库放在本仓库外部；当前仅记录参考版本，没有复制上游实现。后续如引入上游代码，应保留原版权与许可证声明。

本机已克隆的 robot_lab 是 3.0.0，文档对应 Isaac Lab 3.0.0、Python 3.12，默认说明采用 uv。当前 rl_sar 文档注明 Python 版本暂停维护。这些是参考版本的现状，不表示本项目已安装训练环境或改用 C++；训练环境与 Python 部署方案在对应步骤单独验证。

## 按步骤推进

1. **模型基础（当前）**：检查 URDF、网格、关节树、质量和限位，记录参考提交。
2. **本机模型验证**：导入并可视化模型，核对轴向、初始姿态、碰撞和浮动基座，建立最小 MuJoCo 场景。
3. **服务器训练适配**：确认服务器硬件和软件版本，参考 robot_lab 的 Go2W 任务建立 AS2W 资产与任务，先跑零动作检查再训练。
4. **策略与仿真对齐**：固定观测、动作、归一化、关节顺序和周期，用实际部署推理代码完成 sim-to-sim 验证。
5. **实机适配**：确认 AS2W 交付接口与电机映射，再分阶段接入 Python SDK 和控制权切换。

每一步验证后单独提交到 GitHub。笔记本负责开发、CPU 仿真和部署；训练环境建立在服务器。本项目不依赖另一个 `as2wresearch` 工程，后续只添加当前步骤需要的文件。
