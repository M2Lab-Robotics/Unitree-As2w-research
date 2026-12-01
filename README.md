# Unitree-As2w-research

M2Lab 的宇树 AS2W 轮足机器人运动控制项目。从现有 URDF 和网格开始，逐步完成模型验证、强化学习训练、MuJoCo 验证和实机部署。

## 当前进度：第 2 步，模型查看与基础接触仿真

`as2w_model/` 保存厂家提供的原始 URDF 与 STL 网格。已完成模型清点与参考版本记录，并提供 MuJoCo 静态查看和无控制落地测试。当前还没有 AS2W 训练任务、已训练策略或实机控制程序；接触测试发现的初始自碰撞仍需处理。

```bash
git clone https://github.com/M2Lab-Robotics/Unitree-As2w-research.git
cd Unitree-As2w-research
```

模型信息见 [docs/model.md](docs/model.md)。安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，在仓库根目录打开查看器：

```bash
uv sync --locked
uv run --locked python scripts/view_model.py
```

本项目使用 uv 管理自己的 `.venv/`，依赖在 `pyproject.toml` 声明并由 `uv.lock` 锁定，Python 版本为 3.12。首次安装 uv、无窗口运行和显示范围见 [模型可视化说明](docs/visualization.md)。查看器不推进物理时间，也不连接机器人。

重力与地面接触测试：

```bash
uv run --locked python scripts/simulate.py --seconds 10
```

当前没有站立控制，模型落地后塌下是预期现象。运行范围和已知碰撞问题见 [基础接触仿真](docs/simulation.md)。

## 目录

```text
as2w_model/            原始 URDF 与 STL 网格
as2w_model/as2w.xml   MuJoCo 机器人描述与浮动基座
as2w_model/scene.xml  地面、重力与初始姿态
docs/model.md         模型清点、关节顺序和待确认事项
docs/visualization.md 模型导入与可视化用法
scripts/view_model.py MuJoCo 静态模型查看器
scripts/simulate.py   无控制重力与接触测试
docs/simulation.md   基础仿真用法与待处理的碰撞问题
pyproject.toml        项目 Python 依赖与 uv 配置
uv.lock               完整 Python 依赖锁文件
.python-version       项目 Python 版本
references.lock.json  本次参考的上游提交与具体文件
```

## 参考项目

- [fan-ziqi/robot_lab](https://github.com/fan-ziqi/robot_lab)：学习机器人资产、Go2W 轮足任务、观测/动作和 PPO 训练配置的组织方式。
- [fan-ziqi/rl_sar](https://github.com/fan-ziqi/rl_sar)：学习策略配置、关节映射、状态机、MuJoCo 验证和实机部署结构。

具体参考版本见 [references.lock.json](references.lock.json)。这两个仓库放在本仓库外部；当前仅记录参考版本，没有复制上游实现。后续如引入上游代码，应保留原版权与许可证声明。

记录的 robot_lab 参考版本为 3.0.0，文档对应 Isaac Lab 3.0.0、Python 3.12，默认说明采用 uv。记录的 rl_sar 版本文档注明 Python 版本暂停维护。训练环境与 Python 部署方案在对应步骤单独验证。

## 按步骤推进

1. **模型基础（已完成清点）**：整理厂家模型的关节、质量和限位信息，记录参考提交。
2. **本机模型验证（当前）**：先导入并静态查看模型；随后核对轴向、初始姿态、碰撞和浮动基座，建立最小 MuJoCo 场景。
3. **服务器训练适配**：确认服务器硬件和软件版本，参考 robot_lab 的 Go2W 任务建立 AS2W 资产与任务，先跑零动作检查再训练。
4. **策略与仿真对齐**：固定观测、动作、归一化、关节顺序和周期，用实际部署推理代码完成 sim-to-sim 验证。
5. **实机适配**：确认 AS2W 交付接口与电机映射，再分阶段接入 Python SDK 和控制权切换。

每一步验证后单独提交到 GitHub。开发电脑负责代码开发、CPU 仿真和部署；训练环境建立在服务器。项目可以克隆到任意目录，环境与命令均以仓库根目录为基准，后续只添加当前步骤需要的文件。
