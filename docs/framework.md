# 基于 LocoWheeledLegged 组装 AS2W 项目

## 当前方案

优先复用 [LocoWheeledLegged](https://github.com/zhaozijie2022/LocoWheeledLegged) 的训练、PPO、观测/动作处理和 Python 部署模块。本项目负责厂家 AS2W 模型、机器人专用配置与必要的接口适配，不重新实现训练框架。

上游以 Git 子模块放在 `third_party/LocoWheeledLegged/`，固定提交为 `015b8230b1a21331ab6d2b054a2ef8f1e435db84`。原先克隆的相邻目录只是接入时的数据来源，后续运行不依赖它。更新上游版本应单独检查并提交子模块指针，避免随主分支自动变化。

## 团队拉取

首次克隆，目录可自行选择：

```bash
git clone --recurse-submodules https://github.com/M2Lab-Robotics/Unitree-As2w-research.git
cd Unitree-As2w-research
```

已有仓库：

```bash
git pull --ff-only
git submodule update --init --recursive
```

确认版本，不需要 Isaac Lab 或 GPU：

```bash
git submodule status
git -C third_party/LocoWheeledLegged rev-parse HEAD
```

## 直接复用哪些模块

以下路径均相对于 `third_party/LocoWheeledLegged/`：

| 上游模块 | 已有功能 | AS2W 的必要工作 |
|---|---|---|
| `locowheeledlegged/assets/go2w.py` | URDF 加载、执行器与初始姿态 | 对接厂家模型、关节名称及 AS2W 执行器参数 |
| `locowheeledlegged/config/go2w/locomotion_env_cfg.py` | 场景、轮足观测、动作、奖励、随机化 | 替换机器人专用名称和参数，保留通用模块 |
| `locowheeledlegged/config/go2w/agents/rsl_rl_ppo_cfg.py` | PPO 与网络配置 | 先复用，再依据实际训练调整 |
| `loco_rl/` | 算法、网络、存储、训练 runner | 优先直接使用 |
| `locowheeledlegged/scripts/train.py`、`play.py` | 训练和策略回放 | 先使用上游 Go2W 任务，再接入 AS2W 注册任务 |
| `deploy_real/` | Python 策略加载、观测历史、滤波、遥控器和 SDK 通信 | 先核对策略契约，再替换 AS2W 消息、映射和控制权流程 |

目前这些模块以原版本接入，没有修改上游文件。没有创建虚假的 AS2W 任务注册，也没有将 Go2W 策略当作 AS2W 策略运行。

## 本地和服务器分别推进

**当前本地工作**：厂家模型与关节配置整理、阅读并复用上游模块、准备机器人专用适配。现有 uv 环境仍只包含本地 MuJoCo 查看与基础测试依赖。

**服务器步骤暂缓**：服务器尚未配置，暂不安装 Isaac Lab/Isaac Sim/PyTorch，也未运行上游训练或回放。服务器可用后，先确认硬件和软件组合、跑通上游 Go2W，再运行 AS2W。

上游 README 声明 Python 3.11、Isaac Lab v2.2.1 并指定提交 `c91a125c73c8b574878419a9583afc0b63b99f0a`；其 Isaac Sim 文字写 5.5.1，安装命令却写 5.1.0。这里只记录这一差异，训练环境版本尚未选定或验证。不要把本地 Python 3.12 的查看环境直接视为可运行训练的环境。

## 已确认的适配事项

- 上游 Go2W 关节名带 `_joint`，AS2W 厂家模型不带；关节顺序也需显式映射。SDK 电机索引不能由这些名称推断。
- 上游实际部署程序当前初始化 `unitree_go` 消息；AS2W 现有状态采集使用 `unitree_hg`，不是只改 YAML 字段就能完成适配。
- 上游策略读取 `model_state_dict`，并有自己的观测历史和滤波逻辑；其 `play.py` 中通用 ONNX/JIT 导出调用目前被注释。不能直接假设已有一个可通用加载的 ONNX 模型。
- 上游没有独立 MuJoCo 策略部署入口。本仓库现有 MuJoCo 脚本仅保留为辅助工具，暂不继续扩展成另一套控制框架。
- 当前上游根目录没有独立 LICENSE，部分文件保留其原项目版权声明。接入方式为固定上游子模块；后续复制或修改代码前还需核对对应文件的使用许可，不能自行将整个上游重新声明为本项目许可证。

## 这一步的完成标准

已完成：接入固定上游提交、提供团队拉取方法、确认可复用模块及边界。尚未完成：AS2W 资产配置、训练环境、训练回放、MuJoCo 策略验证及实机部署。后续每次只推进一个可验证的结果。
