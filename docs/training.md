# 强化学习训练与导出

## 服务器环境与安装

训练使用本仓库 `training/as2w_tasks` 和 `training/loco_rl` 的实际源码。安装脚本用 uv 创建独立 `.venv-train`，不依赖笔记本环境，也不使用根目录的 Python 3.12 部署环境。

| 组件 | 固定基线 |
| --- | --- |
| Python | 3.11 |
| NumPy | 1.26.0 |
| PyTorch / torchvision | 2.7.0 / 0.22.0，cu128 |
| Isaac Sim | 5.0.0，含 all/extscache |
| Isaac Lab | 2.2.1，提交 `c91a125c73c8b574878419a9583afc0b63b99f0a` |
| rsl-rl-lib | 2.3.3，用于 Isaac Lab 包装器；学习使用本仓库 loco_rl |

版本依据 [Isaac Lab 固定提交的官方安装文档](https://github.com/isaac-sim/IsaacLab/blob/c91a125c73c8b574878419a9583afc0b63b99f0a/docs/source/setup/installation/pip_installation.rst)。上游 LocoWheeledLegged README 的 Sim 版本文字不作为安装依据。`training/constraints.txt` 固定核心兼容版本，`training/requirements.txt` 固定补充依赖；这不是全量传递依赖锁。每次安装会保存 `.deps/training-installed.txt` 供记录服务器实际依赖。

服务器准备 Ubuntu 22.04/24.04、Linux x86_64、NVIDIA 驱动、git、uv，以及可访问 GitHub、PyTorch 和 NVIDIA Python 软件源的网络。GPU 需支持 Isaac Sim 的 RTX/RT Core 要求，不能仅根据 CUDA 可用判断兼容；A100/H100 这类无 RT Core 的 GPU 不在官方支持范围，见 [NVIDIA 系统要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)。驱动需同时满足 Sim 5.0 与 PyTorch cu128；脚本不安装系统驱动，CUDA 内核检查与实际引擎启动共同验收。

在服务器克隆本仓库后执行：

```bash
git clone https://github.com/M2Lab-Robotics/Unitree-As2w-research.git
cd Unitree-As2w-research
bash training/setup_server.sh
bash training/run.sh --check-only
```

脚本会把固定版 Isaac Lab 引擎安装到 `.deps/IsaacLab`，AS2W 训练代码、奖励和策略模块仍全部来自本仓库。首次启动 Isaac Sim 时请阅读并按提示处理 NVIDIA 许可；首次导入 URDF 和编译着色器可能较慢。无图形桌面时使用脚本自带的 `--headless`。

`--check-only` 会实际创建 8 个 AS2W 环境、检查引擎解析出的关节/观测映射，然后完成一次 PPO 迭代，保存检查点到 `logs/rsl_rl/as2w_flat/*_server_check/`。它是服务器训练验收，会更新测试权重；成功后再扩大训练规模：

```bash
bash training/run.sh --num_envs 64 --max_iterations 10
# 确认显存和运行情况后扩大并行数；4096 并非所有GPU都适合
bash training/run.sh --num_envs 4096
```

补充检查与回放（都从仓库根目录执行）：

```bash
# 无GPU也可核对模型资源与关节；需numpy、PyYAML
uv run --locked python training/scripts/preflight.py
# 不启动Isaac的CPU算法/导出检查；使用完整训练环境
.venv-train/bin/python training/scripts/check_ppo.py
# 替换实际运行目录与检查点
.venv-train/bin/python training/scripts/play.py --task AS2W-Flat-Play-v0 --num_envs 1 --load_run RUN_DIRECTORY --checkpoint CHECKPOINT.pt
```

当前任务沿用上游奖励与 PPO 模块并适配为平地；奖励、执行器数值和初始姿态仍为仿真起点，非厂家认可控制参数。域随机化后续逐步启用。已知模型前大腿与机身的初始碰撞重叠见 [仿真记录](simulation.md)，尚未完成碰撞模型验收。安装成功、跑完一次迭代与学会稳定运动是不同验收项。

## 统一策略契约

`deploy/configs/as2w.yaml` 定义策略顺序：

- 关节：FR、FL、RR、RL，每腿 hip/thigh/calf；之后 FR、FL、RR、RL 的四个 foot 轮关节。
- 输入：机身角速度 3、重力方向 3、速度指令 3、相对关节位置 16、关节速度 16、上一步原始动作 16，合计 57；轮位置输入置零。
- 输出：12 个腿位置偏移 + 4 个轮速动作，合计 16。
- 周期：策略 0.02s；训练物理 0.005s × 4；MuJoCo 物理 0.002s × 10。
- EMA 低通先处理原始动作，再进行缩放和目标限幅；上一步动作观测使用原始网络输出。
- 本基线关闭经验归一化和多帧历史。服务器运行时需核对引擎实际解析的关节/观测顺序。

训练会在每次运行的 `params/deploy.yaml` 保存配置快照。算法、观测、滤波或动作定义改变后，需要新训练并重新导出，不能继续复用原有策略。

## 导出

```bash
.venv-train/bin/python training/scripts/export_policy.py logs/rsl_rl/as2w_flat/RUN_DIRECTORY/CHECKPOINT.pt --output exports/as2w/policy.onnx
```

导出器读取该检查点对应的 `params/deploy.yaml`，复用上游 actor 定义加载 `model_state_dict` 中的 actor 权重；只支持本项目无经验归一化的前馈 MLP。导出后比较 PyTorch 与 ONNX 的输出。

产物：`policy.onnx`、`policy.yaml`、`policy.json`。JSON 包含模型、配置和源检查点校验值。两种部署都需要与模型配套的配置，配置不匹配时拒绝加载。

已在临时 CPU/PyTorch 2.7 环境执行 8 个合成张量环境、24 步采样及一次 PPO 更新，验证权重变化、保存检查点、ONNX 导出、PyTorch/ONNX 输出一致与部署加载。这没有使用 Isaac 物理环境，也没有训练出机器人运动策略。服务器 GPU 上的实际 AS2W 训练及其策略导出仍待验收。

## 训练与回放的一致性检查

环境创建后，程序检查引擎实际解析出的 57 维输入、观测项顺序、腿轮动作分组、关节排列、默认姿态和策略周期，发现与共享配置不一致会在学习或回放前报错。回放还检查运行目录中的 `params/deploy.yaml` 是否与当前配置一致，避免修改配置后静默加载旧策略。服务器尚未配置，因此这些引擎检查仍待实际 Isaac Lab 环境验证。
