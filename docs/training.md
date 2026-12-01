# 强化学习训练与导出

## 环境

训练使用 `training/as2w_tasks` 与 `training/loco_rl` 中的实际源码。服务器尚未配置，不在笔记本安装完整训练栈。上游参考 Python 3.11、Isaac Lab v2.2.1（指定提交 `c91a125c73c8b574878419a9583afc0b63b99f0a`）；上游 README 的 Isaac Sim 文字为 5.5.1、安装命令为 5.1.0，需在服务器确认兼容组合。本项目尚未把这组版本认定为验证通过。

在准备好的训练环境内安装 `training/requirements.txt`。该文件是补充依赖列表，不是包含驱动、CUDA 和 Isaac 的完整锁文件。训练依赖环境与本地 Python 3.12 uv 环境独立，运行以下命令使用训练环境的 `python`。

## 入口

全部在仓库根目录执行：

```bash
python training/scripts/train.py --task AS2W-Flat-v0 --num_envs 64 --max_iterations 1 --headless
python training/scripts/train.py --task AS2W-Flat-v0 --num_envs 4096 --headless
python training/scripts/play.py --task AS2W-Flat-Play-v0 --num_envs 1 --load_run RUN_DIRECTORY --checkpoint CHECKPOINT.pt
```

先验证少量环境和一次迭代，再扩大并行数。当前任务沿用上游奖励与 PPO 模块并适配为平地；奖励、执行器数值和初始姿态仍为仿真起点，非厂家认可控制参数。域随机化后续逐步启用。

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
python training/scripts/export_policy.py logs/rsl_rl/as2w_flat/RUN_DIRECTORY/CHECKPOINT.pt --output exports/as2w/policy.onnx
```

导出器读取该检查点对应的 `params/deploy.yaml`，复用上游 actor 定义加载 `model_state_dict` 中的 actor 权重；只支持本项目无经验归一化的前馈 MLP。导出后比较 PyTorch 与 ONNX 的输出。

产物：`policy.onnx`、`policy.yaml`、`policy.json`。JSON 包含模型、配置和源检查点校验值。两种部署都需要与模型配套的配置，配置不匹配时拒绝加载。

当前本地没有 PyTorch/Isaac 训练环境；真实训练检查点导出尚未执行。离线 ONNX 测试只验证部署链路，不是导出成功或学会运动的证据。

## 训练与回放的一致性检查

环境创建后，程序检查引擎实际解析出的 57 维输入、观测项顺序、腿轮动作分组、关节排列、默认姿态和策略周期，发现与共享配置不一致会在学习或回放前报错。回放还检查运行目录中的 `params/deploy.yaml` 是否与当前配置一致，避免修改配置后静默加载旧策略。服务器尚未配置，因此这些引擎检查仍待实际 Isaac Lab 环境验证。
