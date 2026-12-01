# MuJoCo sim-to-sim 与 Python sim-to-real

两种部署共用 `deploy/common/runtime.py`：读取同一份契约、构建 57 维输入、ONNX 推理、EMA/IIR 滤波、生成腿位置和轮速目标、计算限幅 PD 力矩。

## MuJoCo

在仓库根目录：

```bash
uv sync --locked
uv run --locked python deploy/sim_to_sim.py --policy exports/as2w/policy.onnx --config exports/as2w/policy.yaml --seconds 10
uv run --locked python deploy/sim_to_sim.py --policy exports/as2w/policy.onnx --config exports/as2w/policy.yaml --headless --seconds 10 --command 0 0 0
```

当前没有已训练策略，需要服务器导出后才能做真实策略验证。代码通过名称定位 MJCF 关节，每个物理步重新计算反馈力矩，使用 `qfrc_applied` 施加到相应关节，机身自由度不施加控制力。没有伪装成原厂服务或发送 DDS 命令。

可用 `--scene as2w_model/scene_terrain.xml` 切换地形，不修改策略配置或元数据；没有策略时用 `--passive` 做接触测试。初始碰撞形状重叠问题仍见 `docs/simulation.md`。合成 ONNX 测试验证的是接口、数值和接触链路，不能保证站立、速度跟踪或模型物理准确性。

## 实机依赖与参数

Python SDK 是外部通信依赖，不复制完整 SDK。`deploy/requirements-real.txt` 固定官方 Python SDK 提交；需先依官方说明在项目专用环境中配置匹配的 CycloneDDS 原生库，再安装：

```bash
uv pip install --python .venv/bin/python -r deploy/requirements-real.txt
```

此命令可能构建原生依赖；当前未安装或验证实机依赖。无需也不应引用某个成员的共享 env 目录。

复制 `deploy/configs/hardware.example.yaml` 为 `hardware.local.yaml`，按交付资料和实测填写：电机索引、方向、零位、模式、消息 Topic、力矩限幅、停止阻尼以及状态/推理时限。文件中的关节数组均采用策略顺序；转换定义为 `q_policy = sign * (q_hardware - offset)`，角速度采用相同方向约定。IMU 须确认在 base_link 坐标系、四元数为 wxyz。

这些参数没有提供默认猜测值。只有逐项确认后才能将 `verified` 设为 true，这个字段本身不替代现场验证。

## 两种运行方式

默认影子推理：只订阅与推理，不创建命令发布器；仍需真实且确认的映射与模式参数以正确解读状态。

```bash
uv run --locked python deploy/sim_to_real.py --policy exports/as2w/policy.onnx --config exports/as2w/policy.yaml --hardware deploy/configs/hardware.local.yaml --interface ROBOT_INTERFACE
```

电机指令发送额外需要 `--execute`。它会查询原厂运控状态；未按 AS2W 交付流程释放控制权时拒绝执行，不自动调用 ReleaseMode。

进入执行模式后：Start 开始腿部姿态插值，插值时间达到配置值后 A 启用策略，Select 结束。速度指令默认全零；显式指定 `--command-source remote` 后使用遥控器，左摇杆控制前后/横向、右摇杆控制转向。加入死区并限幅至训练指令范围（前后 ±1m/s、横向 ±0.5m/s、转向 ±π/4rad/s）；按键、摇杆方向和现场速度范围仍须实机核实。发送的是每个物理周期重算并限幅的力矩，SDK 的 kp/kd 设为零；必须确认交付接口支持对应模式。停止时对已映射电机尝试发送配置中的阻尼指令。

状态过期、模式变化、非有限输入、超时推理和严重周期超期会终止循环。退出阻尼是尽力发送，不是硬实时保证，也不能代替机器人端断流保护和现场停止手段。当前未做真实机器人测试，未验证执行周期、控制权查询接口或力矩模式是否符合本机交付固件。

## 本地测试

```bash
uv run --locked python -m pytest tests -q
```

测试在临时目录构造明确标记的合成 ONNX 模型，验证配置校验、姿态旋转、输入排列、滤波与轮控制、关节映射、力矩限幅、MuJoCo 闭环以及未确认硬件配置的提前拒绝。测试模型不提交、不作为真实运动策略使用。
