# 第 1 步：AS2W 模型清点

日期：2026-12-01。`as2w_model/as2w_real.urdf` 与 `meshes/` 由厂家提供，来源由项目负责人确认。保留厂家原始文件；后续仿真所需的配置或派生模型单独维护。

## 模型信息

| 项目 | 结果 |
|---|---|
| robot 名称 | `AS2W` |
| 根 link | `base_link` |
| links | 18 |
| 腿关节 | 12 个 `revolute` |
| 轮关节 | 4 个 `continuous`，名称为 `*_foot` |
| 固定关节 | 1 个 `JT128` |
| 被引用网格 | 18 个文件，路径存在且文件非空 |
| URDF 质量之和 | 26.0 kg，仅为模型数值 |
| URDF SHA256 | `05da624085b16c91a9223b77872d568d97c44e480d29f3ce6933a9554bfb7d2c` |

以上是当前厂家模型的清点记录，不代表已经完成仿真导入、碰撞与接触验证或实机映射确认。

## 关节顺序要单独定义

当前 URDF 的运动关节按以下顺序出现，每条腿的轮紧跟在腿关节后面：

```text
FL_hip, FL_thigh, FL_calf, FL_foot,
FR_hip, FR_thigh, FR_calf, FR_foot,
RL_hip, RL_thigh, RL_calf, RL_foot,
RR_hip, RR_thigh, RR_calf, RR_foot
```

本次参考的 robot_lab Go2W 任务则把 12 个腿关节放在前面，4 个轮关节放在后面，腿顺序为 FR、FL、RR、RL，名称带 `_joint` 后缀。rl_sar 的对应 Go2W 配置采用相同的腿/轮分组。

这说明后续必须显式建立“AS2W 模型关节名 → 训练/策略顺序 → SDK 电机索引”的映射。本项目当前策略采用 FR、FL、RR、RL 的腿关节在前、轮关节在后的顺序；SDK 索引仍需实机资料核验。

## URDF 中的限位

这些是厂家 URDF 的值，不应直接当作实机批准的运行限幅。角度按 URDF 的 rad、速度按 rad/s、effort 按 N·m 解释，实机参数仍需结合交付接口资料确认。

| 关节组 | 下限 / 上限 | effort | velocity |
|---|---|---:|---:|
| 所有 hip | -0.785 / 0.785 | 60 | 25 |
| 前腿 thigh | -2 / 3.492 | 60 | 25 |
| 后腿 thigh | -1.3 / 4.19 | 60 | 25 |
| 所有 calf | -2.7677 / -0.8133 | 90 | 16.67 |
| 所有 foot（轮） | 连续旋转，无位置限位 | 15 | 98.47 |

特别注意，calf 的 0 rad 不在其 URDF 限位内，因此不能把“全部关节角度置零”直接当作初始站姿。零动作测试是否保持某个姿态，还取决于动作偏置、执行器和重置配置。

当前训练使用派生模型 `as2w_sim.urdf`，MuJoCo 使用 `as2w.xml`；原始 URDF 仅重命名为 `as2w_real.urdf`，内容未改。碰撞修复和验证范围见 [仿真说明](simulation.md)。策略关节顺序已固定，实机 SDK 映射仍需独立核验。
