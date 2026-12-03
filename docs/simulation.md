# AS2W 重力、地面与场景验证

## 当前场景

- `as2w_model/as2w.xml`：机器人 MJCF，含 `base_link` 的 `root` 自由关节。
- `as2w_model/plane_terrain.xml`：平地场景，当前部署配置默认使用。
- `as2w_model/scene_terrain.xml`：成员加入的复杂地形场景。

场景通过 include 复用机器人。运行时根据共享配置按关节名称设置初始姿态，机身默认高度为 0.6m；不依赖 keyframe 或 URDF 文件排列顺序。

```bash
uv run --locked python deploy/sim_to_sim.py --passive --headless --seconds 5
uv run --locked python deploy/sim_to_sim.py --passive --scene as2w_model/scene_terrain.xml --seconds 5
# 交互式键盘遥控（方向键前后/转向、Z/X 横移、Enter 急停、9 施加随机推搡、Delete 复位、Home 相机跟随）
uv run --locked python deploy/sim_to_sim.py --policy exports/as2w/policy.onnx --keyboard
```

`--passive` 不加载策略，也不施加控制力矩。无控制落地后塌下是预期现象。有策略时，`sim_to_sim.py` 才会计算观测、策略动作和反馈力矩。

## 简化几何碰撞体与自碰撞修复

原厂 `as2w_model/as2w.urdf`（保留原始文件不动）直接使用高面数外观 STL 作为碰撞网格；物理引擎生成的单凸包会封闭 `base_link` 前侧避让槽，导致 `base_link` 与 `FL_thigh`/`FR_thigh` 在全范围大腿转角（`-0.5 ~ +1.8 rad`）下恒定出现约 `1.04 cm` 虚假穿透，在开启 `enabled_self_collisions=True` 且存在 `base_contact` 终止条件时会使训练回合在第 1 步即被误杀（`mean_episode_length = 1.0`）。

为保留 `enabled_self_collisions=True` 并降低碰撞计算开销、提升轮子滚动接触精度，现新增派生仿真模型 `as2w_model/as2w_sim.urdf` 并同步更新 `as2w_model/as2w.xml` 的碰撞几何（外观仍保留原厂 STL）：

- `base_link`：按 CAD 分区拆分为 5 个紧贴轮廓的长方体——主躯干（`0.320 × 0.228 × 0.146 m`，贴合背部与两侧挡板）、倾斜脖颈过渡（`0.135 × 0.136 × 0.046 m`，俯仰 `-0.40 rad` 贴合背部斜坡，背部 `z > 0.075 m` 区域 100% 包覆）、上头冠/侧耳（`0.120 × 0.138 × 0.062 m`，位于 `z ∈ [0.073, 0.135] m`）、收窄下颌（`0.105 × 0.100 × 0.024 m`，避让肩部扫掠轨迹）与前端提手（`0.066 × 0.092 × 0.037 m`）；消除前头部下方多余空气棱角，使前腿肩部鼓包在整个 `±45°`（`[-0.785, +0.785] rad`）满行程髋关节限位内与头部始终保持 `≥ +1.06 mm` 安全间隙；
- `JT128`：沿 Z 轴圆柱（`r=0.045 m, L=0.130 m`）；
- `*_hip`：沿 X 轴圆柱（`r=0.042 m, L=0.088 m`）；
- `*_thigh`：上端肩/大腿电机鼓包（沿 Y 轴圆柱 `r=0.0415 m, L=0.102 m`，完整包覆外侧肩帽并保留内侧间隙）+ 贴合大腿主体的杆件长方体（`0.064 × 0.044 × 0.195 m`）；
- `*_calf`：细长小腿杆件长方体（`0.056 × 0.038 × 0.205 m`）+ 下端轮毂电机鼓包（沿 Y 轴圆柱 `r=0.040 m, L=0.070 m`）；
- `*_foot`（轮子）：沿 Y 轴精确解析圆柱（`r=0.086 m, L=0.0518 m`，避免 STL 凸包多边形棱角带来的滚动抖动与虚假滚阻）。

经 MuJoCo 全工作范围 490 组姿态扫描（对称/非对称外展 `hip ∈ [-0.25, 0.25]`、`thigh ∈ [-0.5, 1.8]`、`calf ∈ [-2.5, -0.9]`）以及前腿满行程 `hip ∈ [-0.785, +0.785]` 扫描，虚假自碰撞已清零（`0/490` 且满行程肩-头 0 误碰；仅在 `hip = ±0.30, thigh = -0.50, calf = -2.50` 等极端折腿内扣时保留真实物理自碰撞），同时 `as2w_sim.urdf` 与 `as2w.xml` 共 18 个刚体、30 个碰撞几何体保持完全一致。

同时修复了 `deploy/sim_to_sim.py` 读取机身角速度时误用 `mjOBJ_BODY`（返回旋转近 90° 的惯性主轴系 `ximat`）导致偏航角速度轴错位的问题，改为使用 `mjOBJ_XBODY` 返回真实 `base_link` 几何机身系角速度，并补充回归测试覆盖。

## 验收边界

已通过 4000 轮带 6 维 Sim2Real 域随机化及“1/4 免推子集 + 瞬时狠踹 + `0.1~2.0 s` 持续外力推拽”的平地正式训练（4096 并行环境，`enabled_self_collisions=True`，`mean_episode_length = 990.8`、`time_out = 0.996`、`base_contact = 0.004`、`hip_contact = 0.000`、三轴速度课程全部达到 `1.0`）、ONNX 导出及 MuJoCo 全向与持续硬拽实测（原地站立倾角 `0.7°`、前进 `1.0 m/s` 倾角 `1.6°`、后退 `-0.8 m/s` 倾角 `0.6°`、横移 `±0.4 m/s` 倾角 `1.3°~1.6°` 且 FL 前轮摆幅 `2.96 cm`、转向 `0.8 rad/s` 倾角 `1.8°`；持续横拽 `80 N + 6 N·m (1.5 s)` 接突然松手从旧版 `176.2°` 翻车提升至 `2.6°` 稳过，暴力侧翻冲击 `vy±1.5 + roll±2.0` 最大倾角由 `12.6°` 降至 `3.7°`）；复杂地形通过率与实机硬件动力学部署仍待后续专项分支推进。
