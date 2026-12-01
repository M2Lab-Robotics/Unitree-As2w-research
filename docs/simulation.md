# AS2W 重力、地面与场景验证

## 当前场景

- `as2w_model/as2w.xml`：机器人 MJCF，含 `base_link` 的 `root` 自由关节。
- `as2w_model/plane_terrain.xml`：平地场景，当前部署配置默认使用。
- `as2w_model/scene_terrain.xml`：成员加入的复杂地形场景。

场景通过 include 复用机器人。运行时根据共享配置按关节名称设置初始姿态，机身默认高度为 0.6m；不依赖 keyframe 或 URDF 文件排列顺序。

```bash
uv run --locked python deploy/sim_to_sim.py --passive --headless --seconds 5
uv run --locked python deploy/sim_to_sim.py --passive --scene as2w_model/scene_terrain.xml --seconds 5
```

`--passive` 不加载策略，也不施加控制力矩。无控制落地后塌下是预期现象。有策略时，`sim_to_sim.py` 才会计算观测、策略动作和反馈力矩。

## 已知问题与验收边界

先前在显示姿态 hip=0、thigh=0.7、calf=-1.4、foot=0rad 下发现机身与两侧前大腿碰撞网格约 0.0104m 穿透。新地形不会自动消除这一问题。保留原网格和自碰撞，仍需核对 collision 凸包、结构邻接与实际关节运动范围。

本地合成策略测试覆盖平地上的有限状态、接触和控制链路；复杂地形完成加载和初始姿态检查。尚未完成地形通过率、真实策略跟踪误差、跌倒率或实机动力学验证。运行成功不等于模型物理准确或策略可用。
