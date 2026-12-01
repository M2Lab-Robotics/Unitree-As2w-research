# 查看 AS2W 模型与场景

安装 uv 后，在仓库根目录执行：

```bash
uv sync --locked
uv run --locked python deploy/sim_to_sim.py --passive --seconds 10
```

默认加载 `as2w_model/plane_terrain.xml`。程序根据共享配置设置机身高度和关节初始姿态，随后推进物理时间；没有策略时腿会塌下，这是无控制测试的预期结果。

选择复杂地形：

```bash
uv run --locked python deploy/sim_to_sim.py --passive --scene as2w_model/scene_terrain.xml --seconds 10
```

左键拖动旋转、右键拖动平移、滚轮缩放，关闭窗口提前退出。地形和机器人碰撞几何按不同组显示；在 Rendering 的 geom groups 中启用 group 0 可观察机器人 collision 网格。

没有桌面时增加 `--headless`。有导出的策略时用 `--policy` 替代 `--passive`，详见 [部署说明](deployment.md)。两者互斥。

本项目已删除早期 `scripts/view_model.py` 和 `scripts/simulate.py`，统一使用部署入口加载现有场景。程序不再依赖旧 `scene.xml` 或 `drop` keyframe，厂家 URDF/STL 和成员新增的场景文件保持原样。

本地环境在仓库 `.venv/`，由 `pyproject.toml` 和 `uv.lock` 管理。无需共享环境或工作区激活脚本。IDE 选择 `.venv/bin/python`；服务器训练环境单独配置。
