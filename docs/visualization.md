# 第 2 步：查看厂家模型

本步骤用 MuJoCo Python 查看厂家 URDF，不修改 `as2w_model/` 中的文件。先确认外形、比例和显示姿态，后续再增加浮动基座、地面、执行器和控制。

## 独立项目环境

本项目使用 uv 管理自己的 `.venv/`。本地环境包含 MuJoCo、NumPy、ONNX Runtime 和配置读取依赖；模型查看与 sim-to-sim 共用此环境，服务器训练环境后续单独配置。

- `pyproject.toml`：直接依赖、Python 版本范围和包索引配置。
- `uv.lock`：包括间接依赖的锁文件，提交到 GitHub。
- `.python-version`：指定 Python 3.12。
- `.venv/`：本机安装结果，已被 Git 忽略，不提交。

包索引使用清华 PyPI 镜像，地址记录在 `pyproject.toml` 和锁文件中；更换索引需要同步更新锁文件。环境位于仓库自己的 `.venv/` 中。

先按 [uv 官方安装说明](https://docs.astral.sh/uv/getting-started/installation/) 安装 uv，并确认当前终端可以运行：

```bash
uv --version
```

## 运行查看器

以下命令均在仓库根目录（包含 `pyproject.toml` 的目录）执行，仓库可以克隆到任意位置：

```bash
uv sync --locked
uv run --locked python scripts/view_model.py
```

无需手动激活环境；`uv run` 自动使用本项目的 `.venv`。修改依赖时使用 `uv add 包名`，并一起提交 `pyproject.toml` 和更新的 `uv.lock`。

在桌面终端运行会打开窗口。左键拖动旋转视角，右键拖动平移，滚轮缩放；关闭窗口退出。先看四条腿、四个轮、机身与上装是否完整，左右和前后位置是否符合实物。

没有桌面或只想确认能导入时：

```bash
uv run --locked python scripts/view_model.py --headless
```

脚本根据自身位置定位模型；以上相对路径命令仍应在仓库根目录执行。成功时显示 16 个关节、18 个网格、0 个执行器；0 个执行器是当前尚未配置控制的预期状态。

## 在另一台电脑复现

先按 [uv 官方安装说明](https://docs.astral.sh/uv/getting-started/installation/) 安装 uv，然后：

```bash
git clone https://github.com/M2Lab-Robotics/Unitree-As2w-research.git
cd Unitree-As2w-research
uv sync --locked
uv run --locked python scripts/view_model.py
```

uv 会寻找符合 `.python-version` 的解释器，必要时下载 Python。图形窗口仍需要本机可用的桌面与 OpenGL 驱动；Python 依赖锁文件不包含系统图形驱动。

在 IDE 中选择本项目 `.venv/bin/python` 作为解释器。若想手动激活，也可以使用标准虚拟环境入口：

```bash
source .venv/bin/activate
python scripts/view_model.py
deactivate
```

## 导入设置与范围

- MuJoCo 默认的 URDF 路径处理会在模型目录下查找 STL；本模型实际放在 `meshes/`。查看器只在内存中设置 `meshdir`，保留原始文件。
- 显式保留 visual 网格，并关闭静态 body 合并，便于按厂家名称查看模型。窗口默认隐藏 collision 网格，避免 visual 和 collision 重叠显示；可在右侧 Rendering 面板的 geom groups 中切换。
- 机身固定；程序只执行正向计算，不推进物理时间。看起来悬空是正常的，当前没有地面和站立控制器。
- 初始显示角度为 hip=0、thigh=0.7、calf=-1.4、foot=0 rad。该姿态只为便于观察，不是厂家确认站姿或实机控制指令。
- 静态显示不能验证轮轴转动方向、接触、平衡或策略性能；这些需要后续动态场景逐项验证。
- 程序没有 SDK、DDS 或 ROS 通信，不连接真实机器人。

本步骤使用 [MuJoCo URDF 导入](https://mujoco.readthedocs.io/en/3.3.6/modeling.html#urdf-extensions) 和 [Python passive viewer](https://mujoco.readthedocs.io/en/3.3.6/python.html#passive-viewer)。这里只准备 AS2W 资产查看入口；尚未接入 robot_lab 训练任务或 rl_sar 部署状态机。

## 本次验证（2026-12-01）

- 使用项目独立 `.venv` 中的 MuJoCo 3.3.6 完成无窗口导入：16 个关节、18 个网格、0 个执行器，body 位置均为有限值。
- 显示姿态在全部有界关节的 URDF 限位内。
- 使用 EGL 离屏渲染 640×480 图像，并检查机身、四腿及四轮均显示；这不替代实物比例和轴向核对。
- 原始 URDF/STL 没有变更。桌面交互窗口需在本机终端按上述命令打开，本次未自动启动该窗口。
