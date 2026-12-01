# 第 2 步：查看厂家模型

本步骤用 MuJoCo Python 查看厂家 URDF，不修改 `as2w_model/` 中的文件。先确认外形、比例和显示姿态，后续再增加浮动基座、地面、执行器和控制。

## 当前笔记本运行

本机已有包含 MuJoCo 的环境，可以直接复用，不需要依赖旧项目的工具：

```bash
source ~/robotics/activate.sh as2w
cd ~/robotics/Unitree-As2w-research
python scripts/view_model.py
```

在桌面终端运行会打开窗口。左键拖动旋转视角，右键拖动平移，滚轮缩放；关闭窗口退出。先看四条腿、四个轮、机身与上装是否完整，左右和前后位置是否符合实物。

没有桌面或只想确认能导入时：

```bash
python scripts/view_model.py --headless
```

脚本根据自身位置定位模型，从其他工作目录启动也可以。成功时显示 16 个关节、18 个网格、0 个执行器；0 个执行器是当前尚未配置控制的预期状态。

## 另一台已安装 Conda 的电脑

只做模型查看时，可以建立独立环境；服务器的训练依赖后续单独配置：

```bash
conda create -n as2w-view python=3.12 pip
conda activate as2w-view
python -m pip install -r requirements-viewer.txt
python scripts/view_model.py
```

这些是复现命令，本步骤没有在当前笔记本安装 Conda 或新建环境。

## 导入设置与范围

- MuJoCo 默认的 URDF 路径处理会在模型目录下查找 STL；本模型实际放在 `meshes/`。查看器只在内存中设置 `meshdir`，保留原始文件。
- 显式保留 visual 网格，并关闭静态 body 合并，便于按厂家名称查看模型。窗口默认隐藏 collision 网格，避免 visual 和 collision 重叠显示；可在右侧 Rendering 面板的 geom groups 中切换。
- 机身固定；程序只执行正向计算，不推进物理时间。看起来悬空是正常的，当前没有地面和站立控制器。
- 初始显示角度为 hip=0、thigh=0.7、calf=-1.4、foot=0 rad。该姿态只为便于观察，不是厂家确认站姿或实机控制指令。
- 静态显示不能验证轮轴转动方向、接触、平衡或策略性能；这些需要后续动态场景逐项验证。
- 程序没有 SDK、DDS 或 ROS 通信，不连接真实机器人。

本步骤使用 [MuJoCo URDF 导入](https://mujoco.readthedocs.io/en/3.3.6/modeling.html#urdf-extensions) 和 [Python passive viewer](https://mujoco.readthedocs.io/en/3.3.6/python.html#passive-viewer)。这里只准备 AS2W 资产查看入口；尚未接入 robot_lab 训练任务或 rl_sar 部署状态机。

## 本次验证（2026-12-01）

- 使用本机 MuJoCo 3.3.6 完成无窗口导入：16 个关节、18 个网格、0 个执行器，body 位置均为有限值。
- 显示姿态在全部有界关节的 URDF 限位内。
- 使用 EGL 离屏渲染 640×480 图像，并检查机身、四腿及四轮均显示；这不替代实物比例和轴向核对。
- 原始 URDF/STL 没有变更。桌面交互窗口需在本机终端按上述命令打开，本次未自动启动该窗口。
