# 全地形移动续训

原 `him-stable/2026-12-19_09-11-49/model_3999.pt` 的地形已经混合了平地、粗糙地形、坡面、障碍和三阶楼梯。但指令固定为向前 `0.3～0.5 m/s`，横移和转向为零，并采用向 +X 前进、固定位置刹停、向后离开路线则失败的目标。因此倒退和自由键盘控制没有得到训练覆盖，不能由原来的前进路线成绩推断全向移动能力。

此次新增 `AS2W-AllTerrain-HIM-v0`，原任务和原检查点保留。

| 地形 | 比例 | 设置 |
|---|---|---|
| 平地 | 45% | 15% 全程站立、30% 平地移动 |
| 随机起伏 | 15% | 高度噪声 ±2.5 cm |
| 正/反坡面 | 10% | 坡度参数 0.02～0.20 |
| 离散障碍 | 10% | 障碍高度 1～8 cm |
| 宽踏面连续楼梯及反向结构 | 12% | 踏面 42 cm，阶高 2～12 cm |
| 窄踏面连续楼梯及反向结构 | 8% | 踏面 28 cm，阶高 2～10 cm |

地形块扩大为 10×10 m，有 8 个难度行和 100 列。连续金字塔楼梯可从不同方向行进，包含多道连续台阶。阶高、坡度和障碍高度按难度行递增；随机起伏的噪声范围保持固定。课程只对复杂地形组做升降级：每个环境从最低难度开始，连续两次在足够长的回合（或跑满至少 4 秒后对称出界）中准确跟踪速度、未摔倒且移动足够距离，才升级；失败或跟踪很差会降级。

按固定地形列分配任务：约 15% 环境始终在平地接收零指令，约 30% 始终在平地练习移动，其余 55% 在复杂地形移动。分组在重置和课程升级后保持不变，每卡 1024 环境时分别为 154、307、563 个。站立组使用正常物理仿真和策略控制，持续学习原地站稳。

移动组每隔 2～5 秒重新采样指令，前进/倒退各 28%，横移/原地转向各 14%，混合运动 10%，停稳保持 6%。前后速度范围 ±0.8 m/s，横移 ±0.35 m/s，转向 ±0.8 rad/s；纯前进、倒退、横移和转向的幅值均至少为上限的 25%。初始朝向随机覆盖 ±π。

奖励改为双向速度跟踪（`std=0.28`）、机身相对地面的高度、姿态与关节约束，保留并适度加强动作平滑与非轮部位接触惩罚，移除会误伤低速横移/慢转的 `stand_still_without_cmd`。站立组增加默认腿姿、机身漂移、旋转和轮速惩罚；平地组增加保持机身水平和温和的默认腿姿惩罚。这些额外平地姿态约束不施加到复杂地形组，以保留抬腿和适应地形的空间。越出地形块的超时判定对前后左右对称，摔倒和机身/髋部触地仍会终止。恢复温和的 `push_robot`（间隔 8～14 s，40% 环境免推扰），暂不开启持续外力 `sustained_push_robot`。

`TrackingTerrainCurriculum` 会分项上报复杂地形平均等级、各非平地子地形等级、站立/平地移动/复杂地形三组跟踪率、六个运动模式（前进/倒退/横移/转向/混合/停稳）的**逐帧**跟踪率（EMA，由 `BalancedVelocityCommand._update_metrics()` 按每步真实 `command_mode` 累计，不混杂切指令前后成绩）及复杂地形失败率。Actor 仍为 6×57 维历史输入、16 维动作，critic 仍为 255 维，网络结构、动作顺序、滤波和策略周期保持与检查点一致。PPO 熵系数调回 `0.005` 抑制动作噪声膨胀；通过 `as2w.py train --reset-optimizer` 续训时，只恢复模型与估计器权重，重置优化器动量并使用 `config.yaml` 中配置的初始学习率 `0.0005`。

从仓库根目录用 tmux 启动（通过 `experiments/archive/him-allterrain/resume_allterrain_6gpu.sh` 统一委托给 `as2w.py` + `experiments/archive/him-allterrain/config.yaml`），共 6 张 GPU、每卡 1024 个环境：

```bash
tmux new-session -d -s as2w-allterrain -c "$PWD" \
  bash -o pipefail -c 'bash experiments/archive/him-allterrain/resume_allterrain_6gpu.sh 2>&1 | tee outputs/allterrain_v2_6gpu.log'
tmux set-option -t as2w-allterrain remain-on-exit on
tmux attach -t as2w-allterrain
```

默认从 `him-allterrain/2026-12-21_08-12-36_resume4000_allterrain_6gpu/model_6750.pt` 续训，并可通过 `RESUME_EXP`、`RESUME_RUN`、`RESUME_CKPT`、`RUN_NAME` 环境变量或追加 `as2w.py train` 参数（例如 `--iterations 1`）覆盖。也可以直接调用统一入口预览命令：

```bash
.venv-train/bin/python as2w.py --dry-run train --exp him-allterrain --gpus 6 \
  --ckpt 6750 --run 2026-12-21_08-12-36_resume4000_allterrain_6gpu \
  --reset-optimizer --run-name v2_from6750_allterrain_6gpu
```

新日志写入 `logs/rsl_rl/him-allterrain/`，每 250 轮保存一次；训练终端会同步打印 `Learning rate`、`Velocity est. loss` 与 `Swap loss`。已有同名 tmux 会话时直接 attach，避免重复启动。按 Ctrl+B 再按 D 可脱离会话，训练继续。

离线行为回归：

```bash
.venv-train/bin/python -m pytest tests/test_all_terrain.py tests/test_rough_policy.py tests/test_experiments.py -q
```

`AS2W-AllTerrain-HIM-Play-v0` 将 `standing_fraction` 设为 `0.0`，因此默认单环境回放（`as2w.py play --exp him-allterrain --ckpt ...`）也会正常接收移动指令而不是停在站立组。对比新旧检查点时，请在**固定难度行、固定五组指令、相同种子**下运行：

```bash
CUDA_VISIBLE_DEVICES=<空闲卡号> .venv-train/bin/python training/scripts/eval_allterrain.py \
  logs/rsl_rl/him-allterrain/<RUN>/model_<CKPT>.pt --level 2 --num-envs 40 --seed 42
```

离线检查不能替代 Isaac 物理训练验收。后续按平地前进、倒退、左右横移、左右转向、静止及不同高度上下楼梯分别回放和统计；在中间检查点确认倒退跟踪和站立已经改善，再评估更难楼梯。额外 4000 轮的学习效果需由回放确认。

2026-12-21 v1 旧配置记录（8×8 m 地形、`entropy_coef=0.01`、无推扰、全量恢复优化器）：物理验收目录为 `logs/rsl_rl/him-allterrain/2026-12-21_08-08-35_smoke_allterrain_6gpu/`，控制台日志为 `outputs/allterrain_smoke_6gpu.log`；正式运行目录为 `logs/rsl_rl/him-allterrain/2026-12-21_08-12-36_resume4000_allterrain_6gpu/`，控制台日志为 `outputs/allterrain_resume_6gpu.log`。该运行已在保存 `model_6750.pt` 后手动停止（实测已能上最低台阶，但稳定性仍一般），**其结果不能直接用于证明当前 v2 配置有效**。

2026-12-21 v2 优化状态（10×10 m 地形、`entropy_coef=0.005`、逐帧方向指标、温和 `push_robot`、`--reset-optimizer` 续训）：已完成纯 CPU 离线回归（训练环境 18 passed、本地环境 29 passed），尚未在真实 GPU 上重新训练；后续需用空余 GPU 启动训练，并用 `eval_allterrain.py` 在固定地形、固定指令与相同种子下对比新检查点与 `model_6750.pt`。
