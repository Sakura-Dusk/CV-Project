# PushT · Flow → Contact

当前主实验在二维 PushT 环境中跟踪一条 BIT* 路径。模型为每个短 Flow 的候选接触点评分，规划器预演不同材料点的推动效果，决定每段的接触点和时长。圆形推杆沿法向推动物块，同一段可以跨过多个 Flow。

## 运行主实验

在仓库根目录使用现有的 `.venv-pusht` 环境。自动预测、推动并录制 MP4 只需运行

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py --auto-record
```

默认视频写入 `outputs/pusht_normal_seed0_<时间戳>.mp4`。可用 `--video PATH` 指定文件，`--headless` 关闭窗口，`--video-fps 100` 以仿真原速播放。默认录制帧率为 60 fps。

| 目的 | 命令 |
|---|---|
| 手动查看预测和推动 | `.venv-pusht/bin/python pusht_flow_contact_viz.py` |
| 仅检查模型和规划器 | `.venv-pusht/bin/python pusht_flow_contact_viz.py --headless --once` |
| 无窗口执行闭环 | `.venv-pusht/bin/python pusht_flow_contact_viz.py --headless --auto-replan` |
| 直接施力对照 | `.venv-pusht/bin/python pusht_flow_contact_viz.py --headless --auto-replan --push-backend force` |

手动模式按 `P` 预览计划，`E` 执行，`R` 重置，`Esc` 退出。默认使用 `--env feedback --flow-planner generator --adaptive-policy trajectory --push-backend normal`。推杆预接触安全余量为 4 px，可用 `--push-safety-margin` 调整。

## 环境、数据和权重

- 可视化环境的基础依赖见 [requirements-pusht.txt](requirements-pusht.txt)。默认 BIT* 还需要 Open3D 和编译好的 [object_planner_py](third_party/Receding-Horizon-Pushing/third_part/new_object_planner/README.md)。安装步骤见[环境配置](REMOTE_TRAINING.md#7-接入-pusht-可视化)。
- 默认权重为 `outputs/flow_contact_ddp_4gpu_bs32/best.pt`，几何模板为 `train/sample_000.npz`。`outputs/` 不随 Git 分发。可用 `--checkpoint` 和 `--geometry-template` 指定自己的文件。旧权重 `outputs/flow_contact/best.pt` 的输入为 12 个特征，无法直接加载到现有的 14 特征编码器。
- `train_contact.py` 读取 `train/` 下的 NPZ。训练和可视化可以使用不同环境。参阅[训练与评测](TRAINING.md)、[远程训练](REMOTE_TRAINING.md)、[数据格式](data_format.md)和[模型结构](model_architecture.md)。

## 代码与实验记录

| 内容 | 入口 |
|---|---|
| 模型 Flow 和控制参考步、换点与重规划 | [规划说明](adaptive-flow-planning.md) · [实现](adaptive_force_trajectory.py) |
| 接触筛选、推杆跟踪、直接施力和诊断字段 | [控制层设计](Project/control-layer-implementation.md) · [推杆实现](adaptive_pusher.py) · [候选筛选](adaptive_contact_reachability.py) |
| 生成器与几何 | [Flow 采样](pusht_generator/pusht_generator/generate.py) · [几何工具](flow_contact_generator/) · [多形状协议](2d-geometry-generation.md) |
| PushAny 多形状数据、Gym、训练和评测 | [PushAny 使用手册](PUSHANY_README.md) |
| Lookup、Multiscale、四步窗口与阶段记录 | [历史实验索引](archive/README.md) |
