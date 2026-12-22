# PushT · Flow → Contact

当前主实验在二维 PushT 环境中跟踪一条 BIT* 路径。模型为每个短 Flow 的候选接触点评分，规划器预演不同材料点的推动效果，决定每段的接触点和时长。圆形推杆沿法向推动物块，同一段可以跨过多个 Flow。

## 运行主实验

在仓库根目录创建并使用独立的 `.venv-pusht` 环境，依赖见 `requirements-pusht.txt`。自动预测、推动并录制 MP4 只需运行

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py --auto-record
```

默认视频写入 `outputs/pusht_normal_seed0_<时间戳>.mp4`。可用 `--video PATH` 指定文件，`--headless` 关闭窗口，`--video-fps 100` 以仿真原速播放。默认录制帧率为 60 fps。

PushT 和 PushAny 现在共用最新的几何感知七字段模型。PushT 命令默认加载
`runs/flow-contact-final-gpu4567/best.pt`，并使用 `training/assets/pusht.npz`
以及 `training/samples/pusht/sample_000.npz` 提供完整几何、环偏移、惯量和候选点输入。

| 目的 | 命令 |
|---|---|
| 手动查看预测和推动 | `.venv-pusht/bin/python pusht_flow_contact_viz.py` |
| 仅检查模型和规划器 | `.venv-pusht/bin/python pusht_flow_contact_viz.py --headless --once` |
| 无窗口执行闭环 | `.venv-pusht/bin/python pusht_flow_contact_viz.py --headless --auto-replan` |
| 直接施力对照 | `.venv-pusht/bin/python pusht_flow_contact_viz.py --headless --auto-replan --push-backend force` |

手动模式按 `P` 预览计划，`E` 执行，`R` 重置，`Esc` 退出。默认使用 `--env feedback --flow-planner generator --adaptive-policy trajectory --push-backend normal`。推杆预接触安全余量为 4 px，可用 `--push-safety-margin` 调整。

## PushAny 第一版可视化

PushAny 使用最终七字段模型、1024px 无墙场景和直接法向作用力。控制层沿用 PushT adaptive 的轨迹策略，在一个 adaptive window 内预测全部细粒度 Flow，预演候选点的法向作用力轨迹，执行固定接触点的连续 stroke，并在实测路径偏差、停滞或计划耗尽时重规划。可视化窗口、规划状态面板、Flow/control 进度条、轨迹叠加、暂停和录制流程与 PushT 保持一致，物体轮廓替换为 ShapeAsset。推动过程中不显示候选分数热区。默认支持 `upper-Q`，目标位姿由 `seed` 确定。

```bash
.venv-pusht/bin/python pushany_flow_contact_viz.py --auto-record --seed 0
```

`--auto-record` 会打开窗口，自动运行结束后保持窗口直到按 `Esc` 或关闭窗口。仅运行一次 adaptive window 可以使用 `--headless --once`。视频旁边会保存 JSON 轨迹，其中包含每个 stroke 的接触点、目标位姿、重规划和作用力记录。后续形状可以通过 `--shape upper-G` 等参数切换。通过 SSH 或无桌面环境运行时只能生成 MP4，脚本会打印 SDL 离屏提示。

## 环境、数据和权重

- 可视化环境的基础依赖见 [requirements-pusht.txt](requirements-pusht.txt)。默认 generator 规划器还需要编译好的 `object_planner_py`，安装步骤见[远程环境说明](REMOTE_TRAINING.md#6-pusht-可视化)。
- PushAny 可视化默认权重为 `runs/flow-contact-final-gpu4567/best.pt`，默认数据根目录为 `training/`。这两个目录不随 Git 分发，缺少时可用 `--checkpoint` 和 `--training-root` 指定本地文件。旧版 12 特征权重无法直接加载到现有的 14 特征编码器。
- `train_flow_contact.py` 读取 `training/` 下的七字段数据。训练和可视化可以使用不同环境。参阅[训练与评测](TRAINING.md)、[远程训练](REMOTE_TRAINING.md)、[数据格式](data_format.md)和[模型结构](model_architecture.md)。

## 代码与实验记录

| 内容 | 入口 |
|---|---|
| 模型 Flow 和控制参考步、换点与重规划 | [控制层设计](Project/control-layer-implementation.md) · [实现](adaptive_force_trajectory.py) |
| 接触筛选、推杆跟踪、直接施力和诊断字段 | [控制层设计](Project/control-layer-implementation.md) · [推杆实现](adaptive_pusher.py) · [候选筛选](adaptive_contact_reachability.py) |
| 生成器与几何 | [Flow 采样](pusht_generator/pusht_generator/generate.py) · [几何工具](flow_contact_generator/) · [多形状协议](2d-geometry-generation.md) |
| PushT 与 PushAny 联合训练设计 | [模型输入与数据生成方案](Project/flow-contact-data-generation.md) · [七字段接口详解](Project/flow-contact-data-interface.md) · [DataLoader 组批](Project/flow-contact-data-interface.md#42-只在组批时填充-ring_offset) |
| PushAny 多形状可视化 | `pushany_flow_contact_viz.py` · `pushany_generator/` |
