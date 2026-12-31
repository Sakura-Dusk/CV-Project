# PushT · Flow → Contact

当前主实验在二维 PushT 环境中跟踪一条 BIT* 路径。模型为每个短 Flow 的候选接触点评分，规划器预演不同材料点的推动效果，决定每段的接触点和时长。圆形推杆沿法向推动物块，同一段可以跨过多个 Flow。

## 运行主实验

推荐使用统一入口。任务和输入来源只需要两个参数

```bash
# PushT，RGB 闭环输入
.venv-pusht/bin/python flow_contact_viz.py --task pusht --input rgb \
  --lerobot-root data/lerobot/pusht \
  --lerobot-endpoints configs/pusht_episode_endpoints.csv \
  --lerobot-episode 0 --auto-record

# PushT，精确仿真坐标输入
.venv-pusht/bin/python flow_contact_viz.py --task pusht --input state \
  --lerobot-root data/lerobot/pusht \
  --lerobot-endpoints configs/pusht_episode_endpoints.csv \
  --lerobot-episode 0 --auto-record

# PushAny，只支持精确仿真坐标输入
.venv-pusht/bin/python flow_contact_viz.py --task pushany --input state \
  --seed 0 --auto-record
```

PushT 的 RGB 模式只在初始化阶段使用真实 start、goal 和 pusher 状态来
建立物理场景。初始化之后，Flow 模型输入、路径误差、replan、goal 判断和
推动控制都使用 RGB 模块输出的位姿。碰撞和物理积分仍由模拟器执行。
PushT 的 state 模式以及 PushAny 沿用精确仿真坐标闭环。

旧的 `pusht_flow_contact_viz.py` 和 `pushany_flow_contact_viz.py` 入口仍然
可用。PushT 中 `--pose-source` 是 `--input` 的兼容别名。

当前目录约定如下

- `checkpoints/pushany/latest/` 保存唯一活动 checkpoint。
- `configs/` 保存实验配置和 LeRobot endpoint CSV。
- `training/` 和 `data/lerobot/` 保存当前训练与 RGB 输入数据。
- `docs/design/` 和 `docs/operations/` 保存设计与运行文档。
- `archive/` 保存旧 checkpoint、旧数据、历史视频和质检报告。

`runs/flow-contact-final-gpu4567-b16/best.pt` 仅作为旧命令的兼容软链接，
实际权重文件只有 `checkpoints/pushany/latest/best.pt` 这一份。

在仓库根目录创建并使用独立的 `.venv-pusht` 环境，依赖见 `requirements-pusht.txt`。自动预测、推动并录制 MP4 只需运行

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py --auto-record
```

默认视频写入 `outputs/pusht_normal_seed0_<时间戳>.mp4`。可用 `--video PATH` 指定文件，`--headless` 关闭窗口，`--video-fps 100` 以仿真原速播放。默认录制帧率为 60 fps。

PushT 和 PushAny 现在共用最新的几何感知七字段模型。PushT 命令默认加载
`checkpoints/pushany/latest/best.pt`，并使用 `training/train/assets/pusht.npz`
以及 `training/train/samples/pusht/sample_000.npz` 提供完整几何、环偏移、惯量和候选点输入。当前数据按 `training/train/` 和 `training/dev/` 分开保存，脚本会自动寻找对应文件。

| 目的 | 命令 |
|---|---|
| 手动查看 PushT state 预测和推动 | `.venv-pusht/bin/python flow_contact_viz.py --task pusht --input state` |
| 仅检查 PushT 模型和规划器 | `.venv-pusht/bin/python flow_contact_viz.py --task pusht --input state --headless --once` |
| 无窗口执行 PushT 闭环 | `.venv-pusht/bin/python flow_contact_viz.py --task pusht --input state --headless --auto-replan` |
| PushT 直接施力对照 | `.venv-pusht/bin/python flow_contact_viz.py --task pusht --input state --headless --auto-replan --push-backend force` |

### 512px 无墙无窗口闭环

下面两条命令使用同一个 LeRobot episode。`--headless` 不打开窗口，省略
`--auto-record` 和 `--video` 后也不会生成 MP4。终端会打印每个 stroke 的
JSON 结果和最终 `auto final coverage`。RGB 命令在每次模型 Flow 查询前重新
读取仿真器渲染的 512×512 图像，state 命令直接使用精确仿真坐标。

```bash
# PushT RGB 输入
.venv-pusht/bin/python flow_contact_viz.py \
  --task pusht --input rgb \
  --env feedback \
  --rgb-image-size 512 \
  --rgb-initial-frame simulator \
  --lerobot-root data/lerobot/pusht \
  --lerobot-endpoints configs/pusht_episode_endpoints.csv \
  --lerobot-episode 0 \
  --flow-planner linear \
  --adaptive-policy trajectory \
  --push-backend normal \
  --rgb-max-runtime-seconds 300 \
  --headless --auto-replan --max-replans 40 \
  --checkpoint checkpoints/pushany/latest/best.pt \
  --device cpu

# PushT state 输入
.venv-pusht/bin/python flow_contact_viz.py \
  --task pusht --input state \
  --env feedback \
  --lerobot-root data/lerobot/pusht \
  --lerobot-endpoints configs/pusht_episode_endpoints.csv \
  --lerobot-episode 0 \
  --flow-planner linear \
  --adaptive-policy trajectory \
  --push-backend normal \
  --headless --auto-replan --max-replans 40 \
  --checkpoint checkpoints/pushany/latest/best.pt \
  --device cpu
```

如果不使用 LeRobot 数据，可以删除 `--lerobot-root`、
`--lerobot-endpoints` 和 `--lerobot-episode`，再加入 `--seed 0`。RGB 的
`--rgb-image-size 96` 可以明显减少 CPU 配准时间，512px 更适合最终精度
评测。RGB 闭环默认最多运行 300 秒，达到上限后会停止当前 episode 并输出
最终 coverage。可以用 `--rgb-max-runtime-seconds SECONDS` 调整这个上限，参数
必须是正数。`--rgb-feedback-stride` 只控制物理子步的反馈刷新频率，每次模型调用
仍会刷新 RGB。

### LeRobot 全量 RGB 评测

`tools/evaluate_lerobot_pusht_rgb.py` 会读取 endpoint CSV 中的每个
episode，逐个运行 512×512 RGB 闭环，并将结果写入 CSV。物理场景仍由
LeRobot 的精确初始状态初始化，控制过程只使用模拟器最新渲染帧的 RGB
位姿估计。

```bash
.venv-pusht/bin/python tools/evaluate_lerobot_pusht_rgb.py \
  --lerobot-root data/lerobot/pusht \
  --lerobot-endpoints configs/pusht_episode_endpoints.csv \
  --checkpoint checkpoints/pushany/latest/best.pt \
  --output outputs/lerobot_pusht_rgb512_results.csv \
  --workers 2 \
  --device cpu
```

默认每个 episode 的 RGB 运行上限为 300 秒。中断后可以加入
`--resume`，只重跑结果文件中尚未完成的 episode。先做小规模检查时可以
使用 `--limit 3`，或用 `--start-episode` 和 `--end-episode` 指定范围。
默认同时运行 2 个 episode，可以用 `--workers` 调整并发数。
`success` 按最终物理 `final_coverage >= 0.95` 计算。`physics_steps` 是每个
stroke 的接触步数与推杆 transit 步数之和。输出列包括
`final_coverage`、`success`、`replans`、`point_changes`、`strokes`、
`physics_steps`、`elapsed_time`、`failure_reason`、`episode_id`、`seed` 和
`input_mode`。`elapsed_time` 包含该 episode 的子进程启动、模型加载和闭环
执行时间。

手动模式按 `P` 预览计划，`E` 执行，`R` 重置，`Esc` 退出。默认使用 `--env feedback --flow-planner generator --adaptive-policy trajectory --push-backend normal`。推杆预接触安全余量为 4 px，可用 `--push-safety-margin` 调整。

## RGB 位姿前端

`rgb_pose_frontend.py` 提供一个不需要额外训练的 gym-pusht RGB 适配器。它复用 gym-pusht 的 `LightSlateGray`、`LightGreen` 和 `RoyalBlue` 渲染颜色，先提取物体、目标和推杆连通域，再用已知 T 轮廓在二维 `SE(2)` 中配准。输出的 `current_object_pose`、`goal_object_pose` 和 `pusher_pose` 使用仿真器的 512 px 坐标系，`make_flow_contact_inputs` 会生成现有 Flow→Contact 模型需要的 `flow_ref`。

先安装仓库已有的 PushT 环境依赖

```bash
python -m pip install -r requirements-pusht.txt
```

`requirements-pusht.txt` 包含当前运行时直接使用的 Gymnasium、Pygame、Pymunk、
OpenCV、PyTorch、CVXPY、Clarabel、OSQP 和几何依赖。当前文件固定 CPU 版
`torch==2.5.1+cpu`，适合没有 CUDA 的机器。GPU 机器需要按照 PyTorch 官方
安装器选择匹配 CUDA 版本的 PyTorch，并替换这个 CPU wheel，否则
`torch.cuda.is_available()` 会保持为 `False`，模型推理会落到 CPU。

RGB 512px 的位姿注册包含已知 T 轮廓的角度和位移搜索，CPU 上会比 96px 明显
更慢。可以用下面的基准在不同机器上比较依赖、OpenCV 线程数和 PyTorch 后端

```bash
.venv-pusht/bin/python tools/benchmark_rgb_pose_frontend.py \
  --image-size 512 --episodes 10
```

当前环境的基准约为 512px 单帧 0.50 秒、96px 单帧 0.06 秒，PyTorch 为
`2.5.1+cpu` 且 CUDA 不可用。若其他机器的结果明显更慢，先检查
`torch.cuda.is_available()`、`opencv_threads`、Python 版本和 CPU 指令集，
再比较 `--image-size 96` 与 512 的差异。`pip check` 可用于确认依赖解析完整。

运行仓库测试时可以额外安装开发依赖

```bash
.venv-pusht/bin/pip install -r requirements-dev.txt
```

评测 100 个随机 reset 的视觉误差

```bash
.venv-pusht/bin/python tools/evaluate_rgb_pose_frontend.py --episodes 100 --save-overlay /tmp/rgb_pose_overlay.png
```

在主 viewer 中打开 RGB 规划输入。旧脚本名仍可用，下面的命令用于兼容已有实验记录

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py \
  --env gym --pose-source rgb --flow-planner linear \
  --headless --once --save-frame /tmp/rgb_flowcontact.png
```

新实验也可以直接使用统一入口

```bash
.venv-pusht/bin/python flow_contact_viz.py \
  --task pusht --input rgb --env gym --flow-planner linear \
  --headless --once --save-frame /tmp/rgb_flowcontact.png
```

512px feedback 闭环也可以使用相同开关

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py \
  --env feedback --pose-source rgb --auto-record
```

LeRobot PushT 数据可以用于设置 512px 无墙环境的精确初始状态。先安装可选依赖并下载数据集

```bash
.venv-pusht/bin/pip install -r requirements-lerobot-pusht.txt
.venv-pusht/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('lerobot/pusht', repo_type='dataset', local_dir='data/lerobot/pusht')"
```

如果同时提供 `configs/pusht_episode_endpoints.csv`，CSV 中的 T 起始位姿和目标位姿作为精确物理标定，LeRobot 第 0 帧的 `observation.state` 提供推杆位置。默认的 `--rgb-initial-frame simulator` 先用这些精确状态初始化 Pymunk，再由仿真器直接渲染原生 512×512 RGB，RGB 模块只接收这张图像，不读取 CSV 坐标。目标被遮挡时，时序目标跟踪器会拒绝低置信度目标更新并保持最近一次有效 RGB 估计。`--rgb-initial-frame dataset` 才会把 LeRobot 的 96×96 第 0 帧交给视觉模块。初始化以后环境由 Pymunk 推进，每次模型调用使用最新仿真 RGB

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py \
  --env feedback --pose-source rgb \
  --rgb-image-size 512 \
  --lerobot-root data/lerobot/pusht \
  --lerobot-endpoints configs/pusht_episode_endpoints.csv \
  --lerobot-episode 0 \
  --auto-record
```

可以用同一 episode 做 oracle 对照。`state` 模式不调用 RGB 前端，CSV 提供 T 起始和目标位姿，LeRobot 第 0 帧状态提供推杆位置

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py \
  --env feedback --pose-source state \
  --lerobot-root data/lerobot/pusht \
  --lerobot-endpoints configs/pusht_episode_endpoints.csv \
  --lerobot-episode 0 \
  --flow-planner linear --adaptive-policy trajectory \
  --push-backend normal --auto-record \
  --checkpoint checkpoints/pushany/latest/best.pt \
  --device cpu
```

当前实现支持标准 gym-pusht 和 512px feedback PushT 的 RGB-in-the-loop 仿真。RGB 前端只接收当前 RGB 图像，不读取环境坐标或目标位姿先验。LeRobot 模式先用 CSV 和 `observation.state` 设置精确物理状态，再将仿真器渲染的原生 512×512 帧交给前端。没有 LeRobot 状态时，使用模拟器本次 reset 产生的精确状态建立物理场景，RGB 只在 reset 之后开始提供控制反馈。目标位姿使用 `TemporalGoalPoseTracker` 进行时序门控。每次仍然处理最新 RGB，但只有目标 mask 面积、可见重叠、配准分数和位姿跳变都合理时才更新目标，否则保持最近一次高置信度 RGB 目标。物体和推杆始终使用当前帧估计。之后物理环境只由 Pymunk 实际状态推进，RGB 估计不会覆盖物体位置。每次模型 Flow 评分前都会重新生成最新 RGB 帧并重新估计位姿。若以后改用 SAM2，只需把三个二值 mask 传给 `estimate_from_masks`，轮廓配准和 Flow 接口不变。PushAny 的任意形状视觉识别尚未接入，因为当前前端的已知轮廓是 PushT 的 T 形。

trajectory 模式将候选 rollout 的路径容差保持为 `15 px`，PushT 真实执行的 `outside_path` 判定使用 `16 px`，以避免边界数值误差造成过早中止。

## PushAny 第一版可视化

PushAny 使用最终七字段模型、512px 无墙场景和直接法向作用力。控制层沿用 PushT adaptive 的轨迹策略，在一个 adaptive window 内预测全部细粒度 Flow，预演候选点的法向作用力轨迹，执行固定接触点的连续 stroke，并在实测路径偏差、停滞或计划耗尽时重规划。可视化窗口、规划状态面板、Flow/control 进度条、轨迹叠加、暂停和录制流程与 PushT 保持一致，物体轮廓替换为 ShapeAsset。推动过程中不显示候选分数热区。默认支持 `upper-Q`，目标位姿由 `seed` 确定。

512px 场景的默认目标平移距离为 `65–130 px`，可通过 `--goal-distance-min` 和 `--goal-distance-max` 覆盖。目标边界余量为 24 px。

```bash
.venv-pusht/bin/python pushany_flow_contact_viz.py --auto-record --seed 0
```

`--auto-record` 会打开窗口，自动运行结束后保持窗口直到按 `Esc` 或关闭窗口。仅运行一次 adaptive window 可以使用 `--headless --once`。视频旁边会保存 JSON 轨迹，其中包含每个 stroke 的接触点、目标位姿、重规划和作用力记录。后续形状可以通过 `--shape upper-G` 等参数切换。通过 SSH 或无桌面环境运行时只能生成 MP4，脚本会打印 SDL 离屏提示。

## 环境、数据和权重

- 可视化环境的基础依赖见 [requirements-pusht.txt](requirements-pusht.txt)。默认 generator 规划器还需要编译好的 `object_planner_py`，安装步骤见[远程环境说明](docs/operations/REMOTE_TRAINING.md#6-pusht-可视化)。
- PushAny 可视化默认权重为 `checkpoints/pushany/latest/best.pt`，该 checkpoint 已随 Git 分发。默认训练数据根目录为 `training/`，训练数据仍需在本地准备，缺少时可用 `--checkpoint` 和 `--training-root` 指定本地文件。旧版 12 特征权重无法直接加载到现有的 14 特征编码器。
- `train_flow_contact.py` 读取 `training/train/` 和 `training/dev/` 下的七字段数据。当前没有 contact-score 测试集，完整推动任务负责最终测试。训练和可视化可以使用不同环境。参阅[训练与评测](docs/operations/TRAINING.md)、[远程训练](docs/operations/REMOTE_TRAINING.md)、[数据格式](docs/design/data_format.md)和[模型结构](docs/design/model_architecture.md)。

## 代码与实验记录

| 内容 | 入口 |
|---|---|
| 模型 Flow 和控制参考步、换点与重规划 | [控制层设计](docs/design/control-layer-implementation.md) · [实现](adaptive_force_trajectory.py) |
| 接触筛选、推杆跟踪、直接施力和诊断字段 | [控制层设计](docs/design/control-layer-implementation.md) · [推杆实现](adaptive_pusher.py) · [候选筛选](adaptive_contact_reachability.py) |
| 生成器与几何 | [Flow 采样](pusht_generator/pusht_generator/generate.py) · [几何工具](flow_contact_generator/) · [多形状协议](docs/design/2d-geometry-generation.md) |
| PushT 与 PushAny 联合训练设计 | [模型输入与数据生成方案](docs/design/flow-contact-data-generation.md) · [七字段接口详解](docs/design/flow-contact-data-interface.md) · [DataLoader 组批](docs/design/flow-contact-data-interface.md#42-只在组批时填充-ring_offset) |
| PushAny 多形状可视化 | `pushany_flow_contact_viz.py` · `pushany_generator/` |
