# PushT RHP 可视化

这个仓库提供一个基于 `gym-pusht` 的交互式 PushT 环境。程序使用 RHP contact predictor 根据物体的短时目标运动预测接触点、推动方向和推动距离，并把预测结果叠加到 pygame 窗口中。按键后，程序会规划推杆到接触位置，执行一次推动，并检查实际接触是否符合预测。

远程主机的 clone、环境配置与 Flow → Contact 训练流程见 [`REMOTE_TRAINING.md`](REMOTE_TRAINING.md)；训练参数与产物说明见 [`TRAINING.md`](TRAINING.md)。

## 环境要求

- Linux、macOS 或 Windows
- Python 3.10–3.12
- 交互模式需要可以打开 pygame 图形窗口的桌面会话；服务器可使用下文的无窗口入口
- 运行官方 RHP 预测器时需要仓库中提供的模型检查点

依赖清单位于 [`requirement_list.txt`](requirement_list.txt)。默认安装 CPU 版 PyTorch，不要求 CUDA。

## PushAny：多形状接触训练与评测

PushAny 扩展的 [阶段目标与进度](Project/flow-contact-5.3-goals.md) 单独记录。目前已实现 [ShapeAsset 几何核心](Project/flow-contact-pushany-candidate-contract.md)、[PNG/JPEG/SVG 导入](Project/flow-contact-pushany-import-implementation.md)、[通用 PushAny gym](Project/flow-contact-pushany-env-implementation.md) 和 [PushAny 浏览器入口](Project/flow-contact-pushany-web-implementation.md)：导入结果保留孔洞并生成每区域 256 个合法候选，且可以在无墙 Pymunk 环境中实际推动。

[逐点响应采集](Project/flow-contact-pushany-bank-implementation.md) 支持外部 256 候选的真实短推、完整物理子步、失败状态、hold、重放质检和断点续采，入口为 `pushany_bank.py`。[短 flow 与覆盖率标签](Project/flow-contact-pushany-labels-implementation.md) 已支持复用这些响应生成全子步峰值、独立校准集与带掩码的训练样本，入口为 `pushany_labels.py`。

给训练／评测使用者的独立安装、数据加载、Gym 接口和示例见 [PushAny 使用手册](PUSHANY_README.md)。`pushany-contact-gym` 提供 `PushAnyContact-v0` 接触选择任务和 `PushAnyRaw-v0` 工具控制环境，不依赖 RHP 检查点；实现记录见 [多形状数据和 Gym](Project/flow-contact-pushany-release-implementation.md)。

当前 [PushAny 正式数据](Project/flow-contact-pushany-data.md) 有 26 个大写字母及五角星、箭头、C 形和圆环，共 30 个完整采集形状，位于 `data/pushany/mixed-v1/`；代码、数据和文档随 PR 提交，克隆后执行 `pip install .` 即可训练评测。

## 安装

```bash
git clone https://github.com/konpaku-ming/CV-Project.git
cd CV-Project

python3 -m venv .venv
source .venv/bin/activate       # Windows PowerShell 使用 .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirement_list.txt
```

在 Windows 上，如果系统禁止创建符号链接，检查点目录需要手动补齐。PowerShell 可以执行下面的命令。

```powershell
New-Item -ItemType Directory -Force third_party\Receding-Horizon-Pushing\RHP_OCP\checkpoints | Out-Null
Copy-Item -Recurse -Force `
  third_party\Receding-Horizon-Pushing\RHP_OCP\model_100 `
  third_party\Receding-Horizon-Pushing\RHP_OCP\checkpoints\model_100
```

Linux 和 macOS 可以检查模型路径是否存在。

```bash
ls third_party/Receding-Horizon-Pushing/RHP_OCP/checkpoints/model_100/checkpoint_epoch_149.pth
```

如果该命令找不到文件，可以直接复制模型目录。

```bash
mkdir -p third_party/Receding-Horizon-Pushing/RHP_OCP/checkpoints
cp -r third_party/Receding-Horizon-Pushing/RHP_OCP/model_100 \
  third_party/Receding-Horizon-Pushing/RHP_OCP/checkpoints/model_100
```

## 启动官方 RHP 预测

在仓库根目录运行下面的命令。

```bash
python pusht_rhp_visualize.py \
  --backend rhp \
  --rhp-root third_party/Receding-Horizon-Pushing
```

程序启动后会打开 PushT 窗口。鼠标控制推杆的位置，物体是场景中的 T 形块，目标区域由环境显示。

## 浏览器交互（无桌面的服务器）

如果通过 SSH 使用服务器，可以在浏览器中交互操作同一个 PushT 环境、RHP 模型和推动执行器，无需图形桌面或新增依赖。

```bash
source .venv/bin/activate
python pusht_rhp_web.py --backend rhp --port 8873
```

服务启动后，在同一台机器的浏览器打开 `http://127.0.0.1:8873`。如果浏览器位于自己的电脑，在连接该服务器时增加端口转发：

```bash
ssh -L 8873:127.0.0.1:8873 <你的服务器 SSH 地址>
```

然后在自己电脑的浏览器打开 `http://127.0.0.1:8873`。服务只监听服务器的本机地址。保留原有跳板机、SSH 端口等连接参数即可。

- 在画布内移动鼠标，圆形小球会跟随；离开画布后停止更新鼠标目标。
- 按 `P` 或点击“预测”，查看接触点、推动方向与参考 flow；再按 `E` 执行一次推动。
- 按 `A` 自动重规划并推动，最多执行 `--max-replans` 次（默认 30）。
- 按 `Esc` 停止算法并返回手动操作；随后移动鼠标即可接管小球。
- 按 `R` 重置到相同 seed 的初态；按 `S` 保存轨迹到 `runs/web-episode.npz`。算法执行期间这两个操作会在当前推动结束后处理。

网页按钮与键盘操作对应。算法运行时暂停鼠标接管，执行结束后需要再次移动鼠标才会恢复随动。终端按 `Ctrl+C` 关闭服务。

## 服务器无窗口运行

在没有 `DISPLAY` 的 Linux 服务器上，使用下面的入口自动预测、接近、推动和重新规划。它复用交互入口的执行器，通过 SDL dummy 驱动绘制并录制，不需要 X11 或额外的图形桌面。

```bash
source .venv/bin/activate
python pusht_rhp_headless.py --backend rhp --seed 0 --replans 3
```

不加载模型的几何基线也可以用相同入口检查。

```bash
python pusht_rhp_headless.py --backend geometry --seed 0 --replans 1
```

默认每次在 `runs/` 下创建独立目录，并在终端打印路径。可用 `--output-dir runs/my-run` 指定目录；已有运行产物的目录不会被覆盖。每次运行保存：

- `rollout.mp4`：参考 flow、预测接触、推杆路径和真实接触的录屏。
- `initial.png` / `final.png`：初态与末态截图。
- `episode.npz`：`states`、`actions`、`contacts`，其中 contacts 的每行是 `[step, x, y, nx, ny, impulse_x, impulse_y, distance]`。
- `summary.json`：步数、接触事件数量、位姿、覆盖率和每次推动的接触确认结果。

运行完成表示预测和仿真链路可执行。是否达到 PushT 目标单独由 `summary.json` 中的 `task_success` 表示；`contact_events` 统计物理子步的接触记录，不能视为独立推动次数。`final_executor_status` 是执行器退离后的状态，接触是否确认请看 `contact_confirmed`。

本机环境版本和首次运行结果见 [LOCAL_RUN.md](LOCAL_RUN.md)。

## 使用响应库从 flow 检索 contact

原浏览器、无窗口和 pygame 入口均支持 `--backend lookup-multiscale`。它保留现有 `ShortFlowPlanner` 生成的参考 flow，联合检索64个接触位置与2/5/10/20px推距，并允许hold。每0.03秒检查是否超过95%覆盖率，命中后停止本轮推动。上游 flow 来自规划器；这一步没有接入独立的 flow 预测网络。

```bash
.venv/bin/python pusht_rhp_web.py --backend lookup-multiscale --port 8874 --seed 0
.venv/bin/python pusht_rhp_headless.py --backend lookup-multiscale --seed 0 --replans 3
```

浏览器按 `P` 预览，`E` 按当前状态重新计算并推动，`A` 连续重规划。`--backend lookup`保留固定20px检索；`--backend rhp-contact`将原模型接触投影到相同合法候选，两者也采用相同的在线成功检测。

[新版交互 demo](runs/pusht-multiscale-closed-loop-v1/demo.html)可切换全部10个初态及三组方法，并分别查看首次到达和真实制动、退离后的状态。多推距组10/10首次到达、9/10停止后保持；固定20px加在线停止为8/10与6/10。[完整结果、视频与复跑命令](Project/flow-contact-multiscale-results.md)。

[旧版固定推距结果](Project/flow-contact-lookup-closed-loop-demo.md)只在整段推动结束后检查成功，其1/10不能等同于过程中首次到达率。

本分支附带完整响应库、clean查询、结果摘要和独立HTML/video，可在克隆后直接运行检索或查看demo。闭环实验的大体积逐子步原始日志保留在采集机器；重新审计或生成媒体前需复跑至新目录，详见[发布文件与复现范围](Project/flow-contact-release.md)。

## 按键操作

| 按键 | 操作 |
| --- | --- |
| 鼠标 | 在没有执行预测推动时移动推杆 |
| `P` | 计算一次短时 flow 对应的 RHP 接触预测 |
| `E` | 执行当前预测的一次推动 |
| `A` | 自动重复预测、执行和重新规划，直到到达目标或达到次数上限 |
| `R` | 重置环境 |
| `S` | 将当前轨迹保存到 `data/pusht_rhp_episode.npz` |
| `Esc` | 退出程序 |

按下 `P` 后，窗口会显示参考 flow、预测接触点、推动方向、推动距离和最近的接触事件。按下 `E` 才会执行该预测。

## 其他启动方式

使用轻量的几何后端检查 PushT 可视化和执行流程，不加载 RHP 模型。

```bash
python pusht_rhp_visualize.py --backend geometry
```

使用不依赖模型的适配器冒烟后端。

```bash
python pusht_rhp_visualize.py --dry-run
```

运行 Feedback Pusher-Slider physics baseline。该实验使用无墙的 1024 像素工作空间、PushT oracle state 和 Family-of-Modes MPC。

```bash
python feedback_pusht_baseline.py \
  --episodes 1 \
  --seed 0 \
  --max-steps 200 \
  --max-replans 30 \
  --steps-per-flow 40 \
  --flow-step 30 \
  --flow-angle-deg 10
```

将短步 Flow planner 切换为 RHP 仓库中的 BIT* object planner。baseline 使用 1024 像素无墙空间，因此 BIT* 适配也关闭固定墙点云。

```bash
python feedback_pusht_baseline.py \
  --flow-planner bitstar \
  --rhp-root third_party/Receding-Horizon-Pushing
```

Feedback baseline 支持实时 pygame 窗口和 MP4 导出。画面会显示最终目标、当前短 Flow 目标、推动器转移路径、预测接触点、实际接触点、推动器目标位置和 coverage。窗口中按 `Space` 可以暂停或继续，按 `Esc` 停止当前 rollout。

只导出视频可以在无桌面窗口的环境运行。

```bash
python feedback_pusht_baseline.py \
  --flow-planner bitstar \
  --rhp-root third_party/Receding-Horizon-Pushing \
  --episodes 1 \
  --seed 0 \
  --max-steps 200 \
  --max-replans 30 \
  --steps-per-flow 40 \
  --video outputs/feedback_pusht_seed0.mp4
```

同时打开窗口并导出视频可以加入 `--render`。

```bash
python feedback_pusht_baseline.py \
  --flow-planner bitstar \
  --rhp-root third_party/Receding-Horizon-Pushing \
  --episodes 1 --seed 0 --max-steps 200 --max-replans 30 \
  --steps-per-flow 40 \
  --render --video outputs/feedback_pusht_seed0.mp4
```

`--video-fps` 默认为 10，与 gym 的控制频率一致。视频画布使用当前 baseline 的 1024 像素工作空间。
`--steps-per-flow` 默认为 40。它限制单个短 Flow 的 MPC action 数量，`--max-steps` 仍限制整个 episode 的 action 数量。

Feedback baseline 的接触选择器会遍历 T 块 8 条边，每条边采样 5 个候选点，先用 motion-cone 短时 SE(2) 评分筛选，再用完整 Feedback MPC 和推动器转移路径检查确定最终接触点。
候选 shortlist 会保持不同 face 的多样性，避免同一条边的多个采样点占满完整 MPC 评估名额。
shortlist 同时强制保留内法向最匹配目标平移方向的候选，避免 motion-cone 快速评分偏好切向滑动时排除正确的推动边。

同时显示官方 RHP 和几何后端的预测结果。

```bash
python pusht_rhp_visualize.py \
  --backend compare \
  --rhp-root third_party/Receding-Horizon-Pushing
```

## Flow → Contact 接触热区

训练好的 `outputs/flow_contact/best.pt` 可以接入 PushT：BIT* 先给出一个短步目标位姿，`FlowContactModel` 预测 256 个边界点的接触分数，窗口用蓝→红热区标出。

```bash
python pusht_flow_contact_viz.py \
  --checkpoint outputs/flow_contact/best.pt \
  --rhp-root third_party/Receding-Horizon-Pushing
```

按 `P` 规划一次短步 flow 并显示热区，`R` 重置，`Esc` 退出，鼠标移动推杆。脚本默认从 `train/sample_000.npz` 读取 256 点边界模板；训练数据使用面积质心坐标系，不能改用 `tee_boundary_local()` 重新采样。

短步规划默认使用 `flow_contact_generator` 的约定：以 thin-solid 点云中心为规划参考点，取 `path[1]`，平移和旋转分别截断到 17 px 和 0.21 rad；`--flow-step` 和 `--flow-angle-deg` 的默认值也相应为 17 和 12.03。需要旧行为时用 `--flow-planner bitstar`（body 原点、第一个超容差节点、30 px/10°），纯线性短步用 `--flow-planner linear`。

在 `--env feedback` 模式下，按 `P` 后可以按 `E` 执行一次推动：按模型分数从高到低取**第一个**通过过滤的点（默认跳过内凹/reflex 角点、遮挡点和推杆无法无碰撞接近的点；外凸/convex 角点会正常尝试），只推一次，不再做多候选模拟。相关参数为 `--push-backend`、`--push-top-k`、`--push-allow-corners`、`--push-allow-occluded` 和 `--normal-*`。推动结束后热区会被清空，需要重新按 `P`。

`--push-backend normal`（默认）是单次缓慢法向推动控制器：从数据采集器的 `ready` 点出发，沿内法向以 `--normal-step-pixels`（默认 0.75 px / 0.1 s）推进。推多远由短 flow 在接触点内法向上的分量给出：

```text
flow_push = dot(flow_ref_world[index], inward_normal)
push_distance = clip(flow_push, --normal-min-push, --normal-max-push)
max_travel = contact_travel + push_distance + --normal-overshoot
```

默认 `--normal-overshoot 0`，即推到 feed-forward 估计的位置就停。实际推动时每个物理子步仍然测量短目标覆盖率：连续 `--normal-patience` 步不提升，或覆盖率比历史最佳下降 `--normal-drop-tolerance`，就停止。

转移和回退优先使用 `PusherTransitPlanner(safety_margin=8.0)`：由于 `ready` 只有约 2 px 余量，先规划到 `ready` 外侧 12 px 的 pre-ready 点，再沿外法向以小步直线接近 `ready`；回退时先沿外法向释放，直到推杆中心在 8 px 裕量下自由，再规划到安全点。

如果 T 形凹槽把沿法向的可用距离压在 8 px 以下（例如 seed 4 的 19.69 px），规划裕量会自动降级为 4/2/1 px；仍无法规划时返回 `normal_transit_failed`。如果推杆初始位置已经和方块重叠（例如 seed 6），返回 `normal_start_in_collision`，需要先重置或移开推杆。`transit_contacts` 记录转移阶段的实际接触事件数，正常应为 0。

`--push-backend generator` 复现数据采集器的固定开环推动：预计算 `ready`/`end`，以 10 Hz、`k_p=100, k_v=20` 直线推到 `end`，共 10 个 control steps。`--push-backend mpc` 使用 `feedback_pusht_baseline.py` 的 Family-of-Modes MPC，`--push-steps` 控制其步数预算。

距离方案在 seed 1 上的对比（feedback，同一个 top-1 接触点）：

| 方案 | push distance | peak coverage | final coverage |
|---|---:|---:|---:|
| flow 投影 | 25.36 px | 0.856 | **0.843** |
| fixed 10 px | 10 px | 0.745 | 0.746 |
| fixed 20 px | 20 px | 0.856 | 0.833 |
| fixed 30 px | 30 px | 0.856 | 0.809 |

四个 seed 的 flow 距离方案（同一个 top-1 接触点）：

| seed | initial | peak | final | flow distance | transit contacts |
|---|---:|---:|---:|---:|---:|
| 0 | 0.645 | 0.761 | 0.761 | 17.09 px | 0 |
| 1 | 0.525 | 0.856 | 0.843 | 25.36 px | 0 |
| 2 | 0.534 | 0.848 | 0.849 | 24.64 px | 0 |
| 3 | 0.524 | 0.809 | 0.808 | 24.89 px | 0 |

在修复转移路径之前，推杆会在到达 `ready` 前擦到方块，使 seed 0/2/3 的推动结果明显变差；现在 `transit_contacts=0`，四个 seed 都能提升 short coverage。

角点法向：`flow_contact_generator` 的 `probe_geometry` 只使用面法向，没有径向角点法向；`active_tee_face` 在默认 `corner_tolerance=1.0` 时会把离顶点约 1 px 的材料点吸附到角点，并返回从 gym COG 指向角点的径向法向。两者并不一致。当前 normal/generator 后端的实际推动使用 `probe_geometry` 的材料点和面法向，红色接触标记也绑定该材料点；MPC 候选同样用 generator 点/面法向构造 `ContactApproach`，并用 `corner_tolerance=1e-4` 做面分类。

模型输入不受这个角点法向问题影响：`predict_heatmap()` 的 `normals_local` 直接来自 `train/sample_000.npz` 的训练模板（面法向），feedback 环境只影响当前位姿和 world 坐标，不会改写模型输入的 `normals_local`。

flow 投影给出 25.36 px，实测峰值出现在 25.31 px，误差约 0.05 px。seed 0/2/3 的 top-1 接触点本身不能提升短目标覆盖率，最终 coverage 会下降；这是接触选择的问题，不是距离估计的问题。

`generator` 模式复用了 `flow_contact_generator` 的参考点和短步规则，但 `--env feedback` 仍是 1024 无墙场景；生成器数据是 512 有墙场景。需要更接近数据场景时用 `--env gym`。

热区颜色默认按当前预测的 min/max 归一化到 0–1：最低分映射为蓝色，最高分映射为红色（1.0），图例固定标 `0.00`–`1.00`，面板中的 `score range` 仍显示本次 raw min/max。按 `P` 时只绘制热区色带，不绘制选点圆圈或 top-k 标记。需要直接按 raw 0–1 分数着色时加 `--score-scale absolute`。

无窗口环境可以导出单帧：

```bash
python pusht_flow_contact_viz.py \
  --headless --once \
  --save-frame outputs/flow_contact/heatmap.png
```

使用 Feedback baseline 的 1024 像素无墙环境（`PushTFeedbackEnv` + `FeedbackVisualizer`）：

```bash
python pusht_flow_contact_viz.py \
  --env feedback \
  --checkpoint outputs/flow_contact/best.pt \
  --rhp-root third_party/Receding-Horizon-Pushing
```

`--env feedback` 使用 `goal_pose=[512, 512, π/4]`、关闭墙体，并让 BIT* 使用 `world_size=1024`；鼠标坐标会从 768 像素窗口缩放到 1024 像素工作空间。

### 自动 replan 与视频

`--auto-replan` 会从指定 seed 开始自动重复 P 和 E，直到全局 coverage ≥ 0.95 或达到 `--max-replans`：

```bash
python pusht_flow_contact_viz.py \
  --env feedback \
  --auto-replan \
  --seed 0 \
  --max-replans 40 \
  --checkpoint outputs/flow_contact/best.pt \
  --rhp-root third_party/Receding-Horizon-Pushing \
  --video outputs/flow_contact/auto_seed0.mp4
```

- `--video` 使用 `FeedbackVisualizer` 的 1024×1024 MP4 writer，记录热区、转移、推动和回退帧；
- `--video-fps` 默认 10；
- 无桌面环境可以加 `--headless`，SDL 使用 dummy driver，视频仍会保存；
- 自动模式使用与 E 相同的 top-1 normal 推动；如果推杆初始与方块重叠或所有候选都无法规划，会打印原因并停止。

## 常用参数

```bash
python pusht_rhp_visualize.py \
  --backend rhp \
  --rhp-root third_party/Receding-Horizon-Pushing \
  --points 64 \
  --flow-step 30 \
  --flow-angle-deg 10 \
  --max-replans 30 \
  --seed 0
```

- `--points` 设置 T 形块边界采样点数量。
- `--flow-step` 限制每次短时 flow 的最大平移像素数。
- `--flow-angle-deg` 限制每次短时 flow 的最大旋转角度。
- `--max-replans` 设置 `A` 键的最大重规划次数。
- `--damping` 设置 PushT 的 Pymunk 空间阻尼。
- `--save` 修改 `S` 键保存的轨迹路径。

## 可选的 BIT* flow planner

默认使用线性短时 flow planner，运行官方 RHP 预测不需要 Open3D 或 C++ 规划器。若需要让 BIT* 规划短时目标，额外安装 Open3D，并编译本地 `object_planner_py`。

```bash
python -m pip install open3d==0.19.0 scikit-build-core nanobind
python -m pip install -e third_party/Receding-Horizon-Pushing/third_part/new_object_planner
```

Linux 还需要 C++17 编译器、CMake 和 Eigen 3.3+。启动命令如下。

```bash
python pusht_rhp_visualize.py \
  --backend rhp \
  --rhp-root third_party/Receding-Horizon-Pushing \
  --flow-planner bitstar
```

## 常见问题

### `ModuleNotFoundError: No module named 'pygame'`

确认已经激活 `.venv`，然后重新执行依赖安装命令。

```bash
source .venv/bin/activate
python -m pip install -r requirement_list.txt
```

### `Unable to load the official RHP predictor`

确认 `--rhp-root` 指向包含 `RHP_OCP` 的目录，并确认下面的检查点文件存在。

```text
third_party/Receding-Horizon-Pushing/RHP_OCP/checkpoints/model_100/checkpoint_epoch_149.pth
```

### `pygame.error` 或窗口无法打开

交互式窗口需要图形桌面会话。通过 SSH 使用交互窗口时需要配置 X11 forwarding，或者在本机桌面终端中运行。无窗口服务器可使用 `pusht_rhp_headless.py` 自动执行并保存录屏；Feedback 基线也可使用其 `--video` 参数导出 MP4。`--help`、`--dry-run` 和几何后端可用于导入检查或冒烟测试。

### RHP 预测可以显示，但推动没有发生

程序会先规划推杆到预测接触点，再检查接触事件。窗口顶部状态栏会显示 `TRANSIT`、`CONTACT`、`PUSH` 和阻塞原因。可以降低 `--flow-step`，或用 `R` 重置环境后重新按 `P` 和 `E`。
