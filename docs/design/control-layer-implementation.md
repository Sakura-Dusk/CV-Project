# 当前控制层实现与设计理由

## 1. 文档范围

本文记录 PushT 与 PushAny 可视化和 adaptive Flow 实验中 Action 控制层的实际实现。文档以以下文件的当前代码为准。

- `pusht_flow_contact_viz.py`
- `feedback_pusht_baseline.py`
- `adaptive_force_trajectory.py`
- `adaptive_pusher.py`
- `flow_contact_viewer.py`
- `pusht_adapter.py`
- `pusht_generator/pusht_generator/generate.py`
- `pushany_flow_contact_viz.py`
- `flow_contact_viz.py`，当前推荐的统一入口

Contact 模型只输出候选接触配置的分数。接近接触点、保持接触、沿法向推动、判断接触有效性和切换接触点均由控制层完成。

反馈环境默认使用 `--push-backend normal --adaptive-policy trajectory`。推杆的执行和验证见第 4 节。当前控制器只保留轨迹策略和直接施力对照。`--push-backend force` 版本在选定的物体局部材料点直接施加 Pymunk 力。

新运行建议通过统一入口选择任务和输入模式。

```bash
.venv-pusht/bin/python flow_contact_viz.py --task pusht --input state --auto-record
.venv-pusht/bin/python flow_contact_viz.py --task pushany --input state --seed 0 --auto-record
```

本文后面的 `pusht_flow_contact_viz.py` 和 `pushany_flow_contact_viz.py` 命令是兼容入口，行为与统一入口对应选项一致。

## 2. 环境和执行器

当前 adaptive 实验使用 `PushTFeedbackEnv`。

- PushT 工作空间为 512 像素
- 默认不使用墙体
- 物体是 Pymunk 动态刚体
- 推杆是半径约 15 像素的圆形运动学刚体
- 物理步长为 \(0.01\) 秒
- 默认轨迹策略按物理步更新推杆，频率为 100 Hz

PushAny 也使用 512 像素无墙环境和对应的 ShapeAsset。两种任务共享规划和执行状态机，几何资产和质量参数分别由各自适配器提供。

运动学推杆的碰撞会对物体产生响应，推杆自身不由碰撞冲量反向改变速度。接触阶段使用精确目标速度让推杆圆心到达当前子步目标。

## 3. 接触配置

一个候选接触配置由以下两个局部量组成。

- `point_local`，物体局部坐标中的材料点
- `outward_normal_local`，该材料点的局部外法向

控制器始终保存这两个局部量。物体运动后，使用刚体变换计算世界坐标。

$$
p_w(q)=T(q)p_l
$$

$$
n_w(q)=R(\theta)n_l
$$

其中 \(p_l\) 和 \(n_l\) 在推动过程中保持不变。实际推动方向取外法向的相反方向。

## 4. 轨迹规划与圆形推杆

在 `--env feedback` 下，推杆 `normal` 和直接施力 `force` 默认启用 `--adaptive-policy trajectory`。按 P 规划一次，按 E 执行。橙色轮廓表示当前模型 Flow 的目标，紫色轮廓表示控制参考步的目标。灰色线上的橙色点标出模型边界，小黑点标出控制边界。青色曲线表示预演的质心运动。执行时红圈标出作用点，顶部规划状态面板显示当前计划、Flow、control、stroke 和路径误差，Flow/control 进度条的橙色刻度和紫色游标分别对应模型边界和当前控制目标。推动过程中不绘制候选分数热区。

### 模型预测和控制跟踪

1. 取得一次 BIT* 的完整路径，展开角度，合并重复和共线采样点，保留转弯和折返。
2. `NormalPushPlanner._model_flows` 重复调用 `pusht_generator/pusht_generator/generate.py` 的 `first_step`，每次以刚得到的虚拟位姿为起点，朝当前路径段终点推进。规划中心平移上限为 17 像素，转角上限为 0.21 弧度，两项独立截断。因此可能先边转边推，再纯平移或绕规划中心纯旋转。保留段尾不足一步的余量。每对相邻模型位姿各查询一次 Contact 模型，分别保存在 `flow_poses` 和 `flow_scores`。
3. `_sample_controls` 在每个模型 Flow 内插值物理质心和连续转角。默认 `--flow-step 5` 和 `--flow-angle-deg 2` 将每个有效候选点的单步参考位移限制在 5 像素内，转角限制在 2° 内。用质心平移距离加最大力臂乘转角绝对值计算保守上界。每个模型边界都保留在 `control_poses` 中，`control_offsets` 提供对应索引。修改这两个参数只改变轨迹策略的控制采样密度。
4. 用质心和按回转半径缩放的角度构造三维状态。沿模型位姿构成的折线预演各候选内法向推动，对每个物理子步测量偏差。任何越出轨迹容差的前缀及其后续均被排除。默认容差为 15 像素，由 `--trajectory-tolerance-pixels` 调整，与控制采样间隔独立。
5. `choose` 将起点和各个可能停推位置投影到折线上，按覆盖弧长加权模型分数。部分覆盖的首尾 Flow 只计重叠长度，纯横向纠偏使用当前位置的分数。代价考虑剩余弧长、偏差、模型分数和材料点复用。分数与复用奖励的系数分别为 0.25 和 0.5，奖励尺度取容差、剩余误差和预计误差减少量三者中的最小值，避免为保留接触而选择进展极小的短推。
6. 以选中段的预演终点继续规划，直到达到目标覆盖率、无法继续推进或用完每次计划的 32 段预算。每次预演最多搜索两倍名义剩余行程，且最多 2048 次施力。贪心搜索不保证全局最少换点。

### 圆形推杆如何跟随固定材料点

默认命令如下。

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py \
  --env feedback --push-backend normal --force-mode follow \
  --force-speed-pixels 45 --adaptive-max-flow-steps 120
```

自动预测、推动并录制视频可以直接运行以下命令。

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py --auto-record
```

`--auto-record` 自动启用 `--auto-replan`，按当前配置完成预测和推动，成功、执行失败或耗尽规划次数时结束。默认在 `outputs/` 下按后端、种子和时间戳生成 MP4。可以用 `--video outputs/run.mp4` 指定路径，添加 `--headless` 可关闭显示窗口。计划和最终结果短暂显示状态面板，推动期间持续显示规划状态面板和 Flow/control 进度条。轨迹执行期间每个 0.01 秒的物理子步录一帧，默认 60 fps 对应 0.6 倍速，`--video-fps 100` 对应仿真原速。

`TrajectoryPusherEnv` 保留原环境的半径 15 像素运动学圆盘。它只向推杆发送速度和角速度命令。Pymunk 负责物块的碰撞响应、速度和位置积分。推杆模式不对物块调用施力接口，也不修改接触法向、冲量、摩擦、阻尼、质量或惯量。

1. 选点前对训练几何掩码、推杆可达性掩码和实际形状查询结果取交集。检查圆心沿法线接近时是否先碰到另一条边，接触位置是否唯一，以及预接触位置是否留有默认 4 像素余量（可用 `--push-safety-margin` 调整）。模型仍接收完整几何。内凹处的一部分直接施力候选无法容纳圆盘。
2. 主动更换接触配置时，先沿旧外法向退开。圆盘可直达时走直线，否则用网格搜索，逐段用线段到 T 形多边形的最小距离校验整个扫掠范围。最后沿新法向接近。转移期间意外发生碰撞会立即停止。两个连续段的材料点和法向均相同时可保持接触。
3. 每个物理子步先按当前质心速度和角速度预估位置积分后的姿态。在新姿态下由同一局部材料点和外法向计算圆心，以速度命令到达。保留 0.001 像素重叠，低于原生 0.1 像素碰撞容差。对恰好与边平齐的顶点法向，朝顶点法向锥内部偏置约 \(10^{-8}\) 弧度来消除浮点歧义。
4. Pymunk 的 `pre_solve` 回调在位置积分后验证真实接触，再给圆盘下达该时刻的速度与自转指令。设 \(n\) 为当前内法向，\(r\) 为质心到材料点的向量，\(d\) 为质心到圆心的向量，\(a=r\times n\)。参考冲量大小 \(J\) 对应第 5 节的直接施力。推杆的运动命令为

$$
J=\min\left(\frac{v_n}{1/m+a^2/I},F_{\max}\Delta t\right),\qquad
\omega=\frac{aJ}{I},\qquad
v_{\mathrm{circle}}=\frac{J}{m}n+\omega(-d_y,d_x).
$$

圆盘跟随刚体转动，使接触处切向速度匹配。碰撞求解器自行计算实际冲量。松推时仍跟随最后一次位置积分，再将推杆的法向速度和自转指令置零。

5. 每一步从碰撞流形取物块一侧的点，逆变换到物块局部坐标，按碰撞形状顺序统一法向与冲量符号。只接受一个接触点、局部偏差不超过 0.0001 像素、角度偏差不超过 \(10^{-6}\) 弧度的接触。缺少回调、多点、法向不符、深度不符或推杆偏离已锁定的位置会终止当前推动。碰撞仍交给求解器处理。
6. 在 `post_solve` 中比较真实冲量与目标冲量，并检查两刚体在真实接触点的切向相对速度。日志中 `max_contact_error_pixels`、`max_impulse_angle_degrees`、`max_slip_speed` 分别是局部点误差、冲量方向误差、切向相对速度的峰值。红箭头显示实际冲量方向。`transit_steps` 单独统计退开、转移与接近步数。`contact_steps` 包括末尾的零指令积分，`driven_steps` 只计正向驱动。

在默认无墙、零重力、零阻尼系数的环境中，种子 0 至 4 均在一次规划内完成。该控制方法依赖已知刚体参数、逐子步精确位姿和速度可直接控制的运动学推杆，不能据此推断硬件在感知延迟或驱动力受限时也有相同精度。

### 执行和诊断

每段连续推动只用一个局部材料点和一个局部内法向，最后用一次无施力积分消化前一步的速度。每个物理子步将实测状态投影到当前路径段的控制折线上，得到控制参考步、所属模型 Flow 和跟踪误差。跨越两类边界时都可以保持接触继续施力。实测路径误差超出容差、预演偏差超过一半容差或持续无进展时，释放并放弃剩余计划。计划耗尽且覆盖率不足也会请求重规划。没有可执行的首段，或推杆在施压前失败且该段没有执行物理步时，自动循环停止并报告原因。

- `--adaptive-max-flow-steps 120` 在此模式下每 120 个物理子步检查一次累计进展。每段结束时按实测覆盖率判断成功。
- `first_flow`、`last_flow`、`reference_flows` 是模型 Flow 的起止编号和总数。`first_control`、`last_control`、`reference_controls` 记录控制参考步。编号从 1 开始，在一步中途交接的两段可以共享编号。`steps` 统计实际物理积分次数。
- `replans` 扣除初次规划。`point_changes` 按材料点局部坐标变化统计，同一角点的不同法向不重复计点。`max_path_error_pixels` 和 `max_prediction_error_pixels` 分别报告路径偏差与预演偏差。

## 5. 直接施力对照

直接施力版本使用 `PushTDirectForceEnv` 和 `DirectForceContact`。默认轨迹策略由 `NormalPushPlanner` 规划和执行，逐路标策略调用 `run_direct_force_flow_target`。

### 施力方式

`PushTDirectForceEnv` 从物理空间移除运动学推杆，但保留一个脱离空间的占位 body 以兼容原始 observation 接口。直接施力时，控制器在选定局部材料点计算世界坐标和作用方向，然后调用 Pymunk 的 `apply_force_at_world_point`。

由于直接施力不需要推杆 transit，force backend 不使用基于推杆可达性的筛选掩码，只保留几何候选掩码。

默认轨迹策略同时预演候选和时长。逐路标策略仅对窗口选定的作用点做 shadow rollout。`--push-top-k` 不参与直接施力选点。物体平移和旋转时，作用点的世界坐标随之变化，局部材料点保持不变。

所有推力都沿当前材料点的内法向。每段推动锁定局部材料点和候选外法向，角点使用该候选对应的法向。控制器只能调节非负的力大小和持续时间。

- `follow` 使用随刚体旋转的内法向，施力时序与 `pusht_generator` 的 `follow` 一致。
- `fixed` 将起始世界方向作为参考，只保留它在当前内法向上的正投影。物体旋转后，力的上限随投影减小。投影为负时停止施力。

记 \(n\) 为当前世界坐标系下的单位内法向，\(r\) 为从物理质心指向作用点的向量，\(v_n\) 为指令法向速度，\(F_{\max}\) 为施力上限。根据法向有效质量计算推力

$$
F=n\min\left(F_{\max},\frac{\max(0,v_n)}
{\Delta t\left(1/m+(r\times n)^2/I\right)}\right).
$$

Pymunk 先用已有速度积分位置。随后，控制器在速度更新回调中用刚体当前位姿重新计算作用点与内法向，调用 `apply_force_at_world_point`，再调用原生 `pymunk.Body.update_velocity`。刚体的转矩来自偏心力 \(r\times F\)。物体原点和施力点的速度都可能含有旋转产生的切向分量。

### 使用方式

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py \
  --env feedback \
  --push-backend force \
  --force-mode follow \
  --force-speed-pixels 45 \
  --adaptive-max-flow-steps 120
```

## 6. PushAny adaptive 控制层

PushAny 使用与 PushT `adaptive_policy=trajectory` 完全相同的轨迹控制状态机。两者通过 `flow_contact_viewer.py` 进入同一个计划、stroke 执行、暂停、事件处理和视频录制循环，并共享 `NormalPushPlanner` 的候选预演、路径偏差检查、停滞检查和重规划边界。PushAny 适配器只提供几何、模型输入、目标覆盖率和 Pymunk 碰撞环境。

PushAny 的差异只保留在模型、几何和执行器协议适配层。

1. `PushAnyViewerAdapter` 将当前实测位姿和 seed 生成的目标位姿连接成一条 SE(2) 参考段。模型 Flow 使用生成器约定的 17 像素和 0.21 弧度边界，`--flow-step` 与 `--flow-angle-deg` 只控制更细的控制采样。
2. 每个模型 Flow 使用七字段模型重新编码 `points_local`、`normals_local`、`flow_ref`、`candidate_mask`、`geometry_points`、`ring_offset` 和 `moment_per_mass`，得到一个候选分数向量。
3. `NormalPushPlanner` 使用 PushAny 的真实质量和惯量预演每个候选的内法向作用力，选择能沿参考轨迹取得最大有效进展的 contact stroke。使用物理推杆时，适配器在每个窗口刷新 transit 可达性，并排除圆形推杆会同时接触两条边的凸角候选。直边和可保持单一接触的凹角候选仍可使用。直接作用力时只使用几何候选掩码。
4. 物理推杆模式由 `PushAnyTrajectoryPusherEnv` 实现与 PushT `TrajectoryPusherEnv` 相同的 `available`、`prepare`、`advance` 和接触诊断协议，碰撞网格和惯量来自 PushAny ShapeAsset。直接作用力模式由 `PushAnyDirectForceEnv` 仅移除工具刚体，控制器仍走共享执行路径。
5. 实测路径偏差超出轨迹容差、持续无进展或 stroke 执行失败时，当前窗口结束，控制器从实测位姿重新规划。PushAny 物理推杆在一个窗口内优先锁定首个可行接触点，只有该点无法继续沿参考轨迹推进时才允许显式换点。计划耗尽后才进入下一个窗口。

PushAny 的凸分解会引入亚像素级边界误差，因此物理推杆只在候选获取和接触验证处使用不超过 0.5 px 的数值容差，并将最终接触吸附到实际 Pymunk 碰撞网格。该容差不改变质量、惯量、摩擦或碰撞求解规则。批量模型评分按小批次推进并回调界面事件，避免重规划时窗口长时间无响应。

当前 512 像素场景的默认目标平移距离为 65–130 像素，目标边界余量为 24 像素。两项均可通过 PushAny 命令行参数调整。

PushAny 的物理推杆执行接近、退开、碰撞接触验证和推杆滑移诊断。直接作用力始终作用于物体局部材料点，法向随物体旋转更新，物理质量、惯量、阻尼、摩擦和碰撞网格仍由解析 ShapeAsset 与 Pymunk 负责。

PushAny 可视化使用共享 `SharedTrajectoryVisualizer`。它保留 PushT 的画布、窗口尺寸、背景、目标／当前物体配色、规划状态面板、Flow/control 进度条、暂停键、视频编码、事件处理、预测和实测轨迹、接触法向箭头、推杆圆形和 transit 路径，只由适配器替换 ShapeAsset 的外环／孔洞绘制。推动过程中不显示候选分数热区。终端 stroke JSON 也采用 PushT 的字段集合。

```bash
.venv-pusht/bin/python pushany_flow_contact_viz.py \
  --auto-record --seed 0 --video outputs/pushany_0.mp4
```

`--headless --once` 执行一个完整 adaptive window 并保存 JSON。日志中的 `segments` 现在表示 trajectory stroke，`selected_index` 记录接触配置，`point_change_count` 按局部材料点坐标统计真实 contact 更换，`status` 为 `stroke_complete` 时表示该 stroke 通过了路径和进度检查。

## 7. 直接施力模式的历史闭环对照

本节只保留历史实验记录，不代表当前默认配置。该对照使用旧版 PushT 直接施力实现、旧版检查点和 1024 像素无墙场景。当前 PushT feedback 已改为 512 像素无墙环境，当前活动检查点为 `checkpoints/pushany/latest/best.pt`。表格用于复现旧结果和解释设计变化，不能作为当前 PushT 或 PushAny 的最新基准。

在旧版第 5 节命令后添加 `--auto-replan --headless --seed 0`，替换种子可复现历史运行。两版的参考路径形状和接触奖励也有差异，表格反映当时的整体运行效果。

| Seed | 上版查询数 | 新版查询数 | 新版控制步 | 新版推动段数 | 上版换点 | 新版换点 | 上版覆盖率 | 新版覆盖率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 119 | 23 | 128 | 6 | 4 | 5 | 97.78% | 96.40% |
| 1 | 87 | 15 | 101 | 8 | 3 | 6 | 98.61% | 99.62% |
| 2 | 112 | 28 | 126 | 4 | 8 | 3 | 97.70% | 99.67% |
| 3 | 110 | 27 | 124 | 5 | 11 | 4 | 99.45% | 97.27% |
| 4 | 89 | 16 | 94 | 6 | 3 | 5 | 95.02% | 97.42% |

种子 0 的第 4 段连续推动在材料点 203 上，从模型 Flow 10 推到 21，控制参考步从 67 推到 120。另加 `--flow-step 3 --flow-angle-deg 1` 后控制步数增加至 223，模型查询仍为 23 次，六段推动的接触点和施力时长均保持不变。真实扰动、碰撞和不同物理参数会影响预演精度。
