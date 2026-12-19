# 逐路标控制与四步窗口

本文保留旧版控制设计的章节编号。环境、坐标系和局部法向定义见[当前控制层设计](../../Project/control-layer-implementation.md)的第 1 至 3 节。选点实验和历史结果见[四步加权方案](waypoint-planning.md)。

只有显式指定 `--adaptive-policy waypoint` 才进入以下四步策略。例如，使用直接施力复现逐路标控制时运行

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py \
  --env feedback --push-backend force --adaptive-policy waypoint \
  --force-mode follow --force-speed-pixels 45 --adaptive-max-flow-steps 120
```

## 4. 接近接触点

接触点选择后，控制器先计算圆形推杆的预接触位置。

$$
c_{\mathrm{ready}}=p_w+(R+\delta)n_w
$$

随后使用 `PusherTransitPlanner` 规划一条无碰撞路径到达预接触位置。路径规划失败时，当前候选被判为不可执行。

接近阶段结束后，控制器沿目标法向建立接触，并清零推杆速度。接触建立过程使用逐物理子步的目标更新，避免 PD 追踪滞后把推杆带到相邻边。

## 5. 固定接触控制器

固定接触由 `FixedContactTracker` 实现。它的核心约束是圆心目标始终由当前物体姿态和同一个局部接触配置生成。

### 5.1 每个子步的推杆目标

当前实现使用有限压入量产生持续碰撞冲量。

$$
c_t=p_w(q_t)+(R-\delta_t)n_w(q_t)
$$

这里的 \(\delta_t\) 是当前子步的局部压入量。它由当前法向推动指令确定，并受到上下限约束。

- 普通接触的最小压入量约为 \(0.15\) 像素
- 普通接触的最大压入量不超过推杆半径的四分之一
- 角点的最大压入量限制为 (0.5) 像素

压入量不会在多个子步之间累积。累计推动距离只用于诊断记录。这样可以避免推杆持续深入物体后被碰撞求解器推向相邻边。

### 5.2 精确圆心跟踪

PushT 的推杆是运动学刚体。接触阶段使用：

```python
agent.velocity = (target - current_position) / dt
```

推杆圆心在当前物理子步直接到达目标位置。普通 transit 仍可以使用原来的 PD 目标控制，固定接触阶段使用精确子步控制。

对于角点，目标圆心满足：

$$
c_t-p_{\mathrm{corner}}=(R-\delta_t)n_{\mathrm{corner}}
$$

因此圆心、角点和目标法向共线。

## 6. 接触有效性检查

每个物理子步都会检查接触状态。检查使用 Pymunk 的局部世界坐标变换，并处理当前物理步产生的全部碰撞事件。

### 6.1 局部接触点误差

碰撞事件中的接触位置先恢复物体侧接触点，再转换回局部坐标。

$$
e_p=\|p_{\mathrm{event}}^{local}-p_{\mathrm{anchor}}^{local}\|
$$

任何一个碰撞事件明显偏离锚定点，当前接触都会被判为无效。

### 6.2 圆心和法向共线误差

设当前推杆圆心为 (c)，锚定材料点为 (p)，目标外法向为 (n)。

$$
e_{\mathrm{line}}=
\frac{|(c-p)\times n|}{\|c-p\|}
$$

该误差用于检测推杆沿物体表面滑移以及角点法向偏离。

同时检查圆心径向距离和目标压入量是否一致，并检查实际碰撞法向是否与目标法向一致。

### 6.3 失败状态

当前接触出现以下情况时立即结束当前推动。

- `contact_switched`
- `contact_lost`
- `fixed_contact_target_out_of_bounds`

adaptive 外层随后释放旧接触并重新规划。单纯的 Flow 预测轨迹和实际轨迹偏离不会触发接触切换，因为当前策略要求后续 Flow 是否继续只由 Contact score 决定。

## 7. MPC 控制周期

`FamilyOfModesMPC` 使用三个接触模式族进行求解。

- 向上滑动后 sticking
- 向下滑动后 sticking
- 全程 sticking

MPC 预测时域为 11 个控制周期，每个周期 \(0.1\) 秒。它输出局部接触坐标系中的控制量。

$$
u=[v_n,v_t]
$$

当前 Action 执行只使用法向分量 \(v_n\)。每个控制周期的法向推动量为：

$$
\Delta s=
\frac{v_n\Delta t}{\mathrm{pixel\_scale}}
$$

随后将该量分摊到最多 10 个物理子步。

### 7.1 0.1 秒闭环执行

当前 adaptive 的一个 Flow 不再根据 MPC 预测轨迹一次性决定完整推动时长。实际过程是：

```text
读取当前物体状态
调用一次 MPC
执行最多 10 个物理子步
每个物理子步检查接触和 Flow 到位状态
读取新的物体状态
再次调用 MPC
```

这样可以保留 0.1 秒控制周期，同时让下一次 MPC 使用真实执行结果。

## 8. Flow 到位判断

Flow 目标是一个物体位姿。基本误差为：

$$
e_t=\|p-p^\star\|
$$

$$
e_\theta=
|\operatorname{wrap}(\theta-\theta^\star)|
$$

普通 Flow 的默认停止容差是：

- 平移 8 像素
- 旋转 5 度

adaptive Flow 执行会将这两个容差分别收紧到最多 2 像素和 2 度，避免在 8 像素误差内提前进入下一个 Flow。

短 Flow 使用动态收紧的容差。当整个短 Flow 的初始误差已经较小时，平移和旋转容差按初始误差的四分之一缩小，最低分别为 1 像素和 1 度。这样可以避免最后阶段因为固定的 8 像素容差而跳过剩余的短推动。

`adaptive-max-flow-steps` 是一个物理子步安全上限。达到上限时返回 `adaptive_flow_target_timeout`。

timeout 表示当前 Flow 没有进入目标容差。当前实现不会把未到位的 Flow 当作已完成，也不会直接进入下一个 Flow，而是先请求重新规划。

## 9. 旧版逐路标续推规则

显式指定 `--adaptive-policy waypoint` 可使用以下规则。实体推杆保留原有控制流程。

默认窗口最多包含 4 个短 Flow，接近终点时可能更短。每个窗口只选一次接触点。

1. 对计划中每一对相邻位姿调用单步 Contact 模型，按指数权重合并分数。默认四步的权重依次为 1、0.7、0.49、0.343。
2. 在有效候选中选加权分数最高的点，锁定其索引、局部材料点和局部法向。直接施力使用全部有效几何候选，实体推杆还会过滤无法接近的候选。
3. 执行第一个 Flow。任一步执行超时或停滞都会结束窗口并请求重新规划，未到位的 Flow 不计为完成。
4. 每步到位后，若窗口还有目标，用实测位姿和原窗口的下一目标重新计算一次单步分数。只读取锁定索引的分数，即使其他候选分数更高也保持原点。
5. 原点分数严格大于 `--contact-keep-threshold`（默认 0.5）才继续推动。分数等于或低于阈值时，在执行下一步前结束窗口。
6. 窗口完成或因低分结束后，下一次规划从实测位姿重新生成窗口并选点。交互模式按 `P` 规划、按 `E` 执行，`--auto-replan` 模式在任务尚未成功且仍有规划预算时自动进入下一轮。

## 10. 最终目标停止

外层 auto-replan 循环使用最终目标 coverage 作为任务级停止条件。达到环境成功阈值后结束整个任务。

Flow 到位容差用于结束一个局部目标。最终任务是否完成仍由最终目标 coverage 和环境成功条件决定。

## 11. 设计理由

### 固定局部材料点

局部材料点在物体旋转后仍代表同一个物体位置，避免用最近边界点重新分类导致接触点漂移。

### 当前姿态重建世界法向

法向随物体旋转转换到世界坐标，保证推动方向与数据生成约定一致。

### 小压入量而非累计深入

小压入量可以持续产生碰撞响应。禁止累计深入可以减少角点处的多边接触和意外滑移。

### 逐子步精确控制

控制目标每个物理子步更新，可以补偿物体旋转造成的接触点切向位移，并消除普通 PD 目标的滞后。

### 0.1 秒重求 MPC

每个控制周期重新使用实际状态求解，可以避免一次性执行长时间预测轨迹。预测轨迹用于 MPC 内部优化，Contact continuation 仍按分数策略决定。

### Contact 与 Action 解耦

Contact 模型不接收推杆形状和动作细节。推杆接近路径、实际接触几何和接触失败均由 Action 控制层处理。

## 12. 逐路标策略的推动时间和距离

执行前的刚体模拟（shadow rollout）预测时间和位移。预测和实推共用法向速度控制律与停止条件，实推每步重新读取 Pymunk 的位姿。

- 每个子步根据单位法向行程对应的平移与转角，估计剩余行程。能同时满足两个容差时优先减小平移误差。无法同时满足时，最小化按各自容差归一化后较大的那项误差。控制器不施加切向力、反向拉力或额外力矩。
- 平移误差不超过 2 像素且旋转误差不超过 2 度才算成功。最后一次位置积分消化前一子步的运动，不再施力。PushT 原有的 `space.damping = 0` 和零重力使刚体在无外力更新后自然停下。控制器不直接改写物体的位姿、速度或角速度。
- 连续缺乏进展返回 `direct_force_stalled`，耗尽 `--adaptive-max-flow-steps` 返回 `direct_force_timeout`。两种情况都结束当前窗口，未到位的步骤不计为完成。下一目标的分数只在当前目标到位后计算。

日志中的 `target_distance_pixels`、`predicted_distance_pixels` 和 `actual_distance_pixels` 分别表示物体原点从本步起点到目标、预测终点和实测终点的直线距离。判断是否到位还需查看 `translation_error` 和 `rotation_error`（弧度）。用 `predicted_steps`、`predicted_time_seconds` 对照 `steps`、`actual_time_seconds` 可检查预测时长。

直接施力环境还记录 `direct_force`，每行包含物理步编号、作用点、世界力、目标法向速度和当前点速度，便于调节速度、力上限和 Flow 子步上限。

## 13. 逐路标控制的限制

1. 有限半径圆形推杆产生的碰撞冲量不能完全等同于数据生成器中的理想点力。
2. MPC 输出包含 \(v_t\)，当前 Action 只执行 \(v_n\)。这是保持沿法向推动约定的有意选择，也会使实际位姿和 MPC 内部预测存在差异。
3. 加权分数最高的点未必能在给定的物理步数内完成目标。控制器按实际位姿判断到位，只有新窗口可以更换作用点。
4. `adaptive-max-flow-steps` 过小会频繁产生 timeout，过大则可能让当前接触持续较久。
5. 角点的有限半径可执行性依赖法向方向和碰撞几何。接触事件偏离角点时会被判为接触切换。
6. 直接施力版本没有有限半径推杆的接触切换事件。目标跟踪仍受最大力和物理步上限约束，异常情况下通过 `direct_force_stalled` 或 `direct_force_timeout` 暴露给 adaptive 外层。

## 14. 主要入口和诊断字段

旧版四步推杆的入口如下。默认轨迹推杆见[当前控制层设计](../../Project/control-layer-implementation.md)。

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py \
  --env feedback \
  --flow-planner generator \
  --push-backend normal --adaptive-policy waypoint \
  --auto-replan \
  --adaptive-window 4 \
  --adaptive-gamma 0.7 \
  --contact-keep-threshold 0.7 \
  --checkpoint outputs/flow_contact_ddp_4gpu_bs32/best.pt \
  --geometry-template train/sample_000.npz
```

推动日志中重点关注以下字段。

- `window_index`、`flow_index`、`index` 分别表示规划窗口、窗口内的步骤和接触点索引。同一窗口的 `index` 应与预测日志的 `top: index` 一致。
- 直接施力窗口的首步用 `previous_index` 记录上一窗口的索引，用 `material_point_changed` 记录局部材料点是否改变。同一角点可能有多个法向和索引。直接施力的 `force_path` 为 `normal`。
- 首步的 `weighted_score` 是加权选点分数，后续步骤的 `score` 是原点在实测位姿下的单步分数。
- `status`
- `steps`
- `control_steps`
- `physics_substeps`
- `target_pose`
- `translation_tolerance`
- `rotation_tolerance`
- `contact_line_error`
- `contact_radial_error`
- `contact_collision_count`
- `translation_error`
- `rotation_error`
- `force_magnitude`
- `stall_steps`
- `prediction_status`
- `predicted_steps`
- `predicted_time_seconds`
- `predicted_distance_pixels`

`steps=0` 且状态为 `adaptive_flow_target_reached` 或 `direct_force_target_reached` 表示目标已在当前停止容差内。`reason=keep_score` 表示下一步分数未超过阈值。`reason=direct_force_stalled`、`reason=direct_force_timeout` 和 `reason=adaptive_flow_target_timeout` 表示当前步未到位。
