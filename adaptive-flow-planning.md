# Adaptive Flow 轨迹跟踪与接触规划

## 默认轨迹方案

反馈环境默认使用圆形推杆 `--push-backend normal`，保留 `--push-backend force` 作为直接施力对照。两者共用 `trajectory` 策略。推杆执行前先过滤无法容纳圆盘的接触配置，推动时逐物理步验证物块侧接触点和求解器冲量。一次 BIT* 规划给出完整路径。模型 Flow 沿路径重复使用 `pusht_generator.first_step` 的采样规则，规划中心平移和转角分别限制在 17 像素和 0.21 弧度。每个模型 Flow 查询一次 Contact 分数。规划层按候选推动覆盖的弧长加权这些分数，联合确定材料点和施力时长。

每个模型 Flow 内再细分控制参考步，默认每个候选点的参考位移不超过 5 像素，转角不超过 2°。可用 `--flow-step 3 --flow-angle-deg 1` 单独提高控制采样密度。沿物块当前内法向连续施力时，同一材料点可跨多个模型 Flow 和控制参考步。每个物理子步监测偏离，计划内接触变化和重新规划分别计数。

## 什么情况下会换点或重规划

| 发生的事件 | 轨迹策略的处理 |
|---|---|
| 越过模型 Flow 或控制参考步的边界 | 更新进度，保持当前材料点和局部法向 |
| 完成一段推动，计划中还有下一段 | 按下一段的接触配置执行。配置相同可保持接触，配置变化时推杆退开并转移 |
| 路径误差超出容差或实测与预演偏差超出一半容差 | 放弃剩余计划，报告 `outside_path` 或 `tracking_error` |
| 接触失效或累计进展不足 | 停止当前段，记录接触失败原因或 `no_progress` |
| 计划用尽且最终覆盖率不足 | 报告 `plan_exhausted`，请求重规划 |
| 最终覆盖率达到环境成功阈值 | 结束任务 |

在自动模式下，控制器从实测位姿重新规划，直到成功、找不到可执行的首段、推杆在施压前失败且该段没有执行物理步，或达到规划次数上限。`--max-replans` 默认允许 40 轮规划与执行，日志中的 `replans` 不计初次规划。`point_changes` 按局部材料点的变化统计，同一角点的不同法向仍算同一个点。

## 观察两种粒度

在仓库根目录分别运行以下两条命令。它们使用同一模型、种子和默认推杆，第二条加密控制参考步。

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py --headless --once --seed 0
.venv-pusht/bin/python pusht_flow_contact_viz.py --headless --once --seed 0 --flow-step 3 --flow-angle-deg 1
```

比较日志中的 `model Flows`、`controls`、`strokes` 和 `planned (index, force ticks)`。对于相同的 BIT* 路径，采样加密会增加控制参考步数，模型查询边界保持不变。要观察实际推动和换点，使用 `--auto-record` 替换 `--once`。

[轨迹规划实现](adaptive_force_trajectory.py)负责预演、选点和时长搜索。[控制层设计](Project/control-layer-implementation.md)记录推杆跟踪、误差判据和两种后端的对照结果。[旧版四步方案](archive/adaptive/waypoint-planning.md)中的窗口长度、衰减系数和续推阈值仅适用于 `--adaptive-policy waypoint`。
