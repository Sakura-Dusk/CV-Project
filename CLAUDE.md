# CLAUDE.md

## 仓库性质

仓库研究二维刚体推动。当前主实验使用 PushT，另保留 PushAny 多形状数据和 Gym。

- PushAny 提供多形状几何资产、物理生成器和与 PushT 共用的可视化入口。
- PushT 使用单步 Flow → Contact 模型、双粒度轨迹规划和圆形推杆执行。直接施力和 Feedback MPC 用于对照。

网络只预测逐点接触分数。接近、法向推动、停止检查、重新观测和后续 Action 由执行器负责。

## 当前文档入口

| 文件 | 作用 |
|---|---|
| `README.md` | 仓库总入口和当前运行方式 |
| `docs/README.md` | 文档索引与归档说明 |
| `docs/design/flow-contact-data-generation.md` | 多形状训练数据生成方案 |
| `docs/design/flow-contact-data-interface.md` | 七字段模型接口和数据存储 |
| `docs/operations/TRAINING.md` | 本地训练与评估 |
| `docs/design/data_format.md` | T 形单步训练数据格式 |
| `docs/design/model_architecture.md` | Flow → Contact 模型结构 |
| `docs/operations/REMOTE_TRAINING.md` | 远程训练流程 |
| `docs/design/control-layer-implementation.md` | 当前 PushT Action 和 adaptive 控制层实现 |

## 写作约定

1. 使用中文，保留 flow、contact、sim-to-real、Action 等常用英文术语。
2. 区分论文事实、项目现状和建议分析。计划不能写成已完成结果。
3. 显示公式使用独立的 `$$ ... $$` 块，行内公式使用 `\(...\)`。
4. 当前单步数据中的 `flow_ref` 是局部坐标下的逐点短步位移，模型输出是 `contact_score[N]`。
5. Contact 与 Action 保持接口解耦，除非文档明确讨论后续扩展。

## 当前范围

- 基础任务是二维刚体和 PushT。
- PushAny 当前使用 400 行候选接口和几何静态资产。
- 旧版 PushAny 发布数据位于 `archive/data/pushany-mixed-v1/`，正式七字段数据位于 `training/`。
- 模型入口是 `train_flow_contact.py`，默认 checkpoint 位于 `checkpoints/pushany/latest/best.pt`。
- 当前控制器通过 `--adaptive-policy trajectory` 使用轨迹策略。旧 Lookup、Multiscale 和四步窗口实现已清理。

## 当前控制层

- 统一入口是 `flow_contact_viz.py`。它支持 `--task pusht --input rgb`、`--task pusht --input state` 和 `--task pushany --input state`。旧的 `pusht_flow_contact_viz.py` 与 `pushany_flow_contact_viz.py` 仍作为兼容入口保留。
- PushT 的 `feedback` 环境是 512 px 无墙场景，`gym` 环境是 512 px 有墙场景。PushAny 可视化也使用 512 px 无墙场景。
- `adaptive_force_trajectory.py` 在模型 Flow 上评分，按路径弧长汇总分数，联合确定材料点和推动时长。控制参考步默认限制为 5 px 和 2°。跨越参考步或模型 Flow 时可以继续推动同一点。
- `adaptive_pusher.py` 根据环境尺寸控制半径 15 像素的运动学圆盘。PushT 和 PushAny 分别使用各自环境的尺寸。预接触安全余量默认 4 px。每个物理步验证局部材料点、接触法向、实际冲量和滑移。
- 路径偏差、预演偏差、进展不足、接触失败和计划耗尽均有对应诊断。轨迹模式的 `--adaptive-max-flow-steps` 设置进展检查间隔。四步窗口的分数阈值仅用于逐路标策略。
- 详细实现、诊断字段和限制见 `docs/design/control-layer-implementation.md`。

## 验证方式

修改代码后至少运行相关的 Python 编译或测试命令，并检查运行入口是否存在。修改文档后检查 Markdown 链接和公式分隔符。`third_party/Receding-Horizon-Pushing` 是当前 generator BIT* 规划器的源码依赖，不要将它与历史 Lookup 代码混淆。`checkpoints/` 保存当前活动权重，`outputs/` 保存新生成的视频，历史产物位于 `archive/`。这些目录不应被当作源码依赖。
