# CLAUDE.md

## 仓库性质

仓库研究二维刚体推动。当前主实验使用 PushT，另保留 PushAny 多形状数据和 Gym。

- PushAny 提供多形状几何资产、接触响应数据、Gym 环境和训练评测入口。
- PushT 使用单步 Flow → Contact 模型、双粒度轨迹规划和圆形推杆执行。直接施力和 Feedback MPC 用于对照。

网络只预测逐点接触分数。接近、法向推动、停止检查、重新观测和后续 Action 由执行器负责。

## 当前文档入口

| 文件 | 作用 |
|---|---|
| `README.md` | 仓库总入口和当前运行方式 |
| `PUSHANY_README.md` | PushAny 安装、数据、Gym、训练和评测 |
| `archive/pushany/flow-contact-5.3-goals.md` | PushAny 阶段记录与研究计划 |
| `archive/pushany/flow-contact-5.3-pushany-data-generation-plan.md` | PushAny 数据生成合同和实施细节 |
| `archive/pushany/flow-contact-pushany-data.md` | 正式多形状数据清单和复现方式 |
| `data_format.md` | T 形单步训练数据格式 |
| `model_architecture.md` | T 形 Flow → Contact 模型结构 |
| `TRAINING.md` | T 形模型训练和评估 |
| `REMOTE_TRAINING.md` | 远程训练流程 |
| `adaptive-flow-planning.md` | 双粒度轨迹、换点与重规划 |
| `Project/control-layer-implementation.md` | 当前 PushT Action 和 adaptive 控制层实现 |
| `archive/README.md` | 旧版查表、四步窗口与阶段文档 |

## 写作约定

1. 使用中文，保留 flow、contact、sim-to-real、Action 等常用英文术语。
2. 区分论文事实、项目现状和建议分析。计划不能写成已完成结果。
3. 显示公式使用独立的 `$$ ... $$` 块，行内公式使用 `\(...\)`。
4. 当前单步数据中的 `flow_ref` 是局部坐标下的逐点短步位移，模型输出是 `contact_score[N]`。
5. Contact 与 Action 保持接口解耦，除非文档明确讨论后续扩展。

## 当前范围

- 基础任务是二维刚体和 PushT。
- PushAny 当前使用每个区域 256 个合法候选点。
- PushAny 正式数据位于 `data/pushany/mixed-v1/`。
- T 形训练样本位于 `train/`，模型入口是 `train_contact.py`。
- 旧版查表代码在 `archive/lookup/`。`data/flow_contact/` 和历史运行结果的路径保留，以便核对采集清单。
- 四步方案通过 `--adaptive-policy waypoint` 启用。其余早期研究和备选方案见 `archive/adaptive/`。

## 当前控制层

- 主入口 `pusht_flow_contact_viz.py` 默认使用 `feedback`、`generator`、`trajectory` 和 `normal`。加 `--auto-record` 可自动预测、推动并录制视频。
- `adaptive_force_trajectory.py` 在模型 Flow 上评分，按路径弧长汇总分数，联合确定材料点和推动时长。控制参考步默认限制为 5 px 和 2°。跨越参考步或模型 Flow 时可以继续推动同一点。
- `adaptive_pusher.py` 在 1024 像素无墙环境中控制半径 15 像素的运动学圆盘。预接触安全余量默认 4 px。每个物理步验证局部材料点、接触法向、实际冲量和滑移。
- 路径偏差、预演偏差、进展不足、接触失败和计划耗尽均有对应诊断。轨迹模式的 `--adaptive-max-flow-steps` 设置进展检查间隔。四步窗口的分数阈值仅用于逐路标策略。
- 详细实现、诊断字段和限制见 `Project/control-layer-implementation.md`。

## 验证方式

修改代码后至少运行相关的 Python 编译或测试命令，并检查运行入口是否存在。修改文档后检查 Markdown 链接和公式分隔符。不要恢复已删除的旧 RHP 入口，也不要把 `runs/`、`outputs/` 和本地虚拟环境当作源码依赖。
