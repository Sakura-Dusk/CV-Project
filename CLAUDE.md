# CLAUDE.md

## 仓库性质

这是一个二维刚体推动研究仓库。当前主线由两部分组成。

- PushAny 提供多形状几何资产、接触响应数据、Gym 环境和训练评测入口。
- PushT 提供 T 形单步 Flow → Contact 模型、固定响应库、可视化和 Feedback MPC 对照。

网络只预测逐点接触分数。接近、法向推动、停止检查、重新观测和后续 Action 由执行器负责。

## 当前文档入口

| 文件 | 作用 |
|---|---|
| `README.md` | 仓库总入口和当前运行方式 |
| `PUSHANY_README.md` | PushAny 安装、数据、Gym、训练和评测 |
| `Project/flow-contact-5.3-goals.md` | 当前唯一的主线进度总览 |
| `Project/flow-contact-5.3-pushany-data-generation-plan.md` | PushAny 数据生成合同和实施细节 |
| `Project/flow-contact-pushany-data.md` | 正式多形状数据清单和复现方式 |
| `data_format.md` | T 形单步训练数据格式 |
| `model_architecture.md` | T 形 Flow → Contact 模型结构 |
| `TRAINING.md` | T 形模型训练和评估 |
| `REMOTE_TRAINING.md` | 远程训练流程 |
| `adaptive-flow-planning.md` | 当前保留的后续 Adaptive Flow 研究 |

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
- Adaptive Flow、RNN-T 和多步 Contact 切换属于后续研究，不作为已完成主线能力。

## 验证方式

修改代码后至少运行相关的 Python 编译或测试命令，并检查运行入口是否存在。修改文档后检查 Markdown 链接和公式分隔符。不要恢复已删除的旧 RHP 入口，也不要把 `runs/`、`outputs/` 和本地虚拟环境当作源码依赖。
