# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 仓库性质

这是**研究课题的文档与写作仓库**。截至 2026-12-10，根目录已加入 Flow → Contact 训练代码（`train_contact.py`、`contact_dataset.py`、`models/`）以及 PushT 可视化与 Feedback baseline 代码；仓库仍没有构建/测试配置，也没有数据生成脚本，训练数据 `train/` 被 `.gitignore` 排除。因此不存在 build/lint/test 命令，不要虚构。

课题：把物体的**期望运动（flow）**映射为物体表面的**接触可供性（contact affordance）**，再交给独立控制器执行；基础实验为 LeRobot PushT 二维推动，跨本体迁移（ALOHA、更换执行器）是后续目标。

## 文档地图

| 文件 | 作用 |
|---|---|
| `related-work.md`（根目录） | 28 篇论文的一句话索引（问题 + 方法），是专题综述的入口 |
| `REMOTE_TRAINING.md`（根目录） | 远程主机 clone、环境配置、数据搬迁与 `train_contact.py` 训练/评估全流程（2026-12-10）；命令未在远程实机验证 |
| `TRAINING.md`、`data_format.md`、`model_architecture.md`（根目录） | Flow → Contact 的训练用法、NPZ 数据契约、模型结构 |
| `Project/project.md` | 课题定义：输入 `X ∈ R^(N×T×d)`、输出 `A ∈ [0,1]^(N×T)`，方法链路、PushT 基础实验四步、三条对照路线、进阶方向。`proposal-pre.md` 按行号引用此文件 |
| `Project/proposal-pre.md` | 开题汇报稿：研究背景、已有工作、当前挑战、五阶段方法、实验一~五、预期贡献、风险与备选方案 |
| `Project/flow-contact-review.md` | 合并后的专题综述（2026-11-26）：问题定义、三种 Flow、五类相关工作、当前完成度、Sim-to-Real、社区资源、PushT A–D 路线、数据构建与“倒置因果”分析；来源表 R1–R66。取代此前的三份综述，旧文件在 `Project/archive/` |
| `Project/flow-contact-data-plan.md` | 数据构建落地方案（2026-11-26）：LeRobot PushT 回放门、材料点/参考 flow/接触标签/反事实 bank、验收标准、时间表与代码骨架 |
| `Project/flow-contact-work-plan.md` | 接下来 6–8 周工作计划（2026-11-26）：任务清单、里程碑/Go-No-Go、近两周日程、资源、风险、交付物、不做什么 |
| `Project/assets/*.jpg` | 三张示意图（链路图、物理演示、ALOHA 扩展） |

## 写作约定（修改文档时必须遵守）

1. **全文中文**，英文术语（flow、contact affordance、sim-to-real 等）保留原词。
2. **三层声明分开写**：`论文事实`（须可追溯到原文）、`项目现状`、`建议／分析`。新增内容要能归入其中一层；不要把建议写成论文结论，也不要把计划写成已完成结果。这是专题综述反复强调的编辑原则。
3. **引用编号**：正文用 `[R1]`…`[Rn]`，文末“原始来源”表给出 arXiv / 项目页 / 核对位置。新增论文时编号与来源行一并补。合并后的 `flow-contact-review.md` 使用 R1–R66；`flow-contact-data-plan.md` 和 `flow-contact-work-plan.md` 引用 review 的编号，不另起一套。
4. **保留“未验证”标记**。`project.md` 声称已回放恢复 206 条示范并提取碰撞信息，但工作区没有对应代码和数据；综述已明确把这一条标为“未独立复现的陈述”。不要把它升级为既成事实。
5. **三种 Flow 不可混用**：`flow_exec`（执行实际产生）、`flow_ref`（在线构造的短时参考）、`flow_pred`（模型预测）。见 `flow-contact-review.md` §1.2。
6. **一处已被纠正的旧表述**：不能仅凭“事后反演 / 事前决策”断言训练—测试分布偏移；是否偏移取决于参考运动、访问状态与物理条件的覆盖。不要恢复旧说法；以 `flow-contact-review.md` §1.2、§7.3 为准。
7. **数学符号沿用**：`X ∈ R^(N×T×d)`、`A ∈ [0,1]^(N×T)`、`s_t`、`R_t^(H)`、`a_t ∈ [0,1]^N`、二维 twist `ξ = [vx, vy, ω]`。公式块用 `$$`。
8. 每条论断尽量落到可检验的对象上（论文页码/章节、源码位置、环境版本），与现有文风一致。

## 已知问题

- `Project/project.md` 的图片链接已改指 `Project/assets/`；新增图片时保持路径一致。
- `Project/proposal-pre.md` 用 `Project/project.md:<行号>` 做精确引用；编辑 `project.md` 后行号会失效，需同步更新。
- 旧的三份综述（2026-11-17 的两份与 2026-11-26 的 landscape）已移到 `Project/archive/`；以合并后的 `flow-contact-review.md` 为准。
- 该目录**不是 git 仓库**，不要假设版本历史或运行 git 命令。

## 验证方式

没有测试可跑。改动文档后检查：Markdown 链接指向存在、`Project/...:<行号>` 引用仍准确、`[Rn]` 编号在正文与来源表中一一对应。
