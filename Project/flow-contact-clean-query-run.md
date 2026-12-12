# 固定 T：clean flow 查询生成结果与复现

日期：2026-12-03。性质：**项目实际执行结果**。设计见 [数据生成规划](flow-contact-5.1-data-generation-plan.md)。本轮已完成响应采集、clean 查询、效果标签与数据验收；尚未生成观测噪声版本、训练模型或证明方法有效性。

后续进展：基于此冻结数据的第一／第二组方法已实现并完成测试，结果单列于 [基线实验记录](flow-contact-baseline-results.md)。

## 1. 实际生成的数据

物理库位于 `data/flow_contact/pilot_t_v1/`，共 **75 次真实仿真执行**：64 个不同接触候选、1 条无动作 hold、6 次原状态复测、4 次整体旋转／平移质检。只有 1 个固定 T／固定物理上下文，输入材料点为 128 个。

64 个候选均初触成功、数值有效。实际初触均在第 43 个物理子步，之后执行 90 子步推动，总观察窗口为 1.33 s；它不是实时墙钟耗时。

实测 flow 的材料点 RMS 位移为 **8.4743–14.1809 px**，P95 为 `a95=14.1310 px`；转角为 **−7.3968°～+7.3968°**，绝对转角 P95 为 `b95=7.3927°`。以此定标生成查询，没有调用 flow 网络或 RHP 模型。

clean 查询位于 `data/flow_contact/pilot_t_v1/clean_queries_v1/`：

| 来源 | 数量 | 训练 | 验证 | 测试 |
|---|---:|---:|---:|---:|
| 实测响应邻域 | 780 | 488 | 97 | 195 |
| 独立随机 SE(2) | 580 | 362 | 73 | 145 |
| 近零 | 80 | 50 | 10 | 20 |
| 超范围诊断 | 160 | 100 | 20 | 40 |
| 合计 | **1,600** | **1,000** | **200** | **400** |

每个 clean 请求包含 `128×2` 的材料点 flow，并保存中心平移、转角、能复现相同 flow 的绝对 body 目标位姿、来源、分组和划分。近零组包含唯一精确零请求及 79 个小幅耦合目标，全部小于 0.45 px RMS；用耦合目标避免纯旋转的短一维区间被少量参数桶占尽。

580 个随机目标中，纯平移／纯旋转／耦合分别为 174／116／290 个。平移幅度为 `0.1–1.5 a95`，非零旋转幅度为 `0.1–1.5 b95`，覆盖全圆平移方向与正负转角。超范围组对应分量使用 `2–3` 倍尺度；它是幅度诊断组，不预先假定每个目标都不可达。

每个请求有 64 个候选误差，共 **102,400 个分数**，另存排名、regret、同窗 hold 误差与改善量。原始 64 个实测响应另存为校准锚点，未作为查询重复复制到训练／验证／测试中。

## 2. 已完成的验收与实际限制

- 6 次复测的 flow 差为 0；4 次等变质检最大 RMS 差为 `1.67×10^-13 px`；hold 位移为 0。
- 每条日志包含物理子步、位姿／速度、PD 目标和接触事件；法向、物体侧点和每 arbiter 总冲量分别存储。
- 冲量字段保留 Pymunk solver 原始值；短暂脱离后的再接触事件可带有前次累计器缓存，不能把所有原始值直接相加作为净冲量。当前 flow／效果标签由真实位姿构造，不依赖冲量积分；相关动量核查记于物理库独立验收报告。
- 查询目标位姿与 flow 的刚体关系、有限值、来源数量、唯一零和分组一致性均已检查。
- 参数桶使用平移和转角，与来源／anchor 无关，同桶不跨 split；另外拒绝跨 split flow 距离小于 `0.003 a95≈0.042393 px` 的候选。实际三组最近距离为 `0.059141／0.042733／0.051034 px`，完整距离统计见报告。这是固定库下的请求覆盖实验，不是留出大片方向区间的外推实验。
- 11 项单元测试通过，覆盖偏移原点／非零初始角度、评分、未知掩码、配额、近重复约束、确定性，以及损坏位姿的拒绝。

**clean 只表示意图明确且无观测噪声，不等于短推必能实现。** 在“材料点 RMS 误差≤1 px”的严格标准下，响应邻域请求约 15.8% 可由当前候选精确匹配，随机 SE(2) 约 0.3%；标签同时保留全部连续误差和改善量。固定方向／推距的原语可实现集合较窄，该结果需要在后续选点评测中一起报告。近零请求由统一停止规则处理，报告中的推动候选可达率不包含停止。

首版没有上游 planner 在真实访问状态下的查询，也没有噪声与学习效果结论。开发阶段的派生版本存于 `runs/flow-contact-clean-before-review/`，正式数据以 `clean_queries_v1/` 为准。正式物理执行没有因查询生成／复核而重跑。

## 3. 查看与读取

- [查询生成验收报告](../data/flow_contact/pilot_t_v1/clean_queries_v1/clean_query_report.md)
- [查询形状与 flow 预览](../data/flow_contact/pilot_t_v1/clean_queries_v1/clean_query_preview.html)
- [物理库质检报告](../data/flow_contact/pilot_t_v1/qc/bank-report.md)
- [接触候选覆盖图](../data/flow_contact/pilot_t_v1/qc/boundary-and-response.png)

核心文件：

| 文件 | 读取内容 |
|---|---|
| `geometry.npz` | 固定材料点、法向、候选、坐标中心与长度尺度 |
| `response_bank.npz` | 实际 flow、终态、状态掩码、时间窗及同窗 hold |
| `clean_queries_v1/references_clean.npz` | `flow_clean/flow_input/flow_target[1600,128,2]`、目标位姿与 split 等字段 |
| `clean_queries_v1/labels_clean.npz` | `errors[1600,64]`、排名、改善量、可达诊断与状态掩码 |
| `clean_queries_v1/calibration_anchors.npz` | 独立校准锚点与自评分 |
| `clean_queries_v1/clean_query_report.json` | 实际参数、距离统计、种子、输入／输出及生成代码 SHA256 |

读取示例，工作目录为项目根目录：

```python
import numpy as np

root = "data/flow_contact/pilot_t_v1/clean_queries_v1/"
with np.load(root + "references_clean.npz", allow_pickle=False) as queries:
    train = queries["split"] == "train"
    flow_input = queries["flow_input"][train]  # (1000, 128, 2)
with np.load(root + "labels_clean.npz", allow_pickle=False) as labels:
    effect_errors = labels["errors"][train]  # (1000, 64)
```

当前 clean 监督中 `flow_input=flow_target=flow_clean`。后续学习模型输入应只包含可见几何／法向／候选和 `flow_input`；真实响应、效果误差和 `flow_target` 是教师字段。

## 4. 复现命令

在项目根目录运行；新输出目录不能与已冻结数据混用，脚本会拒绝覆盖已有数据。

```bash
# 只重新生成 clean 请求与标签，不推进物理。
.venv/bin/python flow_contact_queries.py \
  --bank-dir data/flow_contact/pilot_t_v1 \
  --output runs/clean-query-reproduction \
  --seed 20261203

# 运行新增的物理公式与生成验收测试。
.venv/bin/python -m unittest discover -s tests -p 'test_flow_contact_queries.py' -v

# 如需独立重新采物理库，使用新的输出路径。
.venv/bin/python flow_contact_bank.py --output runs/response-bank-reproduction
```

采集器使用当前已有的 NumPy／Pymunk／gym-pusht／Shapely，查询生成器只依赖 NumPy；没有安装额外库。采集后处理最初遇到缺少 matplotlib，已使用现有图像依赖恢复报告，未重新执行物理。物理采集代码快照与查询生成代码快照均随数据保留。生成数据目录已加入 `.gitignore`，文件仍保存在当前工作区。
