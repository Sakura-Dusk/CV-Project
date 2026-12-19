# 5.3 第六步：短 flow 查询与覆盖率峰值标签

日期：2026-12-11。入口为 [pushany_labels.py](../../pushany_labels.py)，对应 [阶段目标](flow-contact-5.3-goals.md) 的第六步。直接读取第五步真实响应库，不增加物理执行，也不修改原始轨迹。

## 1. 查询怎样生成

默认每形状生成 128 个普通查询，并单独生成 8 个校准查询：

| 来源 | 数量 | 生成方式 |
|---|---:|---|
| `response_neighborhood` | 48 | 成功短推的非零中途位姿，加普通平移／旋转幅度 5%–20% 的扰动 |
| `random_se2` | 48 | 12 个纯平移、12 个纯旋转、24 个耦合运动 |
| `difficult_combination` | 16 | 反转一条实测响应的平移趋势，同时保留其旋转趋势 |
| `near_zero` | 8 | 1 个精确零目标、7 个普通幅度 3% 内的小运动 |
| `out_of_range` | 8 | 平移或旋转达到普通上限的 1.25–2 倍 |
| `calibration` | 8，独立保存 | 未加扰动的真实中途位姿，不进入普通训练查询 |

普通平移上限为 `0.08L`，旋转上限为 10°；L 读取 ShapeAsset。响应邻域以真实运动为中心，不强制截断到随机查询的范围。组合运动用于提出可能较难的请求，是否难以实现需要看后续覆盖率，不能仅凭来源名字认定。

查询在**面积质心局部坐标系**中定义 `motion_local=[dx,dy,phi]`：

```text
flow_ref[i] = R(phi) @ points_local[i] + [dx,dy] - points_local[i]
target_world.xy = initial_world.xy + R(initial_angle) @ [dx,dy]
target_world.angle = initial_angle + phi
```

不使用候选点的均值作旋转中心。`flow_ref` 是单步位移，不是绝对终点或多帧轨迹。旋转／平移测试验证了局部 flow 与世界目标一致。

所有查询记录来源候选、来源子步、查询 ID、group ID 和 split。响应邻域、组合运动和校准按源候选分组；同一形状的全部查询使用同一个 split，默认 `train`，不随机拆分该形状的查询到训练／验证／测试。首轮四种工程形状按计划保留在训练侧；第七步再做字母几何分组与跨形状划分。

生成器排除重复和极近似查询，校准与普通查询也互相去重；材料点 flow RMS 间距至少 `1e-5L`。若没有足够的真实非零响应，明确报错，不复制静止状态凑数。

## 2. 标签定义与掩码

对查询目标的完整材料区域，计算每条候选轨迹的：

```text
coverage(t) = area(actual_material(t) ∩ target_material) / area(target_material)
contact_score = coverage_max = max_t coverage(t)
```

材料区域包含完整外环和孔洞，不以 256 个点的命中率代替面积。t 包括 t=0、接近阶段以及每个真实物理子步；不跳帧。完全相同的物体位姿只计算一次，但保留各轨迹所有子步的逆索引。Shapely 面积交按块计算，不构造所有查询／候选／子步的巨大几何数组。

同时保存以下字段：

| 字段 | 形状／含义 |
|---|---|
| `coverage_initial` | `[Q]`，公共初态覆盖率 |
| `contact_score` / `coverage_max` | `[Q,256]`，原始最大覆盖率 |
| `coverage_end` | `[Q,256]`，完整推程或规则终止后的覆盖率 |
| `peak_substep` / `peak_time` | `[Q,256]`，最早峰值对应的子步与秒数 |
| `peak_pose_world` | `[Q,256,3]`，峰值物体位姿 |
| `coverage_at_peak` | `[Q,256]`，所选峰值子步的实际覆盖率 |
| `gain` / `normalized_gain` | `[Q,256]`，相对初态改善量及归一化改善量 |
| `flow_rms_at_peak` | `[Q,256]`，峰值时实际材料点与目标的 RMS 距离，单位 px |
| `label_mask` | `[Q,256]`，该分数是否可监督 |
| `observed_mask` / `numeric_valid_mask` / `contact_success_mask` / `status` | `[256]`，来自响应库的独立状态 |

最大值附近 `1e-10` 内的并列时刻选最早子步，**最大值本身不舍入**；因此 `coverage_at_peak` 允许比原始最大值小至多这一容差。`gain=coverage_max−coverage_initial`；归一化分母为 `max(1−coverage_initial,1e-3)`。

`ok`、`early_detach`、`no_contact_timeout`、`contact_mismatch`、`initial_multi_contact` 的有限实测窗口按原采集规则评分。未初触通常只得到初态基线；普通失败保留，不能只留下成功候选。`initial_overlap`、`excessive_penetration`、`nonfinite_state` 不参与标签监督。所有未采点保留 `NaN`、`label_mask=False`、峰值索引 -1；不能当成零分负例。

`best_gain_observed` 和 `has_improving_contact_observed` 只描述已测候选。在稀疏库中，“未发现改善”不能解释为所有 256 点都无改善；`all_candidates_labeled` 标明是否具备完整候选集。

可选 `--temperature 0.1` 从 normalized gain 生成相对选择分布 `selection_probability`，不覆盖 `contact_score`。只有存在超过 `1e-4` 的改善且初态覆盖率低于 `1−1e-3` 时，`ranking_mask=True`；其余查询不做接触排序监督。

## 3. 使用方式与输出

```bash
# 为单个已采响应库生成标签；四个工程形状默认归入 train。
.venv/bin/python pushany_labels.py \
  --bank runs/pushany-bank-step5-v1/ring \
  --output runs/pushany-labels-step6-v1/ring

# 对四个工程形状生成并验收；重复运行会校验和复用已完成结果。
.venv/bin/python Project/probes/pushany_labels_probe.py
```

输出目录与原始响应目录分开：

```text
<output>/
  manifest.json                 生成合同、来源校验和、版本、坐标与标签语义
  geometry.npz                  对应的完整几何和候选身份
  references.npz                128 个普通查询、局部 flow、目标位姿和来源
  labels.npz                    普通查询的原始分数、峰值和掩码
  calibration_references.npz     8 个独立实测锚点
  calibration_labels.npz         校准分数，不混入普通训练数据
  training.npz                  共享点／法向、归一化 flow、原始分数与掩码
  qc.json                       数量、校准、hold、候选完整性与耗时
```

`references.npz` 的 `flow_ref` 是 px。`training.npz` 的 `points_local` 和 `flow_ref` 除以 L，法向保持单位长度；候选点共享保存为 `[256,2]`，flow 为 `[Q,256,2]`，分数为 `[Q,256]`。原始分数中的未知值仍为 NaN。

训练加载入口为：

```python
from pushany_labels import load_training_sample

sample = load_training_sample("runs/pushany-labels-step6-v1/ring", 0)
# points_local / normals_local / flow_ref: [256,2]
# contact_score / label_mask: [256]
# 此处 score 的未知值临时填 0，损失必须使用 label_mask。
```

输入会校验响应库、几何、候选索引、实际轨迹、时钟和保存的材料点 flow。存在未纳入索引的轨迹时，先完成第五步续采；数据损坏不会静默忽略。旧采集源码版本可以读取，只要该库自身的合同与文件一致，不要求用当前代码重采。

输出用新目录整体提交；同合同的完整结果可复用。更改来源响应、种子、生成参数、split 或生成代码后需要新目录。不会覆盖已有不同版本，也不会为标签重新运行模拟器。当前不支持恢复一次尚未完成的面积评分任务，但中断不会留下半份正式输出。

## 4. 验收与边界

[新增测试](../../tests/test_pushany_labels.py) 覆盖完整带孔 Polygon 的独立面积对照、位姿／flow 坐标、全子步峰值与终态区别、容差内最早峰值、hold、普通失败和未知掩码、temperature、查询分布／去重、校准来源、训练导出、只读执行、版本复用和损坏检测。

运行：

```bash
.venv/bin/python -m unittest tests.test_pushany_labels -v
.venv/bin/python -m unittest discover -s tests -v
```

本次全仓库 **154 项测试通过**，包含新增的 14 项查询／标签测试和既有 PushAny、旧 PushT 接口的回归测试。

本次实际生成的数据位于 `runs/pushany-labels-step6-v1/`：

| 形状 | 普通查询 | 独立校准 | 每查询有标签的候选 | 普通有效分数 |
|---|---:|---:|---:|---:|
| 带孔圆环 | 128 | 8 | 256 | 32,768 |
| C 形 | 128 | 8 | 16 | 2,048 |
| 五角星 | 128 | 8 | 16 | 2,048 |
| 非对称箭头 | 128 | 8 | 16 | 2,048 |

合计 512 个普通查询、32 个校准查询、38,912 个普通有效分数；稀疏形状余下的 92,160 个分数位置仍为 NaN，不进入监督。32 个锚点在各自来源轨迹上的最小峰值覆盖率为 `0.9999999999999998`，hold 误差为 0。

另抽查 1,216 个峰值，直接用世界坐标下的完整带孔 Polygon 复算面积，同时检查子步索引／时间及终态。峰值面积最大差约 `1.34e-15`，终态面积最大差约 `1.45e-15`；所有原始响应文件校验和保持不变，没有新增物理执行。汇总、独立检查和测试日志分别为 `probe-report.json`、`audit.json`、`tests.log`。

本机本次圆环 128＋8 个查询生成约 202 秒，三个稀疏形状各约 8–12 秒。缓存只合并完全相同的位姿，圆环保留 34,455 个状态的索引并实际计算 22,785 个不同位姿；这是本次机器和形状的实测，不是复杂字形的运行时保证。重复运行整批入口已成功复用全部四个输出。

覆盖率峰值是已保存推程中允许选择停止时刻的离线潜力，不是已验证的在线停止效果；`flow_rms_at_peak` 保留对称轮廓可能掩盖的材料点误差。学习模型、字母扩量和真实停止／退离验证仍在后续步骤。
