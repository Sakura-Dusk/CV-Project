# PushAny 数据清单、训练接入与复现

日期：2026-12-11。数据版本：`pushany_mixed_static_v1`。使用入口见 [PUSHANY_README](../../PUSHANY_README.md)，实现记录见 [第七步](flow-contact-pushany-release-implementation.md)。

## 1. 当前有多少种形状

**有完整响应和标签的形状为 30 个，不限于字母。** 五角星、箭头和 C 形原先只有 16 点试采，现在都已补齐到 256 点；圆环原先已有完整响应，直接复用。历史 step 5/6 的稀疏结果保持原样，新增响应和派生标签另存。

| 形状 | `shape_id` | split | 已采候选 | 普通查询 | 校准查询 |
|---|---|---|---:|---:|---:|
| 16 个训练字母 B/D/E/G/H/I/J/K/N/O/P/Q/S/T/V/Y | `upper-<字母>` | train | 每形状 256 | 每形状 128 | 每形状 8 |
| 5 个验证字母 A/C/F/M/X | `upper-<字母>` | validation | 每形状 256 | 每形状 128 | 每形状 8 |
| 5 个测试字母 L/R/U/W/Z | `upper-<字母>` | test | 每形状 256 | 每形状 128 | 每形状 8 |
| 带孔圆环 | `geo-ring` | train | 256 | 128 | 8 |
| 工程 C 形 | `geo-c-shape` | train | 256 | 128 | 8 |
| 五角星 | `geo-star` | train | 256 | 128 | 8 |
| 非对称箭头 | `geo-arrow` | train | 256 | 128 | 8 |

工程 C 形与字母 C 使用不同轮廓；按材料区域差和边界距离检查后不属于近重复。新增四种形状均先与 50 个连通大小写字形及彼此检查，再分组并生成标签；检查记录在 [geometric-plan.json](../../data/pushany/mixed-v1/geometric-plan.json)。若以后新增形状与冻结验证／测试几何匹配，生成器会拒绝把它放进训练集。

| 划分 | 形状数 | 普通查询数 | 普通有效分数 |
|---|---:|---:|---:|
| train | 20 | 2,560 | 655,360 |
| validation | 5 | 640 | 163,840 |
| test | 5 | 640 | 163,840 |
| 合计 | 30 | 3,840 | 983,040 |

另有 240 个独立校准查询，默认训练加载器不读取它们。物理数据为 7,680 条候选短推＋30 条 hold＋90 条 QC，共 7,800 次执行；复用的历史执行不重复计数。这次只为原来的三种稀疏形状新增 720 条短推，新增目标与标签复用响应，不额外推动。

候选状态合计为 `ok=7,273`、`contact_mismatch=202`、`initial_multi_contact=205`，全部数值有效。普通失败仍按真实执行窗口评分；不能把它们删除后称作全点成功。

还有 **24 个连通小写字形仅保存几何**，没有实测响应和训练标签；原生 i/j 的分离圆点明确排除。矩形、凹 L、双孔等 `examples/pushany_shapes/` 输入是可导入几何示例，没有因此自动成为正式监督数据。

## 2. PR 中保存什么

[data/pushany/mixed-v1](../../data/pushany/mixed-v1/release.json) 约 67 MiB，直接纳入 Git。克隆后可以运行监督训练、离线评测和重新执行候选的 Gym，无需开发者机器上的 `runs/`。

```text
data/pushany/
  mixed-v1/
    release.json                版本、形状清单、split、组 ID、状态和逐文件 SHA-256
    catalog.json                52 个符号的字体来源、可用状态和几何分组
    geometric-plan.json         四种补充几何的近重复检查与训练划分
    fonts/                      原字体与许可
    assets/<shape_id>/          完整材料轮廓、孔洞、质量、凸分解、合法点和来源
    datasets/<shape_id>/
      manifest.json             生成合同、原始响应校验和与固定原语
      geometry.npz              完整几何与 256 候选身份
      references.npz            128 个 flow、目标位姿与来源
      labels.npz                原始覆盖率峰值、终态、改善、峰值时刻和掩码
      training.npz              归一化输入、分数和 label_mask
      calibration_*.npz         8 个独立校准目标及标签
      qc.json                   标签生成质检
    quality/<shape_id>.json      原始重复／平移／旋转质检摘要
  validation/                   数据审计、物理抽查、测试和基线报告
```

完整逐子步原始轨迹保留在采集机 `runs/pushany-alphabet-v1/banks/` 和 `runs/pushany-geometric-v1/banks/`，没有把数 GB 的原始日志加入 PR。`labels.npz` 保存峰值位姿，支持独立面积复算；重新生成不同评分规则的标签需要原始轨迹或重新采集。历史绝对路径只作来源记录，运行时使用仓库内的相对路径。

## 3. 最小使用流程

在仓库根目录：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
pushany-verify --data data/pushany/mixed-v1
pushany-evaluate --data data/pushany/mixed-v1 --split test --policy geometry

# 可选学习示例：安装 PyTorch，然后训练，只在 validation 观察训练。
python -m pip install '.[train]'
python examples/pushany_train.py --data data/pushany/mixed-v1 \
  --output runs/my-contact-model --epochs 20
python examples/pushany_evaluate_model.py --data data/pushany/mixed-v1 \
  --checkpoint runs/my-contact-model/model.pt --output runs/my-contact-model/test.json
```

模型输入只有 `points_local/normals_local/flow_ref` 三组 `[256,2]`，输出 `[256]` 接触分数。点和 flow 除以 L；法向为单位外法向。监督回归必须使用 `label_mask`；形状类别和教师最优点不进入策略 observation。完整孔洞几何可通过显式 `dataset.geometry(i)` 扩展读取。

`PushAnyContact-v0` 是一个动作后结束的接触选择任务，`Discrete(256)` 动作真实执行固定初始内法向短推；reward 为实际过程最大覆盖率。它不等于长程闭环任务。峰值、推完终态和真实停止后的覆盖率须分别评价。

## 4. 重新生成

源码和依赖版本固定后，在新目录执行：

```bash
pushany-alphabet all --output runs/rebuilt-alphabet --workers 4
python Project/probes/pushany_mixed_data.py all --alphabet runs/rebuilt-alphabet \
  --work runs/rebuilt-geometric --output runs/rebuilt-mixed --workers 4
pushany-verify --data runs/rebuilt-mixed
python examples/pushany_smoke.py --data runs/rebuilt-mixed --output runs/rebuilt-smoke.json
```

混合生成器支持 `plan / collect / labels / publish` 分阶段执行；采集按原合同校验和续采，标签已完成时复用。`publish` 验证完整性并复制已完成数组，不把未知候选补成负例。新生成的数据仍保留原来的字母划分，四种工程几何加入训练侧。

## 5. 已验证的范围

当前仅启用圆工具处于外部区域的 256 个合法点，完整孔洞另存；孔内动作尚未采集。所有物体从公共静止初态、固定姿态出发，固定质量／阻尼／摩擦／工具半径和短推原语。

C/G/O/Q/S/U 六个字形的严格旋转重放有初触日志和状态差异，原质检失败仍在版本中；四种工程几何的重复、平移、旋转检查均通过。不要将未经验证的旋转标签当作严格等变增广。小写响应、字体变化、动态物理、在线制动和连续闭环仍是后续工作。

最终验收报告保存在 [validation](../../data/pushany/validation/summary.json)，包括全文件校验、1,200 个独立峰值面积复算、全部 30 个形状的物理与渲染抽查、测试及训练接入。其意义是流程可以复现，不预先承诺模型优于基线。
