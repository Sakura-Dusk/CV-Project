# 5.3 第五步：逐点真实响应采集

日期：2026-12-11。对应 [阶段目标](flow-contact-5.3-goals.md) 的第五步。入口为 [pushany_bank.py](../../pushany_bank.py)，仅采当前外部区域的 256 个合法候选；孔内响应和第六步的 flow 查询／覆盖率标签独立实施。

## 1. 已实现的采集流程

1. 读取并验证 schema v3 ShapeAsset，要求外部候选数为 256；每个候选都新建干净的 `PushAnyContactEnv`，恢复公共物体位姿 `(256,256,0)` 和零速度。
2. 圆工具放在该候选的合法预接触位置；间隙和半径读取几何资产，默认分别为 2 px 和 15 px。只允许外部区域，保留全部材料边界与孔洞。
3. 以 10 px/s 更新接近目标，每目标 3 个物理子步，最多接近 60 子步。每个子步检查初触位置与材料边段；误触、多点初触立即终止并保留真实轨迹。
4. 初触成功后，以当时真实工具圆心为起点，沿**初始**内法向发送 30 个目标，命令总推距 20 px，每目标 3 子步。该距离是工具目标的位移，不是对物体真实位移的承诺。
5. 保存 t=0 和全部物理子步，不读取查询目标，不因 coverage 阈值提前结束；普通脱离仍保留整个短推窗口。
6. 每形状另外采 150 子步的静止 hold，工具放在物体局部包围盒外，整体旋转／平移后也不依赖显示窗口边界。
7. 每条完成的轨迹独立提交，更新已采／未知索引；默认额外做重复、平移和旋转重放质检。

物理参数沿用 `dt=0.01 s`、PD=50/14、无墙、零摩擦、`space.damping=0`。质量和惯量读取资产。`damping=0` 是原环境的速度清除规则，不能解释成无阻尼。

## 2. 命令与断点续采

在仓库根目录执行，`--asset` 指已经导入的 ShapeAsset 目录：

```bash
# 少量试采；end 不包含自身。
.venv/bin/python pushany_bank.py \
  --asset runs/pushany-import-ring-v1 \
  --output runs/pushany-bank-example \
  --candidate-start 0 --candidate-end 4

# 对同一目录继续补齐全部 256 点；自动跳过已完成的 0–3。
.venv/bin/python pushany_bank.py \
  --asset runs/pushany-import-ring-v1 \
  --output runs/pushany-bank-example

# 稀疏点集，适合先检查几何不同位置。
.venv/bin/python pushany_bank.py \
  --asset runs/pushany-import-ring-v1 \
  --output runs/pushany-bank-sparse \
  --candidates 0 64 128 192 255
```

默认启用续采；`--no-resume` 遇到已有目录即拒绝覆盖。可用 `--object-pose x y angle` 指定公共初态。`--skip-qc` 只暂缓额外重放，不跳过 hold。

续采必须匹配几何／采样哈希、几何参数、公共初态、种子、原语参数、执行源码和依赖版本；每份已提交的轨迹还需通过 SHA-256 校验。配置不同应使用新目录。NPZ 写入后才提交 JSON，进程中断留下的未完成文件可重采；已提交文件损坏会报错，不静默替换。Linux 文件锁阻止两个进程同时写同一库。

`executions.jsonl` 在执行前后分别记账，保留中断后的重试次数。未知候选没有伪造响应，索引中明确为 `unknown`、`observed_mask=False`、`duration=NaN`。

## 3. 文件与数组合同

```text
<output>/
  manifest.json                 版本、合同、源码／依赖、校验和与汇总
  context.json                  公共初态、单位、状态列与时间定义
  shape_asset/                  完整原始资产副本及源文件
  geometry.npz                  完整轮廓／孔洞／分解／区域 + 外部候选别名
  bank.npz                      256 点的已测、数值有效、接触成功与状态索引
  executions.jsonl              实际执行尝试与提交日志
  rollouts/candidate-0000.npz
  rollouts/candidate-0000.json
  rollouts/hold.npz
  rollouts/hold.json
  qc/repeat-0000.npz             对应 JSON 包含比较误差
  qc/translation-0128.npz
  qc/rotation-0255.npz
  qc/summary.json
```

`geometry.npz` 保存 `candidate_points_local[256,2]`、`candidate_normals_local[256,2]`、边段／环／弧长身份、完整边界点、孔洞、凸分解和所有区域候选。完整边界默认 512 点，不占用外部 256 候选的名额。

每条 NPZ 的 `T` 是实际执行子步数，`E` 是接触点日志行数：

| 数组 | 形状与含义 |
|---|---|
| `states` | `[T+1,12]`，含初始状态 |
| `candidate_flow_trajectory` | `[T+1,256,2]`，当前材料点世界位置减其 t=0 世界位置 |
| `initial_candidate_points_world` | `[256,2]`，用于独立重建与核验 |
| `pd_targets` | `[T,2]`，实际子步使用的工具目标 |
| `phase` | `[T]`，0=接近、1=短推、2=hold |
| `time` | `[T+1]`，单位 s，步长 0.01 |
| `contact_substep` | `[E]`，1 起始，与 `states[k]` 对应 |
| `contact_object_points` / `contact_tool_points` | `[E,2]`，世界接触点 |
| `contact_object_points_local` | `[E,2]`，当时物体局部接触点 |
| `contact_normals` / `contact_impulses` | `[E,2]`，物体向工具的法向／物体所受冲量 |
| `contact_distances` | `[E]`，有符号接触间距，负数表示穿透 |
| `contact_object_shape_id` / `contact_event_id` | `[E]`，凸块和 arbiter 事件身份 |
| `contact_boundary_ring_ids` / `contact_boundary_edge_ids` / `contact_boundary_distance` | `[E]`，最近完整材料边段身份与距离，便于排查凸分解接缝 |

状态 12 列依次为：工具 x/y/angle、工具 vx/vy/omega、物体 x/y/angle、物体 vx/vy/omega。`pd_targets[k-1]` 与 `phase[k-1]` 驱动子步 k，执行后状态为 `states[k]`。flow 目前保存世界位移，转回查询初始局部系时右乘 `R(initial_angle)`。

同一 arbiter 事件的总冲量可能在多个接触点行重复；按 `contact_event_id` 去重后再求和，不能把逐点行直接相加。原始轨迹不含 `contact_score`，第六步再按完整材料区域计算 coverage 峰值。

## 4. 失败、数值质检与重放

| 状态 | 含义 |
|---|---|
| `ok` | 成功执行全部短推，或 hold 检查通过 |
| `early_detach` | 初触成功，但最后 9 子步以上没有接触；仍保留全部推程 |
| `no_contact_timeout` | 60 子步内未初触，真实接近轨迹保留 |
| `contact_mismatch` | 初触偏离候选超过 2 px，或命中不同环／边段 |
| `initial_multi_contact` | 初触子步有多个接触点 |
| `initial_overlap` | 工具初态发生重叠，仅保留 t=0，不执行补推 |
| `excessive_penetration` | 接触穿透超过 2 px，数值有效掩码为 False |
| `nonfinite_state` | 轨迹或接触含非有限值，数值有效掩码为 False |
| `hold_contact` / `hold_drift` | 静止参照出现接触／漂移，质检不通过 |

`observed_mask`、`numeric_valid_mask`、`contact_success_mask` 分开保存：已执行不等于成功，数值有限不等于接触合法。下一步评分须结合状态定义标签掩码；未采点保持未知，普通失败不删除、不重采到成功后覆盖。

默认 QC 重放候选 0（相同初态）、128（平移）和 255（平移＋旋转）。只有对应基准候选已采时才执行，否则报告 `pending`。比较转回局部系的全部状态、flow、接触点以及时间／状态码，误差门槛为 `1e-6`。这是固定小样本回归检查；后续字母试采还应补长短力臂、凹部和易脱离点的代表性复测。

## 5. 验收入口

[probe 脚本](../../Project/probes/pushany_bank_probe.py) 可重复运行，圆环采全 256 点，C 形／星形／箭头各采 16 点；四种形状均额外采 hold 和三条 QC：

```bash
.venv/bin/python Project/probes/pushany_bank_probe.py
.venv/bin/python -m unittest tests.test_pushany_bank -v
.venv/bin/python -m unittest discover -s tests -v
```

数据默认写到 `runs/pushany-bank-step5-v1/`，最终跨形状汇总为 `probe-report.json`。新增测试覆盖真实子步、法向目标序列、材料点 flow 重建、接触身份、hold、失败类型、未知掩码、重放、校验和以及中断恢复。

本次实际验收结果：

| 形状 | 已采候选 | 未采候选 | 状态 | hold | 重复／平移／旋转 QC |
|---|---:|---:|---|---|---|
| 带孔圆环 | 256 | 0 | 全部 `ok` | 无漂移 | 全部通过 |
| C 形 | 16 | 240 | 全部 `ok` | 无漂移 | 全部通过 |
| 五角星 | 16 | 240 | 全部 `ok` | 无漂移 | 全部通过 |
| 非对称箭头 | 16 | 240 | 全部 `ok` | 无漂移 | 全部通过 |

合计 304 条候选响应、4 条 hold、12 条 QC，共 320 次物理执行。候选响应均在第 43 子步初触，总计 133 子步，其中短推 90 子步；重复执行误差为 0，平移／旋转重放的最大 flow 误差小于 `5e-13 px`。所有候选的物体初态与公共初态完全一致；全文件 checksum、状态维度、时钟、初始零速度、未知掩码检查通过，报告保存于 `runs/pushany-bank-step5-v1/audit.json`。

再次运行完整 probe 已跳过全部 304 条候选及已有 hold/QC，没有新增物理执行。以上是这四个形状的验收结果，不能推断所有字形或用户输入均无接触失败。

本次全仓库测试 **140 项通过**（含新增采集器 16 项，约 110 秒），包括现有 PushAny 浏览器和旧 PushT lookup／multiscale 集成；日志留存于 `runs/pushany-bank-step5-v1/tests.log`。

上述原始响应现已接入 [第六步查询与标签生成](flow-contact-pushany-labels-implementation.md)：生成短 SE(2) 查询，计算全子步覆盖率峰值、终态、改善量和标签掩码；不需要为每个新查询重新模拟全部候选。
