# 5.3 第一步：ShapeAsset 几何核心

**当前版本提示：** 下文保留 v1/v2 的实现与验收记录，其中“全边界合计 256 点”的定义已由用户修正。当前使用 [schema v3：每区域 256 个合法候选](flow-contact-pushany-candidate-contract.md)，完整边界默认另存 512 点。新代码和新采集均以 v3 合同为准，旧表中的合法点数不是当前候选数。

日期：2026-12-11。性质：**已实现功能与验收记录**。对应 [5.3 阶段目标](flow-contact-5.3-goals.md) 的第一步，以及 [导入规划](flow-contact-pushany-shape-import-plan.md) 的 A 阶段。

同日补充：几何资产已更新为 **schema v2**，增加推动器所在自由空间的分类和分区候选，当前执行仍只允许外部。原 v1 验收记录保留；当前接口与迁移说明见 §6。

## 1. 已交付内容

入口为 [flow_contact_pushany_geometry.py](../flow_contact_pushany_geometry.py)。它把一个外环和若干内孔转换成统一 `ShapeAsset`，不创建 gym 环境，也不执行物理推动。

- 输入验证：有限二维坐标、非退化简单多边形；孔洞须严格位于外环内部，彼此不能嵌套、相交或接触。拒绝自交和不明确的多物体输入，不自动填孔／补桥／修复。
- 统一坐标：面积质心归零，等比缩放到包围盒对角线 `120√2 px`，保留源坐标往返变换。
- 质量属性：均匀材料、默认质量 1；面积、质心和惯量均扣除孔洞。惯量定义为绕材料面积质心的面内转动惯量。
- 碰撞几何：约束 Delaunay 三角化，验证材料覆盖、孔洞和重叠；返回可用于 Pymunk 的凸多边形顶点。
- 点表示：外环／内环合计 256 点，统一材料外法向、环 ID、边段 ID、弧长和真实尖角距离。曲线离散产生的小折点不统一视为尖角。
- 接触筛选：孔内边界、尖角邻域、预接触／初触重叠、整段接近路径遮挡、多点初触，以及圆工具无法从外部进入的封闭空腔均有独立原因码。
- 质量诊断：报告 256 点近似的面积和边界误差，分别标明几何是否成立、采样是否足够和是否满足当前训练集建议。
- 存取：顶点 JSON 命令行入口、原文件保留、NPZ／JSON 资产、几何与采样哈希、加载重建检查及离线预览图。

这一步没有修改旧 T 环境、旧采集器或既有响应库，也没有新增依赖。需要当前环境的 NumPy、Shapely 2.1／GEOS ≥3.10；可选预览使用已有 OpenCV。

## 2. 直接运行

在仓库根目录执行，输出目录必须尚不存在：

```bash
.venv/bin/python flow_contact_pushany_geometry.py \
  --input examples/pushany_shapes/circular-ring.json \
  --output runs/my-circular-ring-asset \
  --preview
```

输出包括：

| 文件 | 内容 |
|---|---|
| `source.json` | 顶点入口的原始文件副本 |
| `asset.json` | schema、配置、源坐标变换、面积／质量／惯量、哈希、依赖版本和质量报告 |
| `geometry.npz` | 源／局部环、凸块、256 点／法向、环／边段索引、弧长、接触掩码及原因 |
| `preview.png` | 指定 `--preview` 时生成；左侧显示采样／法向，右侧显示保孔凸分解 |

输入 JSON 格式：

```json
{
  "name": "带孔方环",
  "outer": [[-60, -60], [60, -60], [60, 60], [-60, 60]],
  "holes": [[[-30, -30], [-30, 30], [30, 30], [30, -30]]]
}
```

外环／内环可采用任一方向，也可省略末尾重复闭合点；内部统一外环逆时针、内环顺时针。清除连续重复点和严格共线冗余点，不简化一般曲线。多物体输入需先选择一个材料区域。

## 3. Python 接口

```python
from flow_contact_pushany_geometry import (
    build_shape_asset, load_shape_asset, save_shape_asset,
)

asset = build_shape_asset(outer, holes)
points = asset.points_local                 # [256, 2]，局部物理单位 px
normals = asset.normals_local               # [256, 2]，单位材料外法向
valid = asset.geom_valid_mask               # [256]
reasons = asset.invalid_reason              # [256]
mass, moment = asset.mass, asset.moment
convex_parts = asset.convex_parts           # 同一 body 的凸碰撞块

# 模型使用归一化坐标；原始资产始终保留 px。
points_for_model = points / asset.config.length_scale

save_shape_asset(asset, "runs/my-shape")
restored = load_shape_asset("runs/my-shape")
```

资产中的 NumPy 数组默认只读。`geometry_hash` 对实际规范轮廓逐值计算；`sampling_hash` 同时包含采样配置、工具尺寸、合法性结果和版本，供后续防止响应库误配。不同源坐标经过浮点变换后未必得到同一逐位哈希；它用于严格复用检查，不替代跨划分的近重复形状检测。

加载会校验文件摘要、schema，并从源顶点重建检查派生数组和质量属性。算法或依赖变化造成重建不一致时会报错，需要明确迁移／重建，不静默使用旧标签。

## 4. 本次验收

五个输入示例位于 [examples/pushany_shapes](../examples/pushany_shapes)。圆环为明确的多边形近似：外圈 64 段、内圈 32 段，所有检查均以该多边形为物理真值。

| 示例 | 孔洞 | 凸块 | 输入点 | 合法接触点 | 采样质量 |
|---|---:|---:|---:|---:|---|
| 矩形 | 0 | 2 | 256 | 248 | 通过 |
| 凹 L | 0 | 4 | 256 | 230 | 通过 |
| 方环 | 1 | 8 | 256 | 165 | 通过 |
| 圆环 | 1 | 96 | 256 | 171 | 通过 |
| 双孔形状 | 2 | 14 | 256 | 144 | 通过 |

五例的分解材料区域差和正面积重叠均为 0；命令行构建、原文件保留、资产保存／重载和预览生成均通过。完整记录见 [几何验收 JSON](assets/pushany-geometry-step1-qc.json)。本机运行产物在 `runs/pushany-geometry-step1/`；该目录不纳入 Git，输入示例和验收记录保留在仓库。

新增 [22 项测试](../tests/test_flow_contact_pushany_geometry.py) 覆盖解析矩形／偏心孔惯量、孔洞保留、Pymunk 碰撞块构造、材料外法向、完整工具接近、封闭空腔、曲边／尖角、复杂图形采样不足、无效输入、哈希、存取与损坏检测。

全仓库 `unittest` 共 **92 项通过**，包括既有 T 响应库、执行器与浏览器集成检查；本次完整运行约 55 秒。

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_flow_contact_pushany_geometry.py' -v
```

## 5. 当前边界与下一步

接触掩码验证的是整个局部接近段，以及圆工具从无限外部空间进入预接触位置的连通性；它尚未规划从实际工具初态出发的换边路径。配置空间圆弧用保守多边形近似，本例设置下最大额外膨胀界约为 `0.000565 px`，报告中保存该界。

默认每外环至少 128 点、每孔至少 8 点，先满足下限，再尽量按总弧长分配。孔数过多导致最低配额超过 256 时明确报错；复杂轮廓即使能仿真，也可能被标记为采样不足。当前质量门槛为边界 Hausdorff 距离 ≤0.01L、区域差 ≤1%，均是可配置的初始值，不代表已验证的学习精度保证。

下一步是图片／SVG 的区域解析和导入预览，让这些输入源调用现有 `build_shape_asset`；通用 gym、真实响应采集和模型训练继续按 [5.3 目标文档](flow-contact-5.3-goals.md) 推进。

## 6. schema v2：保存区域，当前只在外部推动

“材料轮廓属于哪个环”和“圆工具能在哪个区域移动”分别记录。工具有有限半径，过窄的通道会切断其自由空间；一个材料孔洞可能被分成多个工具区域，过小的孔则没有可容纳工具的自由空间。

| 字段 | 含义 |
|---|---|
| `ring_ids[N]` | 采样点所属材料环；0 外环、1…H 为各孔边界 |
| `free_region_boundaries` | 工具圆心自由空间分量的边界；区域 0 取边界外部，其余取边界内部 |
| `free_region_kinds[R]` | `exterior`、`hole` 或 `enclosed_pocket` |
| `free_region_source_ring_ids[R]` | 对应的材料孔环 ID；无对应孔洞的外部／窄口空腔为 −1 |
| `precontact_region_ids[N]` | 预接触圆心所属区域；0 外部、正数有界区域、−1 为障碍或边界带 |
| `local_contact_valid_mask[N]` | 不先排除孔内点时，当前法向接近原语的局部几何可行性 |
| `local_invalid_reason[N]` | 尖角、重叠、接近遮挡或多点接触等局部原因 |
| `region_contact_masks[R,N]` | 每个区域对应的局部可行候选集合，仅作几何分类，不代表已经采集响应 |
| `geom_valid_mask[N]` | 当前外部策略的掩码，等于 `region_contact_masks[0]` |

`asset.classify_pusher_region(center_local)` 返回当前圆心的区域 ID。实际工具世界位置须先按当前物体位姿变换到局部坐标；不要使用源图片坐标变换替代世界／物体变换。区域 ID 绑定当前几何与工具半径，不能跨资产直接比较。

当前 `active_contact_policy="exterior_only"`。孔内局部可行候选保存下来，孔内推动、换边、退离及对应训练标签留待后续优化；当前不把这些点输出成效果零分。分类和局部路径检查不代表从实际工具状态出发的完整转移规划已经完成。

新增 5 项区域测试，几何测试合计 **27 项通过**，覆盖双孔分区、同孔窄颈导致的分裂、太小孔洞、无界外部／窄口空腔分类，以及存取。五种示例重建后的**外部候选掩码与 v1 逐元素一致**；v2 输出在 `runs/pushany-geometry-regions-v2/`，记录见 [区域分类验收](assets/pushany-geometry-regions-v2-qc.json)。

本次更新后全仓库 **97 项测试通过**，完整运行约 57 秒。

v1 文件保持原样，当前加载器对旧 schema 明确报错；可使用原 `source.json` 与原配置重建 v2，并重新绑定依赖几何／采样哈希的资产。旧 `runs/pushany-geometry-step1/` 及其验收记录是历史版本，不静默补字段或覆盖。
