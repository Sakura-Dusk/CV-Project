# PushT 与 PushAny 单步接触预测的数据和模型接口

**新数据统一使用七个模型输入。** 对一个初始静止的二维刚体，给定短步目标 Flow，模型预测每个外轮廓接触候选的效果分数。内外轮廓共同描述材料区域。两组位置都以真实物理质心为原点。

本文规定重新生成数据、训练和在线推理共用的接口。完整任务采样、局部目标分层、闭环纠偏及对照实验见[模型输入与数据生成方案](flow-contact-data-generation.md)。当前训练入口使用[读取器](../../flow_contact_dataset.py)、[最终模型](../../models/flow_contact_model_final.py)和[训练脚本](../../train_flow_contact.py)，均已接入七字段接口。第 6 节说明如何验证新格式。

## 1. 模型输入与输出

`B` 表示批量大小，`K` 表示单个物体的轮廓环总数（1 个外环加全部孔洞），`K_max` 是当前批次中最大的环数。**只有 `ring_offset` 的长度随物体变化。** 单个样本去掉首维，`moment_per_mass` 仍保留长度为 1 的维度。下表同时给出模型调用与第 4 节文件存储之间的对应关系。

| 来源 | 模型输入 | 批量形状 | 类型 | 物理含义 |
|---|---|---|---|---|
| 样本 | `points_local` | `[B, 400, 2]` | float32 | 从物理质心指向候选材料点的向量，px |
| 样本 | `normals_local` | `[B, 400, 2]` | float32 | 每行对应的单位外法向，取负得到施力方向 |
| 样本 | `flow_ref` | `[B, 400, 2]` | float32 | 同一材料点从初态到短目标的位移，用初态物体局部轴表达，px |
| 样本 | `candidate_mask` | `[B, 400]` | bool | `True` 表示有效候选，`False` 表示填充 |
| 静态资产 | `geometry_points` | `[B, 400, 2]` | float32 | 外环和全部孔洞的有序边界点，相对物理质心，px |
| 静态资产 | `ring_offset` | `[B, K_max + 1]` | int64 | 每个环在几何表中的起始下标，加末尾边界 400。组批时右侧补 400 |
| 静态资产 | `moment_per_mass` | `[B, 1]` | float32 | 绕物理质心、垂直于平面的转动惯量除以总质量，px² |

下面是目标模型的调用示例。训练与推理使用相同字段。

```python
outputs = model(
    points_local=points_local,
    normals_local=normals_local,
    flow_ref=flow_ref,
    candidate_mask=candidate_mask,
    geometry_points=geometry_points,
    ring_offset=ring_offset,
    moment_per_mass=moment_per_mass,
)
logits = outputs["contact_logits"]  # float32 [B, 400]
scores = outputs["contact_score"]   # float32 [B, 400]
```

输出按候选原序排列。每个有效候选独立做 sigmoid，填充行的 logits 和分数均置零。训练标签 `contact_score` 单独传给损失函数。控制层负责可达性、推距、作用时间、换点和重规划。

### 两个 400 的含义

`N_CANDIDATES = 400` 是候选表容量，`N_GEOMETRY = 400` 是几何采样总数。两个常量独立配置。只有候选表内部的位置、法向、Flow、掩码、标签和输出逐行对应。按相同下标拼接两组点会把无关的位置配在一起。

![Q 的候选表有 273 个有效方向，几何表有 270 个外环点和 130 个内环点](assets/flow-contact-q-inputs.svg)

以内置 `upper-Q` 为例，索引从 0 开始，区间不含右端点。

| 数据 | 行区间 | 含义 |
|---|---|---|
| 候选表 | `[0:256]`、`[256:273]`、`[273:400]` | 256 个外轮廓基础点、17 个角点方向、127 行填充 |
| 几何表 | `[0:270]`、`[270:400]` | 外环和内环，分别连接首尾 |
| `ring_offset` | `[0, 270, 400]` | 第 269 点连回 0，第 399 点连回 270 |

例如第 300 行在候选表中是填充，在几何表中是孔洞边界。`candidate_mask` 只作用于候选分支。几何分支无需额外有效性掩码。

## 2. 坐标与质量分布

### 2.1 以物理质心为原点

生成前先统一物体的尺寸和局部轴。设 \(c\) 是仿真刚体局部坐标中的物理质心，\(x_i\) 和 \(z_j\) 分别是该坐标系中的有效候选点和轮廓采样点。写入模型数据时只做一次原点转换。

$$
p_i=x_i-c,\qquad g_j=z_j-c.
$$

- **物理质心**决定施力的力臂。`points_local` 保存 \(p_i\)，`geometry_points` 保存 \(g_j\)。模型中保留这个原点，避免再次按点云均值或包围盒中心平移。推理时用 `body.local_to_world(p_i + c)` 恢复作用点。
- **面积质心**由扣除孔洞后的材料几何决定，可用于导入和对齐源几何。密度不均时它可能与物理质心不同。
- **规划中心**用于路径生成和短步限幅。生成 Flow 时取同一材料点在两个位姿下的世界坐标差，再转到初态物体局部轴。法向和位移只变换坐标轴，不加减原点偏移。填充行始终为零。

例如现有 Gym PushT 的面积质心为 \((0,40.714286)\)，物理质心为 \((0,45)\)，规划中心约为 \((-1.685345,41.127547)\)。当前 [PushT 生成器](../../pusht_generator/pusht_generator/generate.py)写出的有效候选相对面积质心，新数据应直接从刚体局部点减去 \((0,45)\)。若从原候选表换算，仅对有效行再减去 \((0,4.285714)\)。当前内置 PushAny 物体的物理质心位于局部原点。

### 2.2 密度不均的刚体

从真实质量配置或密度分布计算质量 \(m\)、物理质心 \(c\) 及绕该点的惯量 \(I_C\)。采用材料密度 \(\rho\) 时，积分区域 \(S\) 扣除全部孔洞。

$$
m=\int_S\rho(x)\,dA,\qquad
c=\frac{1}{m}\int_S x\,\rho(x)\,dA,\qquad
I_C=\int_S\|x-c\|^2\rho(x)\,dA.
$$

生成新数据时保持相对密度分布，将总质量统一为 1，仿真惯量同步设为原来的 \(I_C/m\)。写入 `moment_per_mass` 的值与仿真刚体的 `body.moment / body.mass` 一致。保留原始几何、质量配置、质心及坐标变换用于重放。模型只接收表中的七项。

| 相同轮廓下的变化 | 接口怎样表达 |
|---|---|
| 配重向一侧移动 | 两组位置随原点偏移，候选力臂改变 |
| 质心不变，质量向两端集中 | 两组位置保持不变，`moment_per_mass` 增大 |
| 质心和单位质量惯量均相同 | 当前平面刚体自由空间施力下的惯性响应相同 |

特别注意 [Gym 的 add_tee](../../pusht_generator/pusht_generator/vendor/gym_pusht/envs/pusht.py#L485) 使用两个矩形形心的平均值，惯量按横梁计算两次。现有 T 的单位质量惯量为 3000 px²，按均匀材料轮廓重新积分约为 1931.63 px²。若沿用 Gym 配置，使用前者。若选择均匀材料或重新配重，同步修改仿真与执行环境，并重新生成标签。仅修改模型输入会导致监督与动力学不一致。

本协议适用于静止起步、固定质量分布和第 5 节施力规则。真实部署需要已知或估计的物理质心与惯量。仅凭外形无法确定非均匀密度。空间变化的支撑压力、地面摩擦、移动配重以及附近障碍物的信息均未编码。若改用固定大小的力且允许总质量变化，还需考虑绝对质量。

## 3. 从同一几何生成两组点

仿真使用带孔的原始材料几何与保孔碰撞网格。候选表和几何表独立从解析轮廓采样。两张表共用物体局部轴、物理质心和长度单位。改变配重时保留原来的弧长采样规则。几何导入、切线判断与网格生成详见[二维几何生成协议](2d-geometry-generation.md)。

### 3.1 接触候选

1. 仅沿外轮廓等弧长采样 256 个基础点，避开法向不唯一的角点，依次放入前 256 行。
2. 对外轮廓的凸角和凹角，按有符号转角以 30° 步长展开外法向，包含两侧边法向，末段可短于 30°。同一角点的方向行连续追加，位置和 Flow 相同，法向与标签可以不同。保留原序，禁止按位置去重。
3. 剩余行补零，`candidate_mask` 的有效前缀为真。若有效候选超过 400，报告该资产和所需行数，避免静默截断。标签为零的有效行仍参与训练。孔洞没有候选或输出行。

### 3.2 几何采样与环切片

每个物体有一个外环和零个或多个孔洞。外环在前，之后按资产中的孔洞顺序逐环拼接。在数值坐标系中，外环取逆时针，孔洞取顺时针。每个环独立闭合，不重复保存首点。

1. **识别角点。** 计算每个环的真实弧长 \(L_j\)。在解析基元连接处用至少 5° 的切线跳变识别角点，记个数为 \(C_j\)。平滑圆弧或 Bézier 曲线的离散网格顶点不计为角点。折线导入时先检查多尺度转角稳定性。
2. **分配 400 个名额。** 初始按 \(400L_j/\sum_k L_k\) 分配，每环下限为 \(\max(16,C_j)\)。低于下限的环先固定到下限，再对其余环按周长重算，直到满足约束。各配额向下取整，余下名额按小数部分从大到小补齐，并列时按原顺序。若下限之和超过 400，报告超限并保留原始几何供复核。
3. **保留角点并按弧长采样。** 有角点的环从沿环遇到的第一个角点开始，以相邻角点划分区段。段内配额按段长用同样方法分配，每段至少 1 点。没有角点时从环的原始起点开始，整环作为一段。对起始弧长 \(s_a\)、长度 \(\ell_a\)、配额 \(n_a\) 的区段，采样位置为

$$
s_{a,k}=s_a+\frac{k\ell_a}{n_a},\qquad k=0,\ldots,n_a-1.
$$

每段含起点、不含末端，每个真实角点只占一个几何点。曲线通过弧长反求参数。每个物体的总采样数相同，绝对点间距随周长变化。

**保存环边界。** 单个物体的 `ring_offset` 是严格递增的 `int64[K+1]` 数组。前 \(K\) 个值给出各环的起点，最后一个值为 400，表示最后一环的右开边界。相邻边界之差就是该环点数。这与逐点标记环首表达的分组信息相同。对只有一个孔的 Q，只需保存三个整数就能直接切出两个环。

```python
import numpy as np

# 单个物体，按外环、孔洞 1、孔洞 2 … 的顺序拼接
geometry_points = np.concatenate(rings, axis=0).astype(np.float32)
ring_offset = np.cumsum([0, *map(len, rings)], dtype=np.int64)

# 第 j 个环只在自身内部连边
start, stop = ring_offset[j:j + 2]
ring = geometry_points[start:stop]
edges = (ring, np.roll(ring, -1, axis=0))
```

| 已验证的几何 | 有效候选 | 外环点数 | 孔洞点数 | 磁盘 `ring_offset` |
|---|---:|---:|---:|---|
| PushT | 288 | 400 | 0 | `[0, 400]` |
| upper-O | 256 | 256 | 144 | `[0, 256, 400]` |
| upper-Q | 273 | 270 | 130 | `[0, 270, 400]` |
| lower-a | 283 | 331 | 69 | `[0, 331, 400]` |

在 PushT 和 12 个内置 PushAny 形状上，将采样点按环连接，与高精度参考轮廓逐环比较。400 点时最大离散 Hausdorff 距离约为 0.0472 px（Shapely，`densify=0.25`），最大材料区域相对对称差约为 0.0312%。这组结果只验证了几何还原精度。更小的孔洞、更窄的凹槽和更长的曲线需要单独验收。

## 4. 数据存储与 DataLoader

### 4.1 每个目标一份样本，每个物理配置一份静态资产

推荐沿用样本和静态资产分开的方式。对同一物体的不同目标，三项静态输入只存一次。每个 `asset_id` 唯一对应一套几何、密度配置和候选模板。形状名、样本编号和质量配置 ID 仅用于检索、划分和复核。

```text
dataset/
├── manifest.json
├── queries.jsonl                            # 采集来源、任务、路径和划分
├── diagnostics/<asset_id>/sample_NNN.npz    # 初始覆盖率、峰值、首次峰值帧
├── responses/<response_id>.npz              # 可选的自由空间响应缓存
├── assets/
│   ├── pusht-gym.npz
│   └── upper-Q.npz
└── samples/
    ├── pusht-gym/sample_000.npz
    └── upper-Q/sample_000.npz
```

| 文件 | 字段与单条形状 |
|---|---|
| `samples/<asset_id>/sample_NNN.npz` | `points_local[400,2]`、`normals_local[400,2]`、`flow_ref[400,2]`、`candidate_mask[400]`、训练标签 `contact_score[400]` |
| `assets/<asset_id>.npz` | `geometry_points[400,2]`、`ring_offset[K+1]`、`moment_per_mass[1]` |
| `diagnostics/<asset_id>/sample_NNN.npz` | `initial_coverage[1]`、`peak_coverage[400]`、`peak_step[400]`，供重算标签与诊断 |
| `responses/<response_id>.npz` | `response_poses[400,101,3]`，用于满足复用条件的仿真 |

数组类型与第 1 节一致，标签为 float32，范围为 [0, 1]。清单示例如下，路径相对清单所在目录解析。示例用 `schema_version=3` 区分早期以面积质心为原点的设计。

```json
{
  "schema_version": 3,
  "frame": "physical_com_local_px",
  "n_candidates": 400,
  "n_geometry": 400,
  "probe": {"mode": "follow", "profile": "continuous", "dt": 0.01, "steps": 100},
  "score": {"quantity": "peak_material_coverage", "transform": "logit", "temperature": 0.4, "center": 0.9},
  "assets": {
    "pusht-gym": {"sample_dir": "samples/pusht-gym", "asset_file": "assets/pusht-gym.npz"},
    "upper-Q": {"sample_dir": "samples/upper-Q", "asset_file": "assets/upper-Q.npz"}
  }
}
```

`Dataset` 按清单读取样本，按 `asset_id` 缓存静态资产，返回含七项输入和一项标签的字典。[诊断字段和响应缓存](flow-contact-data-generation.md#42-文件与字段)与样本分开存储，不传入模型。仿真另存源几何、碰撞网格、质量配置、初始位姿和目标位姿等复现资料，避免从 400 个几何点反推碰撞网格或惯量。

### 4.2 只在组批时填充 ring_offset

磁盘只存真实环。`DataLoader` 的 `collate_fn` 用最后一个边界 400 在右侧补齐，直到长度为本批的 `K_max + 1`。相邻边界相同表示空切片，构图、池化和积分时跳过。**全部 400 个几何点始终有效。**

| 同一批次 | 真实环数 | 磁盘值 | 组批后 | 有效环 |
|---|---:|---|---|---|
| PushT | 1 | `[0, 400]` | `[0, 400, 400]` | `[True, False]` |
| upper-Q | 2 | `[0, 270, 400]` | `[0, 270, 400]` | `[True, True]` |

下面的训练组批函数接收 NumPy 数组或 CPU 张量，可以直接用作 `DataLoader(dataset, batch_size=..., collate_fn=collate_contact)` 的回调。在线推理只构造 `inputs`，不读标签。

```python
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import default_collate

N_CANDIDATES = 400
N_GEOMETRY = 400
FIXED = ("points_local", "normals_local", "flow_ref", "candidate_mask",
         "geometry_points", "moment_per_mass")

def collate_contact(batch):
    offsets = []
    for row in batch:
        o = torch.as_tensor(row["ring_offset"])
        if (o.dtype != torch.int64 or o.ndim != 1 or o.numel() < 2
                or o[0] != 0 or o[-1] != N_GEOMETRY or (o.diff() < 16).any()):
            raise ValueError("Invalid unpadded ring_offset")
        offsets.append(o)
    inputs = {key: default_collate([r[key] for r in batch]) for key in FIXED}
    inputs["ring_offset"] = pad_sequence(
        offsets, batch_first=True, padding_value=N_GEOMETRY
    )
    target = default_collate([r["contact_score"] for r in batch])
    return inputs, target
```

取出一个批次即可检查每个环的左右边界和有效性。`ring_mask`、环数和每点的环编号均可推导，不增加输入字段。

```python
inputs, target = next(iter(loader))    # loader 使用上面的 collate_contact
offset = inputs["ring_offset"]           # [B, K_max + 1]
lo, hi = offset[:, :-1], offset[:, 1:]
ring_mask = hi > lo                      # [B, K_max]
ring_count = ring_mask.sum(dim=1)        # [B]
```

`ring_offset` 用作索引。环起点和孔洞顺序不携带形状类别信息。模型可以沿每个环独立编码，再通过全局池化或交叉注意力与候选特征融合。几何点聚合可使用局部弧长权重，以减小小孔最低配额造成的采样密度差异。

## 5. 单步 Flow 和标签如何生成

### 5.1 采样候选与短目标

1. 按第 3.1 节建立外轮廓候选表。用生成器的双精度材料点与法向仿真，写入样本时转为 float32。
2. 按[三类运动来源](flow-contact-data-generation.md#3-每种几何的首轮采样配额)生成短目标。完整任务沿 BIT* 路径逐段重复取步，在**规划中心**独立限制平移至 17 px、转角至 ±0.21 rad，保留段尾余量。分层目标直接按**物理质心**位移和相对转角构造。末端与恢复目标来自路径余量及重新规划。三类目标都需检查位姿合法性。
3. 对第 i 个材料点求初态和短目标下的世界坐标之差，再旋回初态局部轴。用列向量记法，令 \(p_i\) 为样本局部点，\(R\) 为相对旋转，\(t_C\) 为物理质心在初态局部轴下的位移，则

$$
f_i=(R-\mathrm{Id})p_i+t_C.
$$

同一角点的所有方向共享 \(f_i\)。保存的是目标位移。每个候选独立试推的实际运动只用于生成标签。

### 5.2 逐候选试推

以 [PushT 生成器](../../pusht_generator/pusht_generator/generate.py) 和 `pushany_generator/pushany_generator/generate.py` 中的 `normal_profile`、`rollout`、`contact_scores` 为准。每个有效候选从相同静止位姿独立重置。移除仿真圆杆，保留桌壁，在固定材料点施力。每个子步按最新刚体姿态重新计算世界作用点、物理质心和内法向。

| 配置 | 取值 |
|---|---|
| 方向与时序 | `follow` 跟随材料内法向，`continuous` 使用平滑后的法向速度序列 |
| 控制与仿真 | 10 Hz，10 个控制周期，100 个 0.01 s 子步，共 1 s |
| 速度序列的校准参数 | KP = 100，KV = 20，初始间距 2 px，行程 56 px |
| 环境 | 重力为零，`space.damping=0`，形状摩擦与弹性为零，使用各自生成器的碰撞网格和桌壁 |
| 碰撞求解 | PushT 默认 10 次迭代，PushAny 30 次，重放时保留各自设置 |

令 \(d\) 为世界系的单位内法向，\(x\) 为世界作用点，\(C\) 为世界物理质心，\(v_k\) 为 `normal_profile` 第 k 步给出的参考速度，\(m\) 与 \(I\) 取自实际刚体。二维叉积取标量。施力公式为

$$
h=(x-C)\times d,\qquad
F_k=\frac{v_k}{\Delta t\left(1/m+h^2/I\right)}d.
$$

生成器在速度回调中调用 `apply_force_at_world_point`，由 Pymunk 积分。相同的参考速度对应的实际力随力臂和惯量变化。碰撞、网格或积分失败时应报告场景与候选编号，避免把采集失败当作有效零分。

### 5.3 计算监督分数

以短目标材料区域 \(S^\star\) 为参照，\(S_i(k)\) 为第 i 个候选推动到第 k 帧的材料区域。两者均扣除孔洞。包含初态在内共 101 帧。

$$
q_i=\max_{0\le k\le100}
\frac{\operatorname{Area}(S_i(k)\cap S^\star)}
     {\operatorname{Area}(S^\star)}.
$$

将峰值裁剪到 [0, 1]。对 \(0<q_i<1\)，令 \(\ell=\operatorname{logit}\)，按下式写入 `contact_score[i]`。

$$
y_i=\sigma\left(\ell(0.9)+\frac{\ell(q_i)-\ell(0.9)}{0.4}\right).
$$

端点 0 和 1 保持原值。读取时直接使用 \(y_i\)，不要再次变换。这个分数衡量施力窗口内能达到的最高覆盖效果，无法确定最优停止时间。建议另存初始覆盖率、逐候选峰值和最早峰值帧，用于[小步评分对照](flow-contact-data-generation.md#5-小步评分的风险与实验)。首轮实验保持原评分。

**现有生成器的行为**　两个生成器都可用 `--start x y yaw --goal x y yaw` 指定完整任务的起终位姿，单位为 px 和 rad，此时省略 `--samples` 和 `--sampling`，PushAny 一次指定一个形状。位姿的 x、y 表示刚体原点。现有入口仍从 BIT* 路径提取首步，直接构造局部目标时需在生成器中单独设置短目标，并按[质心到刚体原点的转换](flow-contact-data-generation.md#34-统一转换成-flow)修正位置。

### 5.4 孔洞对评分的影响

![孔位改变后最优接触点从直边变为角点](assets/flow-contact-hole-layout.svg)

**为什么要保留孔的位置？** 用第 5 节的 PushAny 协议做一组对照。两块边长 120 px 的方板各挖去 4 个边长 30 px 的轴对齐方孔。两板的面积质心与物理质心重合，以此为原点，A 的孔心为 (40, 0)、(0, 40)、(−40, 0)、(0, −40)，B 的孔心为 (24, 32)、(−32, 24)、(−24, −32)、(32, −24)。外环从 (−60, −60) 开始，首边沿 x 正向，候选从 0 编号。

两者的材料面积均为 10,800 px²，质量为 1，质心偏移为零，惯量约为 2616.667。边界统计矩阵均近似为 \(\operatorname{diag}(0.5,0.5,0.396497)\)，矩阵元素最大差小于 \(10^{-15}\)。初始位姿均为 (256, 256, 0)，目标是平移 (15.5, 6.9) px、转角为零。两个生成结果的全部候选位置、法向、掩码和 Flow 逐项相同。

| 对照 | 225 号左侧直边 | 257 号左上角 | 各自 272 个候选中的最高分 |
|---|---:|---:|---|
| 方板 A | **0.7294** | 0.7163 | 225 号 |
| 方板 B | 0.6927 | **0.7094** | 257 号 |

这些分数来自生成器对各候选的独立仿真。两块方板的外轮廓候选、惯性参数和 `boundary_gram` 一致，但孔位影响它们在相同运动下的材料重叠面积。`geometry_points` 与 `ring_offset` 保留了这种差异。具体网络的泛化能力仍需训练评测。

## 6. 模型接入与验收

### 6.1 训练和在线推理

- **读取与缓存。** [读取器](../../flow_contact_dataset.py)按清单加载样本和静态资产。切换几何、质量配置或坐标变换时重新构建缓存。训练时缺少任意输入须报告资产 ID，避免用零惯量或无孔模板代替。
- **候选特征。** 对每个有效候选，内法向 \(d_i=-n_i\)，有符号力臂 \(h_i=p_i\times d_i\)，回转半径 \(r_g=\sqrt{I_C/m}\)。可在[最终模型](../../models/flow_contact_model_final.py)内部计算 \(h_i/r_g\) 和 \(1/(1+(h_i/r_g)^2)\)。用前 256 个基础点拟合第 5.1 节的刚体变换，即可推导几何点的目标位移。
- **边界特征。** 如需 `boundary_gram`，在每个有效环上按弧长累加 \(u u^\top\)，再除以总周长。其中 \(u=(n_x,n_y,(x\times n)/r_g)^\top\)，\(x\) 已相对物理质心。这个三阶矩阵只作内部统计量。环索引、掩码及候选角点的方向重复次数不参与积分权重。
- **归一化和增强。** 若坐标与 Flow 除以 \(L\)，`moment_per_mass` 同步除以 \(L^2\)。旋转增强时同步旋转两组位置、外法向和 Flow。保持偏移数组、候选掩码、惯量和标签不变。环内循环移位可以单独进行，重排孔洞后需重新计算切片边界。
- **掩码与选点。** `candidate_mask` 用于候选构图、注意力、池化、损失和排序。`reachability_mask` 仅在[执行端](../../pusht_flow_contact_viz.py)使用实体推杆时与候选掩码取交集。排序前屏蔽无效分数，无有效项时返回无可执行候选。
- **数据划分。** 按几何划分训练、验证和测试集，同一轮廓的不同密度变体归入同一集合。建议采集同一外形下质心偏移和惯量变化的配对样本。按形状等权报告 Top-1 Regret（最优真实分减去首选点真实分）及分差不超过 0.05 的比例，另列小位移、小转角和闭环推杆结果。

### 6.2 验收清单

- 核对数据坐标系、实际仿真质心和单位质量惯量。模型位置加回刚体局部质心后，应恢复原始接触点。`moment_per_mass` 有限且大于零。
- 每份资产恰有 400 个有效几何点。磁盘偏移从 0 严格递增到 400，环数正确。逐环闭合后检查材料区域有效性、零长边、自交和孔洞位置。抽样复核逐候选标签。
- 组批测试至少覆盖全无孔、无孔与有孔混合、多个孔洞三种情况。只在组批后允许尾部重复 400。组批前后的有效环数、切片及候选标号完全一致。
- 检查有效候选的单位法向、重复角点的方向差异、分数范围和填充零值。混合一条 T 和一条 Q，`geometry_points` 为 `[2, 400, 2]`，`ring_offset` 为 `[2, 3]`，`moment_per_mass` 为 `[2, 1]`。两个输出均为 `[2, 400]`。接入模型后，在评估模式下验证同一样本单独与混合组批的分数在数值容差内一致。

### 6.3 当前生成器的核对命令

在仓库根目录运行。示例使用 Linux x86-64、Python 3.12、Pymunk 6.11.1 和两个完整生成器包。`pushany_generator/` 需要包含固定几何、字体及 vendor 文件。当前正式训练数据统一写入 `training/`，旧版 PushAny 发布数据保留在 `archive/data/pushany-mixed-v1/` 作为独立资料。

<details>
<summary>用新目录各采集一条 PushT 和 upper-Q 样本</summary>

```bash
mkdir -p runs
work=$(mktemp -d runs/contact.XXXXXX)
T=pusht_generator/pusht_generator
A=pushany_generator/pushany_generator
py=.venv-pusht/bin/python
install -m 755 "$T/vendor/plan" "$work/plan-t"
install -m 755 "$A/vendor/plan" "$work/plan-any"

"$py" -B "$T/generate.py" --out "$work/t" --planner "$work/plan-t" \
  --sampling random --seed 20261210 --samples 1 --workers 1 \
  --mode follow --profile continuous --n-max 400 --direction-step-deg 30 --training-only

"$py" -B "$A/generate.py" --out "$work/any" --planner "$work/plan-any" \
  --shapes upper-Q --sampling random --seed 20261210 --samples 1 --workers 1 \
  --mode follow --profile continuous --n-max 400 --direction-step-deg 30 --training-only

printf '本次输出目录为 %s\n' "$work"
```

PushT 写入 `$work/t/training/follow/pusht/`，PushAny 写入 `$work/any/training/follow/pushany/upper-Q/`。`--samples` 按物体计数。`--shapes all` 可采集全部内置形状，`--source <文件>` 可单独导入自定义轮廓。位姿种子不固定 BIT* 绕行的首段，需保存实际短目标以便重放。

这两条命令只生成四个候选输入和一项监督。导出联合训练数据时，按第 2 节统一原点，按第 3.2 节采样，按第 4 节另存静态资产和清单。`train_flow_contact.py` 使用 `candidate_mask` 屏蔽填充行，并同时读取三项静态输入。

</details>
