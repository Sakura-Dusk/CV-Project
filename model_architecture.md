# Flow → Contact 模型架构

整理日期：2026-12-10。

![Flow → Contact 模型架构](Project/assets/model-architecture.svg)

本文定义与 [`data_format.md`](data_format.md) 对齐的第一版 Flow → Contact 模型。模型面向二维平面刚体，输入使用推动开始时的物体局部坐标，输出候选接触配置上的 Contact score。旧的固定 256 模型作为 legacy baseline 保留。

本文只确定数据编码、网络结构和跨二维几何泛化所需的归纳偏置。训练数据按照 [`data_format.md`](data_format.md) 提供，训练损失和 `contact_score` 的具体变换 `g` 暂时单独确定。

## 1. 模型接口

legacy baseline 的模型输入为一个 batch：

```text
points_local   [B, 256, 2]
normals_local  [B, 256, 2]
flow_ref       [B, 256, 2]
```

三个数组中的第 `i` 项始终对应同一个边界材料点。点沿物体轮廓按弧长顺序排列，位置、法向和 Flow 都使用推动开始时的物体坐标系。

legacy baseline 的模型输出为：

```text
contact_logits [B, 256]
contact_score  [B, 256]
```

每个边界候选独立得到一个分数。模型只负责 Contact score 预测，不输出推动方向、推动距离、推动时间或机器人 action。Action 生成由后续工作单独负责。

### 1.1 Adaptive Flow 的可变候选扩展

Adaptive Flow 的新数据保持 256 个基础弧长采样点，并为角点额外增加方向候选。因此一条样本的有效候选数 `N_valid` 可以超过 256。为批处理设定固定上限 `N_max`，不足部分进行 padding，并增加

```text
candidate_mask [B, N_max]
```

输入输出变为

```text
points_local   [B, N_max, 2]
normals_local  [B, N_max, 2]
flow_ref       [B, N_max, 2]
candidate_mask [B, N_max]
contact_logits [B, N_max]
contact_score  [B, N_max]
```

所有 padding 行都必须在损失、局部图消息传递、注意力、全局 pooling 和最终 argmax 中屏蔽。`N_valid` 由 `candidate_mask` 的有效数量确定。旧版 `best.pt` 仍是固定 256 候选的 checkpoint，不能直接用于当前 400 行 padding 格式，需要使用新模型重新训练。当前训练数据的 `N_max=400`，每个 PushT 样本包含 288 个有效候选。

如果部分有效候选暂时没有可靠标签，训练接口还应接收可选的 `label_mask[B,N_max]`。监督掩码使用 `candidate_mask & label_mask`，推理时仍允许所有 `candidate_mask=1` 的候选参与排序。

角点重复候选不能简单当作普通弧长序列插入。当前实现对基础边界顺序和角点父节点建立拓扑优先的边界图，再用几何 KNN 边补充局部上下文。重复位置的不同方向候选通过父节点边、局部几何和各自法向进入消息传递。当前数据协议保证基础点位于前 256 行、角点扩展候选位于后续行，因此不需要新增物理输入字段。

## 2. 总体结构

```text
points_local, normals_local, flow_ref, candidate_mask
                ↓
      几何和运动特征构造
                ↓
      边界局部消息传递模块
                ↓
      N_max 个候选级特征 h_i
                ↓
   全局 token + 边界图 Transformer
                ↓
       候选级特征 h_i^global
       全局特征 g^global
                ↓
       共享点级输出头
                ↓
       N_max 个 contact logits
```

主模型使用边界图和全局注意力共同编码物体。边界图负责局部形状和相邻材料点关系，全局 token 负责整条边界和整体 Flow 上下文。

## 3. 输入特征

### 3.1 尺度归一化

从 `points_local` 计算物体尺度 `L`。第一版使用边界点最大两两距离作为尺度：

```text
L = max_i,j ||p_i - p_j||
```

位置和 Flow 使用归一化值：

```text
p_i_norm = p_i / L
f_i_norm = f_i / L
```

`L` 的对数作为一个全局尺度特征输入模型。这样可以同时保留形状比例和实际物理尺寸信息。

接触探针和物理执行规则已经体现在外部提供的 `contact_score` 标签中，模型输入不包含这些 Action 生成参数。

### 3.2 点级特征

对每个边界点构造：

```text
p_i_norm                 2 维
n_i                      2 维
f_i_norm                 2 维
dot(f_i_norm, n_i)       1 维
dot(f_i_norm, t_i)       1 维
||f_i_norm||             1 维
ds_prev / L              1 维
ds_next / L              1 维
curvature_i              1 维
```

此外增加两个由现有输入在线计算的特征。

```text
signed_turn_i            1 维
is_extra_candidate_i     1 维
```

`signed_turn_i` 使用相邻切向量的有符号夹角，区分凸角和凹角。`is_extra_candidate_i` 标记角点方向扩展候选。模型内部特征总维度为 14，外部输入字段保持不变。

法向沿用数据格式中的外法向。内法向由 `-n_i` 得到，模型输入不重复保存另一组法向。

## 4. 边界局部消息传递

### 4.1 边界图

当前实现优先使用边界拓扑构图。基础 256 个点连接轮廓中的前后邻居，角点方向候选连接到对应基础点及其前后邻居。剩余边由局部欧氏 KNN 补充，默认每个候选保留 12 个有效邻居。padding 行不会成为中心节点或消息来源。拓扑边带有独立的边类型标记，模型可以区分轮廓邻接和几何近邻。

这种图结构不把追加的角点候选和 padding 行错误地接成一条循环边界，也不使用固定的物体类别或点编号语义。

### 4.2 相对边特征

对边 `(i,j)` 构造：

```text
p_j_norm - p_i_norm
n_j - n_i
f_j_norm - f_i_norm
||p_j_norm - p_i_norm||
拓扑边标记
```

消息传递只使用局部相对关系和点级特征。这样不同几何的局部边、角点、凹槽和运动差异可以使用相同的参数编码。

### 4.3 局部编码器

当前实现使用两层残差 EdgeConv：

```text
输入特征           14 维
EdgeConv block 1   → 96 维
EdgeConv block 2   → 192 维
```

每层对 KNN 邻居的相对几何特征使用共享 MLP，并对一个候选的邻居消息做最大池化。输出为：

```text
H_local ∈ R^(B×N_max×192)
```

局部聚合发生在每个候选内部。它不会把候选集合压缩成一个向量。

## 5. 全局图 Transformer

在局部特征前加入一个可学习的全局 token：

```text
[global_token, h_1, h_2, ..., h_Nmax]
```

使用四层 pre-norm Transformer encoder：

```text
hidden size       192
attention heads     6
feed-forward size 384
dropout           0.1
```

注意力 bias 使用相对信息：

```text
归一化弧长距离
归一化欧氏距离
法向夹角
Flow 差异
```

模型不使用依赖采样起点的绝对 index embedding。每个候选的 token 在 Transformer 中持续保留，因此全局编码不会丢失候选级身份。Transformer 的 key padding mask 使用 `candidate_mask`，全局 token 的 pooling 也只读取有效候选。全局 token 提供整条边界和完整 Flow 的上下文。

输出为：

```text
H_global ∈ R^(B×N_max×192)
G_global ∈ R^(B×192)
```

## 6. 候选级输出头

对每个有效候选拼接候选级特征和全局特征：

```text
z_i = [H_global[i], G_global]
```

共享输出头为：

```text
384 → LayerNorm → 192 → GELU → 1
```

得到：

```text
contact_logits ∈ R^(B×N_max)
```

`contact_score` 根据当前固定的标签和输出约定计算。模型使用逐候选输出，不对有效候选做 softmax，因此多个候选可以同时得到较高分数。padding 行在输出后强制屏蔽。

## 7. 跨二维几何泛化

### 7.1 物体表示

模型不输入物体 ID，也不使用物体类别专用参数。不同几何统一按照以下方式表示：

```text
局部坐标
外法向
归一化弧长顺序和候选父节点关系
局部相邻关系
点级目标位移
```

T 形、L 形、圆形和其他二维边界都使用相同的输入接口。

### 7.2 循环起点不变性

弧长采样的起点不具有物理意义。对基础 256 个弧长点，训练时对以下字段同步执行随机循环移位。角点扩展候选同时更新其 `parent_index` 和相关元数据：

```text
points_local
normals_local
flow_ref
contact_score
candidate_mask
```

这样模型依赖局部关系和整体形状，而不依赖某个固定采样 index。

### 7.3 尺度处理

归一化坐标用于学习几何比例，`L` 以及执行参数相对于 `L` 的比例用于保留物理尺寸信息。这样模型可以区分：

```text
形状相似但尺寸不同
尺寸相似但局部几何不同
```

### 7.4 几何级数据划分

验证跨几何泛化时，训练集、验证集和测试集按物体几何划分。相同物体的不同位姿不能代替未见几何测试。

推荐划分：

```text
训练集    一组二维几何
验证集    未参与训练的二维几何
测试集    另一组未见二维几何
```

训练中可以增加边界采样扰动、尺度扰动和随机循环移位。所有扰动必须同步作用于点、法向、Flow 和标签索引。

## 8. 当前模型的假设

第一版模型假设：

1. 物体是单个二维平面刚体。
2. 基础边界按弧长稳定采样 256 个点。
3. 角点可以额外产生多个方向候选，样本有效候选数可以变化。
4. 每个候选在短 Flow 窗口内保持材料点和作用方向身份。
5. 外部数据为每个有效候选提供一个接触分数。

多边界组件可以通过 `component_id` 和有效点 mask 扩展。多接触协同需要改变输出语义，当前模型只表示单个初始接触点的效用。

## 9. 实现配置

第一版建议固定：

```text
N_base = 256
N_max = 400（当前 PushT 数据）
节点隐藏维度 = 192
EdgeConv 层数 = 2
Transformer 层数 = 4
Attention heads = 6
FFN hidden size = 384
KNN 邻居数 = 12
Dropout = 0.1
```

上述配置是首版容量基线。当前纯 PyTorch 实现包含 1,434,745 个可训练参数，参数量可以通过 `count_trainable_parameters()` 重新统计。当前配置是针对 3000 条 PushT 数据的容量起点，后续可以根据训练误差和几何级验证结果调整宽度或层数。

训练损失暂不在本文固定。数据提供的 `contact_score` 直接作为监督目标。若数据同时保存原始 coverage 和 `g(q)` 变换结果，二者应分别记录，便于比较不同分数定义。

## 10. 评估重点

模型评估应至少包含：

```text
未见几何上的 top-k 接触排序
固定探针下的实际 coverage
固定探针下的 Flow tracking error
top-1 与候选最优点之间的 regret
多个有效接触点的召回率
```

下游 Action 工作可以使用模型输出的 Contact score 选择接触点，并单独评估动作生成效果。模型本身首先评估未见几何上的 Contact score 排序和分数预测质量。
