# Adaptive Flow 推动规划研究

本文整理当前主线路上的 Adaptive Flow 研究。目标是在保留 BIT*、单步 Contact 预测器和 Simulator 执行链路的基础上，让系统判断每个短 Flow 是否应该立即完成一次推动，或者继续等待后续 Flow，并将多个短 Flow 合并为一个推动段。

---

## 1. 研究动机

当前链路对 BIT* 产生的每个短 Flow 单独处理：

$$
\text{BIT*}
\rightarrow
\text{短步 Flow}
\rightarrow
\text{Contact 预测}
\rightarrow
\text{Action}
\rightarrow
\text{重新规划}
$$

这种方式能够处理短步跟踪，但每个 Flow 都触发一次 Contact 选择和 Action 执行。对于较长的目标路径，可能出现以下情况：

- 相邻多个 Flow 可以由同一个接触点连续完成
- 每个 Flow 都重新接触会增加执行时间
- 推动器频繁离开和接近物体会增加碰撞风险
- 过早执行一个很短的推动会限制动作效率
- 接近目标时又需要更短的 Flow 来降低过冲

Adaptive Flow 的目标是学习或计算一个推动段的结束位置：

$$
\text{Flow}_t
\rightarrow
\begin{cases}
\text{commit} & \text{完成当前推动段}\\
\text{merge} & \text{合并后续 Flow}
\end{cases}
$$

---

## 2. 当前 Baseline 的实际链路

### 2.1 BIT* 输出

当前物体位姿和目标位姿分别表示为：

$$
g_t=(x_t,y_t,\theta_t)
$$

$$
g_{\mathrm{goal}}
 =
(x_{\mathrm{goal}},y_{\mathrm{goal}},\theta_{\mathrm{goal}})
$$

BIT* 在 \(SE(2)\) 中规划一条路径：

$$
P=
(g_0^{\mathrm{path}},
g_1^{\mathrm{path}},
\ldots,
g_M^{\mathrm{path}})
$$

当前实现将像素坐标转换到 BIT* 使用的米制坐标，规划完成后再转换回像素坐标。

### 2.2 从路径选择短步目标

在 generator 模式中，系统使用 BIT* 路径中的第一个后续状态，并以 T 形物体几何中心进行路径规划。随后对平移和旋转进行裁剪。

平移裁剪为：

$$
\Delta p
 =
p^{\mathrm{path}}_1-p_t
$$

$$
\Delta p
\leftarrow
\frac{h_{\max}}{\|\Delta p\|_2}\Delta p
\quad
\text{if }
\|\Delta p\|_2>h_{\max}
$$

旋转裁剪为：

$$
\Delta\theta
 =
\operatorname{wrap}
\left(
\theta^{\mathrm{path}}_1-\theta_t
\right)
$$

$$
\Delta\theta
\leftarrow
\operatorname{clip}
\left(
\Delta\theta,
-\theta_{\max},
\theta_{\max}
\right)
$$

当前 pusht_flow_contact_viz.py 的默认局部限制约为：

$$
h_{\max}=17\text{ px}
$$

$$
\theta_{\max}=0.21\text{ rad}
$$

普通 bitstar 模式会先选择 BIT* 路径中的第一个有效 Waypoint，再交给 ShortFlowPlanner 做平移和旋转裁剪。linear 模式跳过 BIT*，直接从当前位姿朝目标位姿生成受限短步。

### 2.3 从短步目标位姿构造逐点 Flow

设局部边界点为 \(p_i\)，当前位姿和短步目标位姿分别为：

$$
g_t=(R_t,t_t)
$$

$$
g_{t+1}^{\mathrm{short}}
 =
(R_{t+1},t_{t+1})
$$

边界点在当前位姿和目标位姿下的世界坐标为：

$$
x_i^{\mathrm{current}}
 =
R_t p_i+t_t
$$

$$
x_i^{\mathrm{target}}
 =
R_{t+1}p_i+t_{t+1}
$$

转换到当前物体局部坐标系后，得到：

$$
F_i^{\mathrm{local}}
 =
R_t^{\mathsf T}
\left(
x_i^{\mathrm{target}}
-
x_i^{\mathrm{current}}
\right)
$$

最终模型输入为：

$$
\texttt{flow\_ref}
 =
\left[
F_1^{\mathrm{local}},
\ldots,
F_N^{\mathrm{local}}
\right]
\in\mathbb{R}^{N\times 2}
$$

当前模型接收：

$$
\texttt{points\_local},
\quad
\texttt{normals\_local},
\quad
\texttt{flow\_ref}
$$

并输出：

$$
\texttt{contact\_score}\in\mathbb{R}^{N}
$$

### 2.4 当前重规划方式

一次推动循环为：

$$
g_t
\rightarrow
g_{t+1}^{\mathrm{short}}
\rightarrow
F_t
\rightarrow
c_t
\rightarrow
a_t
\rightarrow
g_{t+1}^{\mathrm{actual}}
$$

然后根据实际推动后的物体位姿重新运行 BIT*。

当前 auto-replan 每轮只处理一个短步 Flow。系统没有判断多个 Flow 是否可以合并，也没有保存一个跨多个 Flow 的 Contact 段。

---

## 3. Adaptive Flow 的规范问题定义

设 BIT* 或其他参考规划器提供一串短 Flow：

$$
\mathcal{F}
 =
(F_1,F_2,\ldots,F_T)
$$

需要将这些 Flow 划分为若干连续推动段：

$$
0=\tau_0<\tau_1<\cdots<\tau_K=T
$$

第 \(k\) 个推动段使用接触点 \(c_k\)，覆盖：

$$
F_{\tau_{k-1}+1:\tau_k}
$$

最终计划为：

$$
P=
\left\{
(\tau_{k-1},\tau_k,c_k,a_k)
\right\}_{k=1}^{K}
$$

其中：

- \(\tau_{k-1}\) 和 \(\tau_k\) 是推动段边界
- \(c_k\) 是该段使用的接触点
- \(a_k\) 是该段的实际推动动作

系统需要同时决定：

1. 当前推动段是否结束
2. 下一个 Flow 是否并入当前推动段
3. 当前推动段使用哪个 Contact
4. 该段 Action 是否能够在 Simulator 中完成目标

---

## 4. Merge 与 Commit 决策

### 4.1 二分类形式

对于当前正在累积的 Flow 段 \(F_{i:j}\)，定义：

$$
z_j\in\{\mathrm{commit},\mathrm{merge}\}
$$

其中：

- commit 表示当前段在 \(j\) 结束并立即执行
- merge 表示等待 \(F_{j+1}\)，继续扩大当前段

模型可以输出：

$$
p_{\mathrm{merge}}
 =
P
\left(
z_j=\mathrm{merge}
\mid
G,F_{i:j},F_{j+1},c,s_j
\right)
$$

当 \(p_{\mathrm{merge}}\) 低于阈值，或者合并后的物理风险过高时，系统执行 commit。

### 4.2 段级代价形式

也可以让模型直接预测候选推动段的代价：

$$
\widehat C(i,j,c)
$$

它表示从第 \(i\) 个 Flow 开始，到第 \(j\) 个 Flow 结束，使用接触点 \(c\) 执行一个推动段的预期代价。

代价可以包含：

$$
C(i,j,c)
 =
\lambda_{\mathrm{track}}E_{\mathrm{track}}
 +
\lambda_{\mathrm{risk}}R
 +
\lambda_{\mathrm{action}}C_{\mathrm{action}}
 +
\lambda_{\mathrm{time}}T
$$

推动段只有在 Simulator 中可行时才具有有限代价。不可行段可以设为：

$$
C(i,j,c)=+\infty
$$

如果当前段立即执行，代价为：

$$
C_{\mathrm{commit}}
 =
C(i,j,c)
$$

如果合并下一个 Flow，代价为：

$$
C_{\mathrm{merge}}
 =
C(i,j+1,c)
$$

在考虑一次额外推动的代价后，可以使用：

$$
\mathrm{merge}
\quad\text{if}\quad
C_{\mathrm{merge}}
<
C_{\mathrm{commit}}
+
\lambda_{\mathrm{switch}}
$$

这种形式比单纯比较 Contact 分数更接近最终推动目标。

---

## 5. 物理执行接口

### 5.1 合并 Flow 的目标运动

如果每个 Flow 来自目标位姿序列，可以使用：

$$
\Delta g_{i:j}^{\star}
 =
\left(g_i^\star\right)^{-1}
g_j^\star
$$

如果只有局部 \(SE(2)\) 增量，则进行变换组合：

$$
\Delta g_{i:j}^{\star}
 =
\Delta g_i
\Delta g_{i+1}
\cdots
\Delta g_{j-1}
$$

### 5.2 Action 控制器

一个推动段的 Action 可以由以下信息生成：

$$
a_k
 =
\pi_A
\left(
s_{\tau_{k-1}},
c_k,
\Delta g_{\tau_{k-1}:\tau_k}^{\star}
\right)
$$

其中 \(s_{\tau_{k-1}}\) 包含物体和推动器在该段开始时的状态。

Simulator 执行后得到：

$$
s_{\tau_k}
 =
\operatorname{Sim}
\left(
s_{\tau_{k-1}},
c_k,
a_k
\right)
$$

如果实际状态无法达到段末目标，则当前段被判定为不可行，需要提前结束或重新规划。

### 5.3 推动预算

Action 的时间预算也应随段长度变化：

$$
N_{i:j}
 =
\operatorname{clip}
\left(
N_{\mathrm{base}}
\frac{\|\Delta g_{i:j}^{\star}\|}
{\|\Delta g_{\mathrm{ref}}^{\star}\|},
N_{\min},
N_{\max}
\right)
$$

对于 normal push 后端，推动距离可以根据 Flow 在接触法向上的投影确定：

$$
d_{\mathrm{push}}
 =
\operatorname{clip}
\left(
\left\langle
\Delta p_{i:j}^{\star},
n_c
\right\rangle,
d_{\min},
d_{\max}
\right)
$$

---

## 6. 模型设计

### 6.1 复用当前 Contact 模型

当前模型可以继续预测：

$$
F_t
\rightarrow
\texttt{contact\_score}
$$

在此基础上增加一个合并判断头：

$$
\left(
G,F_{i:j},F_{j+1},c,s_j
\right)
\rightarrow
\texttt{merge\_logit}
$$

一种简单结构是：

$$
\text{Flow Encoder}
\rightarrow
\begin{cases}
\text{Contact Score Head}\\
\text{Merge/Commit Head}
\end{cases}
$$

合并判断头需要使用：

- 当前累积 Flow 的特征
- 下一步 Flow 的特征
- 候选接触点的位置和法向
- 当前接触点的 Contact 分数
- 当前物体和推动器状态
- 目标距离或 BIT* 路径剩余长度

只使用当前单步 Contact 分数无法可靠判断合并效果，因为 Contact 分数没有编码动作持续时间和段级执行风险。

### 6.2 段级代价模型

更适合全局分段的方式是直接学习：

$$
\widehat C(i,j,c)
 =
f_\theta
\left(
G,
F_{i:j},
c,
s_i
\right)
$$

模型可以对多个候选段长度同时评分：

$$
\left[
\widehat C(i,i,c),
\widehat C(i,i+1,c),
\ldots,
\widehat C(i,i+L,c)
\right]
$$

然后使用动态规划选出整体分段。

### 6.3 RNN-T 风格的边界预测

如果未来 Flow 序列已经可见，可以让模型按顺序输出 Contact 事件，并使用 Blank 表示继续累积 Flow。此时模型的对齐路径可以提供候选段边界。

对于当前主线路，二分类的 Merge/Commit 头或段级代价模型更容易接入现有单步 Contact 预测器。RNN-T 适合在需要隐藏 Flow 到 Contact 对齐时进一步验证。

---

## 7. 训练数据和标签

当前的单步 Contact 数据只能提供：

$$
(G,F_t)
\rightarrow
\texttt{contact\_score}_t
$$

它不足以监督合并决策。需要在 Simulator 中生成段级数据。

### 7.1 候选段枚举

对于每个起点 \(i\)，枚举：

$$
L\in\{1,2,\ldots,L_{\max}\}
$$

构造候选段：

$$
F_{i:i+L-1}
$$

对于每个候选 Contact \(c\)，执行一个完整推动并记录：

- 是否完成段末目标
- 最终位姿误差
- 轨迹跟踪误差
- 接触是否保持
- 推动器是否碰撞
- Action 执行时间
- 是否需要额外接触切换

### 7.2 段级代价标签

得到：

$$
C(i,i+L-1,c)
$$

并为每个起点选择参考段：

$$
P^\star
 =
\arg\min_P
\sum_k
\left[
C(\tau_{k-1},\tau_k,c_k)
+
\lambda_{\mathrm{switch}}
\right]
$$

参考边界可以转换为二分类标签：

- 参考段在当前 Flow 结束，标签为 commit
- 参考段还需要继续累积，标签为 merge

### 7.3 推荐数据格式

第一版数据可以保存：

~~~text
geometry_points       # [N, 2]
geometry_normals      # [N, 2]
flow_sequence         # [T, N, 2]
pose_sequence         # [T + 1, 3]
candidate_contacts    # [N, 2] or candidate indices
segment_start         # [K]
segment_end           # [K]
contact_indices       # [K]
action_parameters     # [K, D]
track_error           # [K]
feasible              # [K]
segment_cost          # [K]
~~~

第一阶段可以只预测 merge/commit，但 Simulator 评估仍应保存段级动作和执行结果。

---

## 8. 在线推理流程

在线流程可以写成：

$$
\text{当前状态}
\rightarrow
\text{BIT* 生成 Flow 窗口}
\rightarrow
\text{Contact 候选}
\rightarrow
\text{Merge/Commit 判断}
\rightarrow
\text{段级 Action}
\rightarrow
\text{Simulator}
$$

具体步骤如下：

1. BIT* 从当前状态生成未来若干短 Flow
2. 对当前 Flow 生成 Contact 分数
3. 选取一个或多个候选 Contact
4. 将下一步 Flow 加入候选段
5. 预测合并后的段级可行性或代价
6. 如果合并有利，继续累积
7. 如果合并风险较高，提交当前段
8. 将累积 Flow 合成为目标运动
9. 生成并执行 Action
10. 根据实际 Simulator 状态重新规划

对于多个候选 Contact，可以同时评估：

$$
\widehat C(i,j,c_1),
\widehat C(i,j,c_2),
\ldots,
\widehat C(i,j,c_N)
$$

最后选择段级代价最低且可行的方案。

---

## 9. 不重新训练时的原型方案

当前单步 Contact 模型可以先用于建立一个原型，但需要明确它只能覆盖短 Flow 分布。

第一版原型可以采用：

1. BIT* 预先提供未来 \(2\) 到 \(3\) 个短 Flow
2. 使用现有 Contact 模型选择当前接触点
3. 将相邻 Flow 逐步合并
4. 通过几何约束和固定 Action 控制器检查合并可行性
5. 合并失败时立即提交前一个段

可以使用规则型判断：

$$
\text{merge}
\quad\text{if}\quad
\begin{cases}
\text{当前 Contact 在合并段中仍然可接近}\\
\text{合并目标没有超过动作上限}\\
\text{合并段的预测风险低于阈值}\\
\text{合并后仍有足够的跟踪进度}
\end{cases}
$$

这个原型主要验证流程设计。合并后的 Flow 可能超出当前模型训练分布，因此结果不能直接视为模型已经学会了自适应合并。

---

## 10. 多尺度训练方案

如果希望模型直接处理更长的合并 Flow，需要在训练数据中加入多种 Flow 尺度：

$$
\|F\|
\in
\{h_1,h_2,\ldots,h_m\}
$$

对于每个尺度，都需要重新计算段级 Contact 标签和执行代价。短 Flow 有效的 Contact，在更长 Flow 上可能因为滑动、碰撞或几何变化而失效。

训练数据可以覆盖：

- 一个短 Flow
- 两个短 Flow 的合并
- 三个短 Flow 的合并
- 接近目标时的细粒度 Flow
- 远离目标时的较大 Flow

推理时根据当前状态选择：

$$
h_t
 =
\operatorname{clip}
\left(
\alpha e_t,
h_{\min},
h_{\max}
\right)
$$

并要求：

$$
h_t
\leq
h_{\mathrm{train}}
$$

直到模型通过多尺度数据获得更大的有效支持范围。

---

## 11. 评估方案

### 11.1 任务级指标

- 最终推动成功率
- 最终平移误差
- 最终旋转误差
- 轨迹跟踪误差
- Simulator 中的碰撞率

### 11.2 分段指标

- 平均推动段长度
- 每条任务的 Action 次数
- Contact 切换次数
- 合并成功率
- 错误合并率
- 不必要提交率
- 段边界误差

### 11.3 效率指标

- BIT* 重新规划次数
- Contact 模型调用次数
- 总执行时间
- 推动器 transit 时间
- Action 控制步数

推荐对照如下：

1. 每个 Flow 立即执行一次推动
2. 固定每两个 Flow 合并一次
3. 基于规则的 Merge/Commit
4. 学习得到的 Merge/Commit 头
5. 段级代价模型加动态规划

---

## 12. 主要风险

### 后续 Flow 不可见

如果 BIT* 每次只返回当前 Flow，并且推动后才重新规划，模型没有信息判断是否应当合并。需要让规划器提供至少一个后续 Flow，或者在执行前进行 shadow planning。

### 大 Flow 超出训练分布

当前训练数据的边界位移主要集中在短步范围。直接增大 flow_step 会造成输入分布偏移，需要多尺度数据或采用连续短步并保持 Contact 的方案。

### 几何可行不等于动作可行

两个 Flow 的几何合并可能没有碰撞，但实际推动过程中可能发生滑动、接触丢失或推动器不可达。最终合并决策需要使用 Action rollout 或 Simulator 代价。

### 目标距离不能单独决定步长

远离目标时可以使用较大步长，但狭窄通道、急转弯和高旋转误差仍然需要短步。步长应同时受剩余路径长度、局部安全裕度、模型训练范围和执行置信度约束。

### 单步 Contact 分数缺少持续时间信息

当前 contact_score 说明接触点对某个短 Flow 的有利程度。它没有直接说明该点能否持续推动多个 Flow，因此需要增加段级标签或可行性预测头。

---

## 13. 实现计划

### 第一阶段

- 保持当前单步 Contact 模型
- 让 BIT* 返回未来 \(2\) 到 \(3\) 个 Flow
- 实现规则型 Merge/Commit
- 让 Action 控制器执行合并段
- 在 Simulator 中记录段级结果

### 第二阶段

- 使用 Simulator 标签训练 Merge/Commit 头
- 输入当前 Flow、下一步 Flow、候选 Contact 和状态特征
- 比较二分类头和段级代价回归
- 评估合并错误和不必要提交

### 第三阶段

- 训练多尺度 Contact 和段级代价模型
- 使用动态规划选择完整 Flow 序列的分段
- 根据模型置信度和路径安全裕度动态调整局部步长
- 在 PushT 上进行闭环对照实验

---

## 14. 当前推荐结论

Adaptive Flow 可以在当前主线路上实现。第一版应将问题拆成两个层次：

$$
\text{BIT*}
\rightarrow
\text{短 Flow 窗口}
\rightarrow
\text{Contact}
\rightarrow
\text{Merge/Commit}
\rightarrow
\text{段级 Action}
\rightarrow
\text{Simulator}
$$

当前单步 Contact 预测器负责选择候选接触点，新增的 Merge/Commit 模块负责判断推动段边界，Action 控制器负责将合并后的目标运动转成实际推动。这样可以先验证减少推动次数和重新规划次数是否带来收益，再逐步扩展到多尺度 Flow 的直接预测。
