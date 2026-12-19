# 第七步：多形状数据与训练评测 Gym

日期：2026-12-11。对应 [阶段目标](flow-contact-5.3-goals.md) 第七步；交付使用入口为 [PUSHANY_README.md](../../PUSHANY_README.md)。

## 字体、几何与划分

使用随包附带的 DejaVu Sans Bold 矢量字形，通过 fontTools 读取轮廓并自适应细分二次／三次曲线。每个曲线片段按归一化后的 0.15 px 误差预算离散，再以 0.075 px 版本检查面积与边界误差。完整多边形、孔洞、字体哈希和源 glyph 身份均保存。

52 个符号的结果为：50 个可用连通刚体；原生 i/j 是两个分离分量，明确排除，不删除圆点或添加不可见连接。首个正式响应版本为 **26 个大写字母**；24 个连通小写字母只保存几何，后续扩量不冒充已经采过。

当前 PR 的正式数据进一步加入 **五角星、非对称箭头、C 形、带孔圆环**，合计 30 个形状；这些不是仅供演示的图片，四种形状均有完整 256 点真实响应和查询标签。原 step 5/6 稀疏试采保留，后三种形状在新响应库中续采各 240 点，圆环复用已完成响应。详细数据清单见 [数据说明](flow-contact-pushany-data.md)。

按真实材料多边形进行近重复检查，先比较孔洞数与面积，再搜索直角旋转、主轴对齐及镜像；要求材料对称差不超过 2%、边界 Hausdorff 距离不超过 0.015L。所有命中的近重复按连通分组归在一起。匹配对、变换和数值都保留在 `catalog.json`；这是明确的有限变换搜索，不声称证明了任意复杂轮廓不存在其它等价变换。

划分在采集前完成，固定 seed=20261211，按有孔／无孔组分层。首批为 **train 16、validation 5、test 5**；同一形状全部响应、普通查询和校准查询留在同一 split。当前目录发现的小写 b/d/p/q、n/u 等近重复已分组，未将它们当成彼此独立的训练与测试样本。

冻结的大写划分：train=`B D E G H I J K N O P Q S T V Y`；validation=`A C F M X`；test=`L R U W Z`。普通查询分别为 2,048／640／640 条。

新增四种几何先与全部 50 个连通字形及彼此检查材料区域近重复，再加入 train。本次没有命中近重复；字母原有分组与 split 保持原值。因此混合版为 **train 20、validation 5、test 5**，普通查询为 2,560／640／640 条；`geometric-plan.json` 保存检查和分组记录。

## 采集与标签流水线

入口：[pushany_alphabet.py](../../pushany_alphabet.py)。

```bash
pushany-alphabet catalog --output runs/pushany-alphabet-v1
pushany-alphabet pilot   --output runs/pushany-alphabet-v1 --workers 4
pushany-alphabet collect --output runs/pushany-alphabet-v1 --workers 4
pushany-alphabet labels  --output runs/pushany-alphabet-v1 --workers 4
pushany-alphabet release --output runs/pushany-alphabet-v1
```

`all` 按以上顺序执行。pilot 覆盖已约定的 I/L/T/U/C/E/V/S/O/B，每字母 16 个候选。随后补齐 26×256=6,656 条候选响应，保留已有 pilot 条目；每个形状另有 hold 和三条重复／平移／旋转 QC，不重复采同一已提交候选。

每形状生成 128 个普通查询与 8 个独立校准查询，共 3,328＋208 个查询。固定推距、控制、物理、失败规则和标签语义沿用第五、六步；所有已采失败照实保存，未提供给模型的未知响应不填成负例。

`release.json` 使用相对路径连接资产、查询、训练数组和质量报告；同时记录 geometry/sampling hash、split、形状组、查询数、响应状态计数和严格等变检查结果。字体许可随包附带。

## 两个 Gym 接口

安装包名为 `pushany-contact-gym`；`import pushany` 注册：

- `PushAnyContact-v0`：三组 `[256,2]` 输入，`Discrete(256)` 动作。一次动作真实执行固定法向短推，reward 为本次轨迹最大覆盖率，同时报告初态、终态、峰值时刻、改善量和状态。一个动作后 episode 结束。
- `PushAnyRaw-v0`：已有低层 `PushAnyContactEnv`，工具目标圆心 `[x,y]` 动作；用于手动控制或自定义控制器，其 reward 是当前覆盖率。不能与上面的接触索引任务混用。

选择动作前的 observation 不含 contact_score、教师最优点或类别 ID。`ContactDataset` 提供独立监督样本接口，并可以通过 `geometry()` 显式读取完整孔洞信息。

任务环境使用数据卡中的初态和固定原语重新执行候选，不用查询标签伪造物理奖励。数据搬移后不访问原开发机器的绝对路径。

## 训练与评测交付

[训练示例](../../examples/pushany_train.py) 使用轻量逐点网络和全局池化，以 mask 回归覆盖率，只在 train 更新权重、validation 观察训练。它用于展示接入，不是完成了第八步的模型研究。

[评测接口](../../pushany/evaluate.py) 支持返回 256 分数的任意策略，提供随机、几何和离线教师基线；支持复用响应的离线评测及重新执行候选的物理评测。按形状汇总后报告覆盖率峰值、终态、改善量、教师差距和无效选择率。校准集不进入普通训练或模型选择。

分数均值是在有效选择上的条件均值，必须和无效选择率一起阅读。教师差距只对有标签的候选集定义；不把有限库参照称为连续动作空间最优。

交付方式为 **Git 分支及 PR**。代码、解释文档、示例和 `data/pushany/mixed-v1/` 的紧凑训练／评测数据一起提交；克隆后执行 `pip install .` 即可运行。原始物理轨迹保留在采集机器 `runs/` 的响应库中，PR 包含运行监督训练和真实 Gym 评测所需的全部资产、查询、标签、校准与质量报告；逐文件哈希见 `release.json`。

## 正式产物与验收

正式混合数据位于 `data/pushany/mixed-v1/`；字母原始轨迹位于 `runs/pushany-alphabet-v1/banks/`，补齐的几何响应位于 `runs/pushany-geometric-v1/banks/`。后两者是本机原始采集记录，不是克隆后运行的前置依赖。

字母版完整生成 6,656 条候选响应、26 条 hold、78 条 QC，合计 6,760 次物理执行；普通查询 3,328 个、独立校准 208 个，有效分数 851,968 个。加入四种几何后的混合版为 **7,680 条候选响应、30 条 hold、90 条 QC、3,840 个普通查询、240 个校准查询、983,040 个普通有效分数**。历史稀疏试采被复用，不在执行数量中重复累计。

字母版已通过全仓库 163 项测试；独立 Python 3.12 环境安装与 `pip check` 通过，该环境未安装 PyTorch 或 `gym-pusht`。独立抽查 1,040 个峰值位姿的带孔材料面积，最大误差约 1.67e-15；26 个字母共 52 次真实物理对照及 RGB 渲染通过，reward 与 float32 训练分数的最大误差约 2.86e-8。混合版的最终审计、真实物理抽查和测试报告随 PR 保存于 `data/pushany/validation/`。

已用混合版完整 train／validation 数据运行一轮训练示例：masked MSE 为 0.02693／0.01471，产出 checkpoint 并跑通模型评测。全仓库 **165 项测试通过**；30 个形状共 **60 次真实执行与渲染抽查通过**，reward 与 float32 分数最大差约 **2.92e-8**；独立复算 1,200 个峰值的面积误差不超过 **1.67e-15**。这是接入验收，不作为调参后模型结论。

同一冻结 test 的 640 个查询，先形状内平均再宏平均，首次基线结果如下；随机 seed=0，完整逐查询报告随 PR 保存。新增训练几何不改变这些测试查询和基线。峰值含初态，不能把这些数值视为实际停止成功率。

| 方法 | 峰值覆盖率 | 推完终态 | 峰值改善量 | 与有限库最优差距 | 无效选择率 | 接触失败率 |
|---|---:|---:|---:|---:|---:|---:|
| 随机 | 0.861320 | 0.678969 | 0.029391 | 0.093823 | 0 | 0.035938 |
| 几何 | 0.910748 | 0.840925 | 0.078820 | 0.044394 | 0 | 0.045313 |
| 离线教师 | 0.955142 | 0.833187 | 0.123214 | 0 | 0 | 0.001563 |

生成混合数据的命令（使用新输出目录，不覆盖已有正式版本）：

```bash
python Project/probes/pushany_mixed_data.py all --alphabet runs/pushany-alphabet-v1 \
  --work runs/pushany-geometric-rebuild --output runs/pushany-mixed-rebuild --workers 4
```

## 已知质量边界

直边与曲线字形使用同一原语。一些曲线候选会出现多点初触或命中相邻边段，保留为 `initial_multi_contact`／`contact_mismatch`，不能删除后再宣称全点成功。

具体为 C/G/O/Q/S/U 的严格旋转重放在初触事件和子像素状态上有差异，`quality/` 中逐项保留失败结果。当前发布的是**公共静止初态、固定物体姿态**的数据与 Gym；不能未经验证就把旋转后的动作标签当成严格等变增广。近重复形状仍保守分组，避免将旋转／镜像近似复制品拆到不同 split。

在线停止、制动后覆盖率、长程多次推动和孔内推动均没有被这个单次接触选择任务验证，继续作为独立后续工作。
