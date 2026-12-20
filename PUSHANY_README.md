# PushAny Contact Gym

一个可安装、可复现的二维刚体接触选择基准：输入当前形状的 256 个合法候选点、法向和短 flow，输出接触点分数；在统一 Pymunk 物理规则下评测选择效果。

仓库内提供 **30 个完整采集形状**：26 个大写字母，以及五角星、非对称箭头、C 形和带孔圆环。每形状都有 256 个外部候选的真实短推、128 个普通查询及 8 个独立校准查询。52 个大小写符号均保留在字母目录；小写暂不采响应，原生 i/j 的分离圆点明确排除，未删除、连接或填孔。逐形状清单与复现说明见 [数据说明](archive/pushany/flow-contact-pushany-data.md)。

解析几何 v4 试点提供独立的 Gym 入口、点作用采集和变长候选训练。见 [v4 使用和复现说明](Project/flow-contact-pushany-analytic.md)。下面的命令继续使用 `mixed-v1` 发布数据。

## 克隆仓库后快速开始

代码、使用文档和紧凑训练／评测数据通过 Git / PR 一起维护。克隆后进入仓库根目录，无需下载额外交付包或重采原始响应：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
pushany-verify --data data/pushany/mixed-v1
python examples/pushany_smoke.py --data data/pushany/mixed-v1 --output runs/pushany-smoke.json
pushany-evaluate --data data/pushany/mixed-v1 --split test --policy geometry --output runs/geometry.json
```

`pushany_smoke.py` 对每个正式形状真实执行两次，检查 Gym 接口、输入、渲染和 reward 与存档标签的一致性。无需 GUI 或 PyTorch。

## 安装

已验收平台：Linux，Python 3.12；支持的 Python 范围为 3.10–3.12。批量采集目前使用 POSIX 文件锁。无需 GPU、RHP 模型或 `gym-pusht`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

核心依赖与生成数据时一致，见 `pyproject.toml`；字体随代码提供，并附原字体许可。学习示例另外需要 PyTorch：执行 `python -m pip install '.[train]'`，或自行安装 CPU 版 PyTorch。

正式数据目录为 `data/pushany/mixed-v1/`，直接包含 `release.json`、`catalog.json`、`assets/`、`datasets/` 和 `fonts/`。可以整体复制到任意路径；所有运行时索引均使用相对路径。历史采集的绝对路径只作为来源记录保存，不在加载时访问。下文的 `./pushany-data` 均可替换为此目录。

收包后可运行 `pushany-verify --data ./pushany-data`，校验所有文件、划分、mask、校准目标与抽样峰值面积；无需启动模拟器。

## 读取监督数据

```python
from pushany import ContactDataset

train = ContactDataset("./pushany-data", split="train")
sample = train[0]
print(sample["points_local"].shape)   # (256, 2)
print(sample["normals_local"].shape)  # (256, 2)
print(sample["flow_ref"].shape)       # (256, 2)
print(sample["contact_score"].shape)  # (256,)
print(sample["label_mask"].shape)     # (256,)
```

数据集兼容 PyTorch `DataLoader`，核心加载器本身不导入 PyTorch。点与 flow 已除以 L；法向为单位外法向。训练时必须用 `label_mask` 屏蔽数值无效标签。存档中的无效分数为 NaN，样本加载时填 0 仅作为占位，不代表负例。

`dataset.observation(i)` 只返回点、法向和 flow，不返回标签、教师最优点或字母类别。`dataset.geometry(i)` 另行提供完整轮廓／孔洞／质量属性，供明确需要完整几何的模型使用；这种扩展输入应在实验中单独说明。

## Gymnasium：选择接触点并真实执行

```python
import gymnasium as gym
import numpy as np
import pushany  # 注册环境

env = gym.make("PushAnyContact-v0", data_root="./pushany-data", split="test")
obs, info = env.reset(seed=0)
scores = -(obs["flow_ref"] * obs["normals_local"]).sum(axis=1)
obs, reward, terminated, truncated, info = env.step(int(np.argmax(scores)))
print(reward, info["coverage_max"], info["coverage_end"], info["status"])
env.close()
```

这是**单次接触选择任务**：`Discrete(256)` 的一个动作执行一条完整短推，随后 `terminated=True`。每条真实执行都新建静止初态，执行规则与教师响应一致；不把多次动作接成未定义的长程推送任务。

`reward=coverage_max` 为实际推程最大目标覆盖率，同时返回终态、初态、改善量、峰值子步／时间和接触状态。数值失败返回 reward=0 并显式标记。选择动作前的 observation 不含标签；动作后的 reward 是本次真实执行结果。`render_mode="rgb_array"` 支持查看目标和实际物体。

低层工具圆心控制环境保持独立：

```python
raw = gym.make("PushAnyRaw-v0", shape_asset="./pushany-data/assets/upper-B")
obs, info = raw.reset(seed=0)
obs, reward, terminated, truncated, info = raw.step([150.0, 200.0])
raw.close()
```

低层 action 为工具圆心世界坐标，不是接触点索引；其 reward 为当前覆盖率，不是整条短推峰值。训练评测接触模型时请使用上面的 `PushAnyContact-v0`。

## 统一评测

```bash
pushany-evaluate --data ./pushany-data --split test --policy random --output random.json
pushany-evaluate --data ./pushany-data --split test --policy geometry --output geometry.json
pushany-evaluate --data ./pushany-data --split test --policy oracle --output oracle.json
# 真实物理执行抽查，先限定数量：
pushany-evaluate --data ./pushany-data --split test --policy geometry --mode physics --limit 10
```

也可以调用 Python API，传入 `policy(obs) -> finite_scores[256]`：

```python
from pushany import ContactDataset
from pushany.evaluate import evaluate

report = evaluate(ContactDataset("./pushany-data", "test"), policy)
print(report["shape_macro"])
```

默认离线评测使用已采响应；`mode="physics"` 重新真实执行选中的候选。指标先在每个形状内汇总，再对形状取平均，避免多查询数造成权重偏差：过程覆盖率、终态覆盖率、改善量、与有效候选教师的差距、无效选择率及已测接触失败率。未知候选不记作已知的接触失败。无效选择率必须和条件有效均值一起报告，不得隐藏失败。oracle 只作离线上界，不是可部署策略。

## 最小训练示例

仓库中的 `examples/pushany_train.py` 提供一个小型逐点网络，使用 mask 回归分数，只用 train 更新参数和 validation 观察训练：

```bash
python examples/pushany_train.py --data ./pushany-data --output ./contact-model --epochs 20
python examples/pushany_evaluate_model.py --data ./pushany-data \
  --checkpoint ./contact-model/model.pt --output ./contact-model/test.json
```

示例用于演示完整接入，不承诺超过几何基线。字形、参数调节和模型选择不得使用冻结 test 标签。代码中独立校准查询不会进入普通训练加载器。

## 自定义图形与重建数据

```bash
pushany-import --input shape.svg --output my-shape
pushany-collect --asset my-shape --output my-bank
pushany-labels --bank my-bank --output my-labels --split train

# 重建全字母数据：先几何与划分，再代表字母试采、全量采集和标签。
pushany-alphabet all --output ./rebuilt-alphabet --workers 4
# 将五角星、箭头、C 形和圆环完整采集并加入冻结的字母划分：
python Project/probes/pushany_mixed_data.py all --alphabet ./rebuilt-alphabet \
  --work ./rebuilt-geometric --output ./rebuilt-mixed --workers 4
```

PNG/JPEG/SVG 走同一导入流程。精确 JSON 可用 `flow_contact_pushany_geometry.asset_from_vertex_json` 与 `save_shape_asset`；不默默合并多个独立物体。自定义数据需编写自己的 shape group 与 split；不要把几何等价或近重复的形状放入不同划分。

`pushany-alphabet` 的 `catalog / pilot / collect / labels / release` 可分阶段运行；已完成响应和完整标签按哈希检查后复用。重新采集要求相同的物理、几何、源码及依赖版本；读取已经完成的交付数据不要求原机器路径存在。

## 数据卡与边界

- 正式响应为 30×256=7,680 条，另有 30 条 hold 和 90 条 QC，物理执行共 7,800 次；普通查询共 3,840 个，独立校准 240 个，普通有效分数 983,040 个。
- 字母冻结划分：train=`B D E G H I J K N O P Q S T V Y`；validation=`A C F M X`；test=`L R U W Z`。四个非字母形状均加入 train，合计 20／5／5 个形状、2,560／640／640 个普通查询；几何近重复检查先于新增数据的划分和查询生成。
- 统一面积质心原点、包围盒对角线 L≈169.706 px，半径 15 px 的圆形推动器。
- 每个区域的合法候选数为 256；完整边界默认另采 512 点。当前仅启用外部区域，孔洞几何保留。
- 均匀质量 m=1，惯量按完整材料区域确定；无墙、零接触摩擦，Pymunk `damping=0` 是当前速度清除规则，不是无阻尼。
- 每候选从公共静止状态出发；最多接近 60 个 0.01 s 子步；初触后固定初始内法向、20 px 工具目标位移、90 子步。
- 标签为完整带孔多边形的面积交覆盖率，不是 IoU；峰值包含 t=0 和全部执行子步。
- 字母先按实际几何分组，再分 train/validation/test。组内旋转／镜像近重复不跨划分；相似判据和匹配记录均在 `catalog.json`。
- 完整采集不表示所有点接触都成功；字母数据有 202 条 `contact_mismatch`、205 条 `initial_multi_contact`；完整状态计数见 `release.json`。普通失败保留并按其执行窗口评分，数值失败以 mask 排除。查询的实测响应邻域来源单独记录。
- C/G/O/Q/S/U 的严格旋转重放检查出现初触日志／状态差异，`quality/` 保留逐形状原始质检，`release.json` 标明 `strict_equivariance_passed`。首版训练与 Gym 评测采用同一固定物体初态，不把旋转后的动作标签当作已经验证的等变增广；近重复分组仍保守地合并旋转／镜像形状，以减少划分泄漏。
- 模型的轮廓泛化、连续闭环、孔内动作以及真实制动／退离效果仍需单独实验，不能从离线峰值直接推断。
