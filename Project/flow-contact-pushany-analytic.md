# PushAny 解析几何试点与大写 O 的 Gym 回放

2026-12-17 的 v4 试点使用独立目录 `runs/pushany-analytic-v4/`。已发布的 [mixed-v1 数据](../data/pushany/mixed-v1/release.json) 和旧 Gym 入口仍可使用。v4 试点的完整资产库、评分数据和模型权重由下文命令在本地生成。

可直接查看 [a、b、Q、V 三轮实推视频](assets/pushany-analytic-v4/abQV-gym.mp4)、[12 次推动终态](assets/pushany-analytic-v4/overview.png) 和 [新版 O 接触特写](assets/pushany-analytic-v4/upper-o-analytic-gym.mp4)。a、b、Q、V 的三轮分别展示近似平移、顺时针和逆时针旋转，每次重置到同一物体位姿。对照视频手动选择候选，使用半径 15 px 的圆盘和 40 px 的推杆目标行程。附图中的转角以逆时针为正。

## 如何区分三个带孔形状

| 形状 | 来源 | 保留的几何 |
| --- | --- | --- |
| 早期[四形状回放](assets/pushany-report-v1/07-four-shape-replay.mp4)中的 `ring` | [ring.svg](../data/pushany/mixed-v1/assets/geo-ring/ring.svg)，与发布的 `geo-ring` 几何哈希相同 | 方形外框，内孔有两段直线和两段三次 Bézier |
| 字母 `upper-O` | [DejaVu Sans Bold](../data/pushany/mixed-v1/fonts/DejaVuSans-Bold.ttf) 的大写 O | 外圈和内孔各 8 段二次 Bézier，拼接处光滑，0 个角点 |
| 回归样例 `analytic-circular-ring` | [解析圆环 JSON](../examples/pushany_shapes/analytic-circular-ring.json) | 两个同心圆 |

当时的 [52 字形预览](../archive/pushany/flow-contact-pushany-shape-design.md) 用灰度栅格检查连通性和孔数。[预览元数据](assets/pushany-letter-shapes-preview.json)、[旧 O](../data/pushany/mixed-v1/assets/upper-O/asset.json) 和新版 O 指向 SHA-256 为 `ffb048a8bb648885d09c12a5dc782044a744f0195532bbf0542af0b4965d9588` 的同一份字体。两次生成均直接读取字体轮廓。

## 两次单独录制的 Gym 推动

[旧导入器](../pushany_alphabet.py) 使用 0.15 px 容差细分字形，保存多边形。[新导入器](../pushany/analytic_import.py) 保留字体绘制命令中的控制点。[几何模块](../pushany/analytic_geometry.py) 从曲线采样位置和法向，另行构造保孔的 Pymunk 碰撞网格。原始坐标和局部坐标保存的是同一批曲线，统计段数时只计一次。

| 回放 | 外圈和内孔碰撞边数 | 候选编号 | 首碰时刻 | 质心位移 |
| --- | --- | --- | --- | --- |
| `PushAnyContact-v0` | 96 和 64 | 128 | 0.43 s | 14.1736 px |
| `PushAnyAnalyticAction-v0` | 128 和 128 | 122 | 0.44 s | 14.2509 px |

两版都由半径 15 px 的圆盘从右侧接近。旧版从训练集选择 `upper-O` 的首个查询，新版指定目标位姿 `(236, 256, 0)`。候选定义和目标不同，不能直接比较奖励。新版全边界 256 个候选中，外部推杆能到达外圈 164 个点，封闭孔内的 92 个点只参与本例的理想点作用评分。演示手动指定候选，模型选点的结果单独记录。

原始两次 O 回放录制于本地实验目录。复核时直接从 TTF 重建的几何和采样哈希分别匹配各自回放，重放新版得到的逐步状态与本地存档在绝对误差 1e-10 内一致。下方给出新版 Gym 动作的复现代码。

## 从字体重建并执行一次动作

在仓库根目录使用安装了本项目和依赖的 Python 环境。训练和模型回放另需 `train` 可选依赖。以下命令使用空的输出目录。

```bash
python -m pushany.analytic_cli import data/pushany/mixed-v1/fonts/DejaVuSans-Bold.ttf runs/replay-o --character O
python -m pushany.analytic_cli verify runs/replay-o
```

```python
import gymnasium as gym
import pushany

env = gym.make("PushAnyAnalyticAction-v0", shape_asset="runs/replay-o",
               goal_pose=(236., 256., 0.))
try:
    obs, _ = env.reset(seed=0)
    assert obs["action_mask"][122]
    _, reward, terminated, truncated, info = env.step(122)
    assert terminated and not truncated and info["contact_success"]
    print(info["status"], reward)
finally:
    env.close()
```

检查 `source_geometry.json` 的 `source.rings` 可看到两组原始控制点。每段有起点、控制点和终点。局部曲线的单位切向为 `(tx, ty)` 时，材料外法向为 `(ty, -tx)`。物理首碰仍取决于网格和时间步。将网格误差参数从 0.05 px 收紧到 0.02 px 并将角度上限从 8° 改为 5° 后，O 的候选哈希保持一致，本次推动首碰法向与解析法向的夹角从 4.31° 降到 0.15°。

### 重录四个字母的对照演示

在同一个 Python 环境安装 Pillow，并将支持 libx264 的 FFmpeg 加入 PATH。

```bash
python -m pip install Pillow
python -m examples.render_pushany_analytic_demo runs/replay-abQV
```

脚本从随仓库提供的字体重新生成四个资产，执行 12 次独立动作，并保存轨迹、终态图和四格回放。可与[本次动作编号及终态记录](assets/pushany-analytic-v4/abQV-summary.json)核对。用 `--cjk-font /path/to/chinese-font.ttf` 可生成中文字幕。用 `--stills-only` 可跳过视频编码。

## 重建试点数据与模型

```bash
python -m pushany.analytic_cli library runs/replay-v4
python -m pushany.analytic_cli collect runs/replay-v4 runs/replay-v4/point-data --queries 16 --seed 20261217 --force 80 --dt 0.01 --steps 50
python examples/train_analytic_contact.py --catalog runs/replay-v4/point-data/catalog.json --output runs/replay-v4/point-model --epochs 80 --batch-size 32 --seed 20261217
python examples/pushany_analytic_qc.py runs/replay-v4 runs/replay-v4/pilot-qc --model runs/replay-v4/point-model/model.pt
```

共构建 60 个资产，包括已发布的 30 个形状、24 个连通小写字形和 6 个回归样例。原生 i、j 的圆点与主体分离，保留排除记录。采集仅覆盖已发布的 30 个形状，沿用 20 / 5 / 5 的训练、验证和测试划分。每形状 16 个单步目标，共 8,683 条理想点作用轨迹和 138,928 个候选评分。训练用的点作用会随刚体更新施力点和方向，[Gym 动作](../pushany/analytic_env.py) 另用圆盘推杆检查可达性和实际接触。

本地 `point-model/summary.json` 记录了 80 轮训练后的测试结果。80 个查询的有效标签均方误差为 0.00422，选中点的评分平均比最佳点低 0.0702。`pilot-qc/report.json` 的 `model_to_gym` 另有 O 和 U 各两次模型选点后执行的圆盘推动，四次均成功接触。O 属于训练集，U 属于测试集。这四次用于验证接口，不能估计整体成功率。
