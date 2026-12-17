# Flow → Contact / PushAny

本仓库研究二维刚体推动中的接触选择。当前主线使用固定接触原语和逐点接触分数，执行器负责接近、法向短推、停止检查和重新观测。

## PushAny 多形状数据与 Gym

仓库包含 30 个完整采集形状，以及对应的响应库、短 flow 查询、覆盖率标签和 Gym 接口。正式数据位于 `data/pushany/mixed-v1/`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .

pushany-verify --data data/pushany/mixed-v1
python examples/pushany_smoke.py \
  --data data/pushany/mixed-v1 \
  --output runs/pushany-smoke.json
pushany-evaluate --data data/pushany/mixed-v1 \
  --split test --policy geometry --output runs/geometry.json
```

`PushAnyContact-v0` 接收 `points_local`、`normals_local` 和 `flow_ref`，动作是 256 个候选接触点中的一个。一次动作执行一条固定法向短推，reward 是执行过程中的最大覆盖率。

训练示例使用 `examples/pushany_train.py`，模型研究仍需在冻结的 validation/test 协议上进行。

```bash
python -m pip install '.[train]'
python examples/pushany_train.py \
  --data data/pushany/mixed-v1 \
  --output runs/contact-model \
  --epochs 20
python examples/pushany_evaluate_model.py \
  --data data/pushany/mixed-v1 \
  --checkpoint runs/contact-model/model.pt \
  --output runs/contact-model/test.json
```

自定义图形可以通过统一的导入、采集和标签命令接入。

```bash
pushany-import --input examples/pushany_inputs/ring.svg --output runs/ring
pushany-collect --asset runs/ring --output runs/ring-bank
pushany-labels --bank runs/ring-bank --output runs/ring-labels --split train
```

## PushT T 形固定响应库

固定 T 响应库用于局部单步实验和历史闭环结果。当前推荐使用多推距检索后端。

```bash
python pusht_web.py \
  --backend lookup-multiscale \
  --port 8874 \
  --seed 0

python pusht_headless.py \
  --backend lookup-multiscale \
  --seed 0 \
  --replans 3
```

浏览器中按 `P` 预览一次参考 flow，按 `E` 执行一次推动，按 `A` 连续重规划，按 `R` 重置，按 `S` 保存轨迹。`lookup-multiscale` 联合检索 64 个接触位置、2/5/10/20 px 推距和 hold，并在物理子步中检查首次到达和停止后的稳定性。

固定 20 px 的 `lookup` 后端保留作历史对照。历史实验资产保留在 data/flow_contact/ 和 runs/，当前主线进度见 [5.3 目标总览](Project/flow-contact-5.3-goals.md)。

## Flow → Contact 模型可视化

T 形模型使用 `train_contact.py` 在 3000 条训练样本上训练。可视化入口读取 `outputs/flow_contact/best.pt`，显示逐点接触分数热区。

```bash
python pusht_flow_contact_viz.py \
  --checkpoint outputs/flow_contact/best.pt \
  --flow-planner generator
```

`--flow-planner generator` 使用数据生成器约定的 BIT* 短 flow。需要使用旧式 body 原点规划时可以选择 `--flow-planner bitstar`。两者都只生成参考 flow，接触选择和执行由当前模型或固定后端完成。

## Feedback 物理基线

`feedback_pusht_baseline.py` 是 PushT 的物理控制基线。它使用 Family-of-Modes MPC 评估候选接触并执行短步目标。它用于控制和物理可行性对照，不作为当前 PushAny 模型入口。

```bash
python feedback_pusht_baseline.py \
  --episodes 1 \
  --seed 0 \
  --max-steps 200 \
  --max-replans 30 \
  --steps-per-flow 40
```

## 依赖与文档

- `pyproject.toml` 定义 PushAny Gym 的可安装包和命令。
- `PUSHANY_README.md` 记录数据加载、Gym、评测和重建流程。
- `TRAINING.md` 记录 T 形 Flow → Contact 模型训练。
- `REMOTE_TRAINING.md` 记录远程训练环境和 checkpoint 评估。
- `Project/flow-contact-5.3-goals.md` 记录 PushAny 阶段进度。

可选 BIT* flow planner 需要 Open3D 和本仓库附带的 planner 源码。它只负责生成物体短 flow，不提供接触点、方向或推距预测。
