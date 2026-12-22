# Flow → Contact 训练

当前训练入口是 `train_flow_contact.py`。它使用 `training/` 中的七字段数据、几何级划分和最终几何感知模型。数据读取器位于 `flow_contact_dataset.py`，模型位于 `models/flow_contact_model_final.py`。

## 数据布局

```text
training/
  manifest.json
  queries.jsonl
  assets/<geometry>.npz
  samples/<geometry>/sample_*.npz
  geometry_split_60.json
```

样本文件包含以下字段：

```text
points_local    [400, 2] float32
normals_local   [400, 2] float32
flow_ref        [400, 2] float32
candidate_mask  [400]    bool
contact_score   [400]    float32
```

静态几何资产包含：

```text
geometry_points    [400, 2] float32
ring_offset        [K + 1] int64
moment_per_mass    [1]     float32
```

`ring_offset` 在组批时向右填充到批内最大的环数。`candidate_mask` 屏蔽候选填充行。

## 几何划分

60 种形状的划分保存在 `training/geometry_split_60.json`。当前划分为 42 个训练形状、9 个验证形状和 9 个测试形状。训练时显式传入该文件：

```bash
.venv-pusht/bin/python train_flow_contact.py \
  --data-dir training \
  --split-file training/geometry_split_60.json \
  --output-dir runs/flow-contact-final/cross-geometry-seed0 \
  --device cuda \
  --amp \
  --epochs 200 \
  --batch-size 16
```

当前仓库中的 `training/manifest.json` 仍是已生成的部分数据。全部形状生成并注册后，再使用完整的 60 形状清单进行训练。

## 多 GPU 训练

`--batch-size` 表示每张 GPU 的 batch size：

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun \
  --standalone \
  --nproc_per_node=4 \
  train_flow_contact.py \
  --data-dir training \
  --split-file training/geometry_split_60.json \
  --output-dir runs/flow-contact-final/gpu4567 \
  --device cuda \
  --amp \
  --epochs 200 \
  --batch-size 8 \
  --num-workers 2
```

训练至少需要 `numpy` 和 `torch`。运行环境依赖见 `requirements-pusht.txt`，远程 GPU 环境应安装与驱动匹配的 CUDA 版 PyTorch。

## 输出

训练目录通常包含：

```text
best.pt
history.json
test_metrics.json
args.json
model_config.json
```

`best.pt` 保存模型参数、优化器状态、最佳 epoch、模型配置和训练参数。

## 评估已有 checkpoint

```bash
.venv-pusht/bin/python train_flow_contact.py \
  --data-dir training \
  --split-file training/geometry_split_60.json \
  --output-dir runs/flow-contact-eval \
  --checkpoint runs/flow-contact-final-gpu4567/best.pt \
  --device cuda \
  --batch-size 64
```

评估结果包括分数误差、排序相关性、Top-k 重合率、选中点真实分数和 Top-1 regret。

## 冒烟测试

```bash
.venv-pusht/bin/python train_flow_contact.py \
  --data-dir training \
  --split-file training/geometry_split_60.json \
  --output-dir /tmp/flow-contact-smoke \
  --epochs 1 \
  --batch-size 4 \
  --device cpu \
  --num-workers 0
```
