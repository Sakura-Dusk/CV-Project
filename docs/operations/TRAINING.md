# Flow → Contact 训练

当前训练入口是 `train_flow_contact.py`。它使用 `training/` 中的七字段数据、几何级划分和最终几何感知模型。数据读取器位于 `flow_contact_dataset.py`，模型位于 `models/flow_contact_model_final.py`。

## 数据布局

```text
training/
  train/
    manifest.json
    queries.jsonl
    assets/<geometry>.npz
    samples/<geometry>/sample_*.npz
  dev/
    manifest.json
    queries.jsonl
    assets/<geometry>.npz
    samples/<geometry>/sample_*.npz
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

## 几何划分与评测

当前数据按几何形状划分为 42 个训练形状和 9 个验证形状。训练集位于 `training/train/`，验证集位于 `training/dev/`。没有单独的 contact-score 测试集。最终测试在完整 PushT/PushAny 推动任务中进行，指标包括最终覆盖率、位姿误差、成功率和重规划行为。

直接传入 `training` 时，脚本会自动识别这两个子目录：

```bash
.venv-pusht/bin/python train_flow_contact.py \
  --data-dir training \
  --output-dir experiments/flow-contact/cross-geometry-seed0 \
  --device cuda \
  --amp \
  --epochs 200 \
  --batch-size 16
```

## 多 GPU 训练

`--batch-size` 表示每张 GPU 的 batch size：

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun \
  --standalone \
  --nproc_per_node=4 \
  train_flow_contact.py \
  --data-dir training \
  --output-dir experiments/flow-contact/gpu4567 \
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
args.json
model_config.json
```

`best.pt` 保存模型参数、优化器状态、最佳 epoch、模型配置和训练参数。

当额外提供 `--test-data-dir` 时，脚本才会生成 `test_metrics.json`。当前只有训练集和验证集时，checkpoint 评估默认使用验证集并写入 `validation_metrics.json`。完整任务评测需要运行可视化闭环。

## 评估已有 checkpoint

```bash
.venv-pusht/bin/python train_flow_contact.py \
  --data-dir training \
  --output-dir experiments/flow-contact-eval \
  --checkpoint checkpoints/pushany/latest/best.pt \
  --device cuda \
  --batch-size 64
```

评估结果包括分数误差、排序相关性、Top-k 重合率、选中点真实分数和 Top-1 regret。

## 冒烟测试

```bash
.venv-pusht/bin/python train_flow_contact.py \
  --data-dir training \
  --output-dir /tmp/flow-contact-smoke \
  --epochs 1 \
  --batch-size 4 \
  --device cpu \
  --num-workers 0
```
