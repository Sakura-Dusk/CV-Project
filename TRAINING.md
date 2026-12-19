# Flow → Contact 训练

远程主机从 clone、配置环境到训练与评估的完整流程见 [`REMOTE_TRAINING.md`](REMOTE_TRAINING.md)。

训练脚本读取 `data_format.md` 规定的 NPZ 样本，只训练 Contact score。Action 生成不在训练脚本中。

## 数据格式

将完整数据放在一个目录中，例如：

```text
train/
  sample_000.npz
  sample_001.npz
  ...
```

每个 NPZ 必须包含：

```text
points_local    [400, 2] float32
normals_local   [400, 2] float32
flow_ref        [400, 2] float32
candidate_mask  [400]    bool
contact_score   [400]    float32
```

文件编号可以使用不同位数。读取器按末尾数字进行自然排序。

## 依赖

训练至少需要：

```text
numpy
torch
```

仓库中的 `.venv-pusht` 已包含 PyTorch CPU 版本。外部计算资源可以按环境使用匹配 CUDA 的 PyTorch 版本。

## 训练命令

GPU 训练示例：

```bash
python train_contact.py \
  --data-dir train \
  --output-dir checkpoints/flow_contact \
  --epochs 200 \
  --batch-size 32 \
  --device cuda \
  --amp \
  --num-workers 4
```

多 GPU 训练使用 DistributedDataParallel。`--batch-size` 表示每张 GPU 的
batch size：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
  --standalone --nproc_per_node=4 train_contact.py \
  --data-dir train \
  --output-dir checkpoints/flow_contact_ddp \
  --epochs 200 \
  --batch-size 8 \
  --device cuda \
  --amp \
  --num-workers 2
```

默认使用 Smooth L1 分数回归损失。可以选择：

```bash
--loss smooth_l1
--loss mse
--loss bce
```

如果需要加入点间排序约束：

```bash
--rank-weight 0.2 \
--rank-margin 0.05 \
--rank-pairs 1024
```

## 数据划分

脚本按照随机种子划分：

```text
训练集 70%
验证集 15%
测试集 15%
```

划分结果保存到：

```text
checkpoints/flow_contact/split.json
```

当前 3,000 条数据全部来自同一个 T 形几何，因此该划分用于 PushT 上的状态和 Flow 泛化评估。

## 输出文件

训练目录会保存：

```text
best.pt
history.json
test_metrics.json
split.json
args.json
model_config.json
```

`best.pt` 包含：

```text
模型参数
优化器状态
最佳 epoch
验证指标
模型配置
训练参数
```

## 评估已有 checkpoint

```bash
python train_contact.py \
  --data-dir train \
  --output-dir checkpoints/eval \
  --checkpoint checkpoints/flow_contact/best.pt \
  --device cuda \
  --batch-size 64
```

脚本会输出并保存：

```text
score_mae
score_rmse
Spearman correlation
top-1 / top-5 / top-10 overlap
top-k selected score
top-k oracle score
top-1 regret
```

## 模型参数

当前 `FlowContactModel` 使用拓扑优先边界图、EdgeConv 和相对几何 Transformer，共有 1,434,745 个可训练参数。模型输出：

```text
contact_logits [B,400]
contact_score  [B,400]
```

## 冒烟测试

在当前环境可以使用一轮 CPU 训练检查完整链路：

```bash
python train_contact.py \
  --data-dir train \
  --output-dir /tmp/flow_contact_smoke \
  --epochs 1 \
  --batch-size 32 \
  --device cpu \
  --num-workers 0
```
