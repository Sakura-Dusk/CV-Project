# 远程 GPU 训练指南

当前训练入口是 `train_flow_contact.py`，数据接口是七字段 Flow → Contact 接口。训练使用 `training/`，可视化默认使用 `checkpoints/pushany/latest/best.pt` 或指定的 checkpoint。

## 1. 创建训练环境

```bash
python3 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install --upgrade pip wheel
pip install numpy==1.26.4
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

CUDA wheel 应按远程节点驱动版本选择。检查 GPU：

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.device_count())
PY
```

## 2. 传输代码和数据

代码需要包含以下入口和目录：

```text
train_flow_contact.py
flow_contact_dataset.py
models/
pusht_generator/
pushany_generator/
training/
```

数据目录内包含两个独立根目录。`training/train/` 是训练集，`training/dev/` 是验证集。每个根目录都包含自己的 `manifest.json`、`queries.jsonl`、`assets/` 和 `samples/`。当前没有 contact-score 测试集。

传输后先检查文件数量和清单：

```bash
python - <<'PY'
from pathlib import Path
for split in ('train', 'dev'):
    root = Path('training') / split
    print(split, (root / 'manifest.json').is_file(), len(list((root / 'samples').rglob('*.npz'))))
PY
```

## 3. 冒烟测试

```bash
python train_flow_contact.py \
  --data-dir training \
  --output-dir /tmp/flow-contact-smoke \
  --epochs 1 \
  --batch-size 4 \
  --device cpu \
  --num-workers 0
```

## 4. 多 GPU 训练

下面示例使用 GPU 4、5、6、7。`--batch-size` 是每张 GPU 的 batch size。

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

## 5. 评估 checkpoint

```bash
python train_flow_contact.py \
  --data-dir training \
  --output-dir experiments/flow-contact-eval \
  --checkpoint checkpoints/pushany/latest/best.pt \
  --device cuda \
  --batch-size 64
```

## 6. PushT 可视化

可视化环境建议使用独立 Python 环境，并安装：

```bash
python3 -m venv .venv-pusht
source .venv-pusht/bin/activate
pip install -r requirements-pusht.txt
```

默认 `generator` Flow 规划器使用仓库中的 `third_party/Receding-Horizon-Pushing` 源码和已编译的规划依赖。缺少编译依赖时可以使用 `--flow-planner linear` 运行线性短步版本。

```bash
python flow_contact_viz.py --task pusht --input state --auto-record --seed 1
python flow_contact_viz.py --task pushany --input state --auto-record --shape upper-Q --seed 1
```

`pusht_flow_contact_viz.py` 和 `pushany_flow_contact_viz.py` 仍可作为旧实验命令的兼容入口。PushT 的 RGB 模式使用 `--task pusht --input rgb`，PushAny 当前只支持 `--input state`。

## 7. 训练产物

训练目录通常包含：

```text
best.pt
history.json
args.json
model_config.json
```

当前没有 contact-score 测试集。训练过程中使用 `training/dev/` 做验证，完整推动任务的测试需要单独运行 PushT/PushAny 闭环。只有显式提供 `--test-data-dir` 时，脚本才会生成 `test_metrics.json`。
