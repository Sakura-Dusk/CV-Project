# 远程主机训练指南：Flow → Contact

本文只记录当前 T 形单步 Flow → Contact 模型的远程训练流程。模型输入是 `points_local`、`normals_local` 和 `flow_ref`，输出是每个候选点的 `contact_score`。Action 生成和模拟器执行由其他模块负责。

## 1. 当前训练对象

| 内容 | 当前实现 |
|---|---|
| 数据读取 | `contact_dataset.py` |
| 模型 | `models/flow_contact_model.py` |
| 训练和评估 | `train_contact.py` |
| 可视化 | `pusht_flow_contact_viz.py` |
| 训练数据 | `train/` 中的 NPZ 文件 |

每条样本包含四个数组：

```text
points_local   [256, 2] float32
normals_local  [256, 2] float32
flow_ref       [256, 2] float32
contact_score  [256]    float32
```

训练数据和 `training_example/` 默认被 `.gitignore` 排除。远程主机需要单独传输数据。

## 2. 创建环境

先在远程主机检查 Python、驱动和 GPU：

```bash
python3 --version
nvidia-smi
```

创建独立环境：

```bash
python3 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install --upgrade pip wheel
```

根据驱动版本安装 PyTorch。下面示例使用 CUDA 12.1：

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install numpy==1.26.4
```

如果主机驱动适合其他 CUDA 版本，应选择对应的 PyTorch wheel。训练只依赖 `numpy` 和 `torch`，不要用包含 CPU 版 PyTorch 的 PushT 运行依赖文件覆盖当前环境。

确认 GPU 可见：

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("available:", torch.cuda.is_available())
print("count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
PY
```

## 3. 获取代码和数据

远程主机获取代码：

```bash
git clone <repository-url>
cd CV
source .venv-train/bin/activate
```

从本地传输训练数据：

```bash
rsync -avP /home/ming/2026_Fall/CV/train/ \
  <user>@<host>:~/CV/train/
```

也可以使用 `scp -r train <user>@<host>:~/CV/`。传输后确认样本数量：

```bash
python contact_dataset.py train
```

当前 PushT 训练集约有 3,000 条样本。读取器会按文件名末尾的数字进行自然排序，并检查字段、形状、有限值、法向长度和分数范围。

## 4. 先做 CPU 冒烟测试

```bash
python train_contact.py \
  --data-dir train \
  --output-dir /tmp/flow_contact_smoke \
  --epochs 1 \
  --batch-size 32 \
  --device cpu \
  --num-workers 0
```

输出目录应包含 `best.pt`、`history.json`、`split.json`、`args.json`、`model_config.json` 和 `test_metrics.json`。

## 5. 正式 GPU 训练

单卡训练示例：

```bash
mkdir -p checkpoints
CUDA_VISIBLE_DEVICES=0 python train_contact.py \
  --data-dir train \
  --output-dir checkpoints/flow_contact \
  --epochs 200 \
  --batch-size 32 \
  --device cuda \
  --amp \
  --num-workers 4
```

当前脚本是单进程单卡训练。模型约 50.8 万个可训练参数，4 张 A40 不需要做数据并行。若要比较不同随机种子或损失，可以让每个 GPU 使用独立的 `--output-dir`。

默认训练设置如下：

- AdamW，学习率 `3e-4`，weight decay `1e-4`
- 数据划分为 70% / 15% / 15%
- 默认损失为 Smooth L1 分数回归
- 支持 `--loss mse` 和 `--loss bce`
- 可选点间排序约束 `--rank-weight`、`--rank-margin` 和 `--rank-pairs`
- 验证集长期不改善时早停，并保存验证集最优的 `best.pt`

需要后台运行时可以使用 `tmux`：

```bash
tmux new -s flow-contact
# 在 tmux 中执行上面的训练命令
# Ctrl-B D 脱离，tmux attach -t flow-contact 重新连接
```

## 6. 评估已有 checkpoint

```bash
python train_contact.py \
  --data-dir train \
  --output-dir checkpoints/eval \
  --checkpoint checkpoints/flow_contact/best.pt \
  --device cuda \
  --batch-size 64
```

评估结果写入 `test_metrics.json`，包括分数误差、Spearman 排序相关性、top-k 重合率、选中点的真实平均分和 top-1 regret。

## 7. 接入 PushT 可视化

可视化需要单独的 PushT 依赖环境，避免替换训练环境中的 GPU 版 PyTorch：

```bash
python3 -m venv .venv-pusht
source .venv-pusht/bin/activate
pip install -r requirements-pusht.txt
```

使用已训练 checkpoint 运行 Flow → Contact 热图可视化：

```bash
python pusht_flow_contact_viz.py \
  --checkpoint checkpoints/flow_contact/best.pt
```

无图形界面时按脚本帮助中的 headless 或视频参数运行。当前可视化展示的是 BIT* 生成的短 flow、模型预测的接触分数和候选点热区，Action 执行仍由独立的 PushT 流程负责。

## 8. 常见问题

| 现象 | 处理 |
|---|---|
| `Sample directory does not exist: train` | 从本地传输 `train/`，该目录不在 Git 中 |
| `No sample files matching '*.npz'` | 检查目标目录是否包含 NPZ 样本 |
| CUDA 不可用 | 检查 `nvidia-smi`、`torch.version.cuda` 和 `torch.cuda.is_available()` |
| 训练使用了错误的 GPU | 设置 `CUDA_VISIBLE_DEVICES`，并确认调度器分配结果 |
| 法向长度校验失败 | 检查数据是否来自当前 `data_format.md` 约定 |
| 显存不足 | 降低 `--batch-size` 或 `--num-workers` |
| 需要中断后续训 | 当前脚本没有 resume 参数，保留已有 `best.pt` 并重新启动新的输出目录 |

## 9. 训练产物

`checkpoints/flow_contact/` 通常包含：

```text
best.pt            模型参数、优化器状态、最佳 epoch 和配置
history.json       每轮训练与验证指标
test_metrics.json  测试集指标
split.json         数据划分索引
args.json          命令行参数
model_config.json  模型结构配置
```
