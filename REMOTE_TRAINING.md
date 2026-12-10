# 远程主机训练指南：Flow → Contact

整理日期：2026-12-10  
对应提交：`463232e`（`origin/main`）  
适用对象：在远程 GPU 或 CPU 主机上 clone 本仓库、配置环境，并训练 `FlowContactModel`

> 文档性质：**项目现状 + 建议步骤**，不是论文结论。命令、依赖和默认超参来自当前仓库代码与本地验证环境（Python 3.12.3、`torch 2.5.1+cpu`、`numpy 1.26.4`）。本文**未在远程主机实机验证**；远程硬件或驱动不同时，按 §13 排查。所有“代码中如此实现”的陈述在附录 A 给出核对位置。

## 1. 仓库中的模型与训练对象

| 组件 | 是否训练 | 入口 | 依赖 |
|---|---|---|---|
| `FlowContactModel`（约 50.8 万可训练参数） | **要训练** | `train_contact.py` | `numpy`、`torch` |
| RHP contact predictor | 否，仓库自带预训练权重 | `pusht_rhp_visualize.py` | `requirements-rhp-minimal.txt` |
| Feedback Pusher-Slider baseline | 否，无学习参数的 MPC | `feedback_pusht_baseline.py` | 同上 |

因此本文的“训练”只针对 `models/flow_contact_model.py` 与 `train_contact.py`。模型接口为：

```text
输入  points_local  [B, 256, 2]
      normals_local [B, 256, 2]
      flow_ref      [B, 256, 2]
输出  contact_logits [B, 256]
      contact_score  [B, 256]
```

训练脚本只学习逐点 Contact score，不生成推动方向、推动距离或机器人 action。

## 2. 开始前必须知道的三个事实

1. **训练数据不在 git 中。** `train/`（3000 条，约 12 MB）和 `training_example/`（100 条，约 404 KB）都被 `.gitignore` 排除（`.gitignore:18-19`）。远程 clone 后没有训练数据，必须另外传输；当前仓库中也没有数据生成脚本。
2. **训练环境只需要 `numpy` + `torch`。** `requirements-rhp-minimal.txt` 固定了 `torch==2.5.1+cpu`（`requirements-rhp-minimal.txt:10`），**不要**用它配置 GPU 训练环境，否则会装上 CPU 版 PyTorch。
3. **代码已推送。** 本地 `HEAD` 与 `origin/main` 均为 `463232e`。远程 clone `main` 即可得到全部训练代码。

## 3. 本地：确认代码已推送

```bash
cd /home/ming/2026_Fall/CV
git status --short
git rev-parse --short HEAD
git rev-parse --short origin/main
```

若本地领先于 `origin/main`：

```bash
git push origin main
```

## 4. 远程：clone

登录远程主机：

```bash
ssh <user>@<host>
git clone git@github.com:konpaku-ming/CV-Project.git
cd CV-Project
```

远程没有配置 GitHub SSH key 时，改用 HTTPS：

```bash
git clone https://github.com/konpaku-ming/CV-Project.git
```

私有仓库需要个人访问令牌（PAT）；更稳妥的是在远程生成 key 并添加到 GitHub：

```bash
ssh-keygen -t ed25519 -C "remote-training"
cat ~/.ssh/id_ed25519.pub
```

clone 后确认关键文件：

```bash
ls train_contact.py contact_dataset.py models/flow_contact_model.py
ls -l third_party/Receding-Horizon-Pushing/RHP_OCP/checkpoints/model_100
```

最后一条应显示软链接 `-> ../model_100`。该软链接与约 8 MB 的 `checkpoint_epoch_149.pth` 都在 git 中，Linux clone 会正常还原；Windows 上需要按 `README.md` 的手动复制步骤补齐。

## 5. 远程：创建 Python 环境

要求 Python 3.10–3.12（`README.md:10`；本地验证环境为 3.12.3）。

```bash
python3 --version
python3 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -U pip wheel
```

### 5.1 选择 PyTorch 版本

先看驱动和 GPU：

```bash
nvidia-smi
```

按 CUDA 版本择一安装，与本地验证过的 2.5.1 对齐：

```bash
# CUDA 12.1，驱动 >= 525
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# CUDA 12.4，驱动 >= 550
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# 纯 CPU
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

如果远程是 RTX 50 系或 Blackwell（`nvidia-smi` 显示 `sm_120`），2.5.1 的 cu121/cu124 轮子不包含对应 kernel，需要较新的 PyTorch：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

训练脚本只使用基础 `torch` API，较新版本兼容。

然后安装 numpy：

```bash
pip install numpy==1.26.4
```

验证：

```bash
python - <<'PY'
import torch, numpy as np
print("torch", torch.__version__, "numpy", np.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
PY
```

GPU 训练要求 `cuda available: True`；否则先用 CPU 跑通，再排查驱动与轮子。

### 5.2 在 4×A40 主机上确认 CUDA

硬件事实：A40 是 Ampere 架构，compute capability 8.6，单卡 48 GB 显存；PyTorch 2.5.1 的 cu118 / cu121 / cu124 轮子都包含 sm_86 kernel。训练只要求 **NVIDIA 驱动**，不要求系统安装 CUDA Toolkit 或 `nvcc`——CUDA 运行时会随 pip 轮子安装。

在远程主机先执行：

```bash
nvidia-smi
nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv
```

判读：

- 命令不存在或报错：没有驱动，或容器没有透传 GPU。
- 正常输出 4 行、`compute_cap` 为 `8.6`：4 张 A40 对系统可见。
- `Driver Version` 决定用哪个轮子：`>= 550.54.14` 用 cu124；`>= 525.60.13` 用 cu121；更旧的驱动用 cu118。
- `nvidia-smi` 右上角的 `CUDA Version` 是驱动支持的上限，不是已安装的 CUDA Toolkit 版本。

再确认 PyTorch 能否看到 GPU：

```bash
python - <<'PY'
import torch

print("torch:", torch.__version__)
print("wheel cuda:", torch.version.cuda)
print("available:", torch.cuda.is_available())
print("count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
PY
```

判读：

- `available: False` 且 `wheel cuda: None`：装的是 CPU 轮子，按 §5.1 重装。
- `available: False` 但 `wheel cuda` 有值：驱动太旧，或容器 / 调度器没有透传 GPU；同时检查 `nvidia-smi` 和 `echo $CUDA_VISIBLE_DEVICES`。
- `count: 4` 且每张卡的 capability 为 `(8, 6)`：环境就绪。

如果主机由 Slurm 等调度器管理，GPU 通常由 `srun` / `sbatch` 的 `--gres=gpu:1` 分配，登录节点上的 `nvidia-smi` 结果不代表作业内可见的卡。以作业内执行上述 Python 检查的结果为准。

## 6. 从本地传训练数据

在**本地**执行（不是远程）：

```bash
rsync -avP /home/ming/2026_Fall/CV/train/ \
  <user>@<host>:~/CV-Project/train/

rsync -avP /home/ming/2026_Fall/CV/training_example/ \
  <user>@<host>:~/CV-Project/training_example/
```

没有 rsync 时用 scp：

```bash
scp -r /home/ming/2026_Fall/CV/train <user>@<host>:~/CV-Project/
```

需要经跳板机时：

```bash
rsync -avP -e "ssh -J <jump-user>@<jump-host>" \
  /home/ming/2026_Fall/CV/train/ <user>@<host>:~/CV-Project/train/
```

注意 rsync 源目录末尾的 `/`：`train/` 表示同步目录内容到目标 `train/`。

## 7. 验证数据

```bash
python contact_dataset.py train
```

预期输出：

```text
samples: 3000
first: sample_000
points_local: shape=(256, 2), dtype=float32
normals_local: shape=(256, 2), dtype=float32
flow_ref: shape=(256, 2), dtype=float32
contact_score: shape=(256,), dtype=float32
```

该命令只完整校验第一条样本。要逐条校验全部 3000 条：

```bash
python - <<'PY'
from contact_dataset import ContactNPZDataset

ds = ContactNPZDataset("train")
for i in range(len(ds)):
    ds[i]
print("validated", len(ds), "samples")
PY
```

校验内容包括：四个字段齐全、形状为 `[256,2]` / `[256]`、无 NaN/Inf、法向单位长度误差小于 1e-3、分数位于 `[0,1]`（`contact_dataset.py:130-159`）。

## 8. CPU 冒烟测试（1 epoch）

先排除数据与路径问题，再上 GPU：

```bash
python train_contact.py \
  --data-dir train \
  --output-dir /tmp/flow_contact_smoke \
  --epochs 1 \
  --batch-size 32 \
  --device cpu \
  --num-workers 0
```

完成后应生成：

```bash
ls /tmp/flow_contact_smoke
# args.json  best.pt  history.json  model_config.json  split.json  test_metrics.json
```

终端会逐 epoch 打印 JSON 指标，包括 `loss`、`score_mae`、`spearman`、`top1_overlap` 等。

## 9. GPU 正式训练

```bash
mkdir -p checkpoints

python train_contact.py \
  --data-dir train \
  --output-dir checkpoints/flow_contact \
  --epochs 200 \
  --batch-size 32 \
  --device cuda \
  --amp \
  --num-workers 8
```

默认超参（`train_contact.py:38-90`）：

| 参数 | 默认值 |
|---|---|
| 优化器 | AdamW |
| 学习率 | `3e-4` |
| weight decay | `1e-4` |
| 调度器 | ReduceLROnPlateau（factor 0.5，patience 10） |
| 早停 | 验证 loss 连续 30 轮不降（`--patience 30`） |
| 数据划分 | 70% / 15% / 15%，`--seed 0` |
| 损失 | Smooth L1（`--loss mse` / `bce` 可选） |
| AMP | 仅在 CUDA 下生效 |

模型很小（约 50.8 万参数），GPU 上每轮计算很快；瓶颈主要在逐条读取 3000 个 NPZ。`--batch-size 32` 是验证过的默认值，显存充足可提到 64/128，但改 batch 后建议同步观察学习率是否仍然合适。

可选点间排序损失：

```bash
--rank-weight 0.2 --rank-margin 0.05 --rank-pairs 1024
```

### 9.1 长时间运行

用 tmux：

```bash
tmux new -s flow-contact
# 在 tmux 内执行上面的训练命令，Ctrl-B D 脱离
tmux attach -t flow-contact
```

或 nohup：

```bash
nohup python train_contact.py \
  --data-dir train \
  --output-dir checkpoints/flow_contact \
  --epochs 200 --batch-size 32 --device cuda --amp --num-workers 8 \
  > checkpoints/flow_contact.log 2>&1 &

tail -f checkpoints/flow_contact.log
```

**限制**：训练脚本没有 `--resume`。中断后只能从头训练；脚本会在验证 loss 改善时覆盖 `best.pt`（`train_contact.py:536`），因此中断后仍保留当前最佳模型。

### 9.2 4×A40 与多卡说明

训练脚本是**单进程单卡**：`--device cuda` 等价于默认的 `cuda:0`，代码中没有 `DataParallel`、`DistributedDataParallel` 或 `torch.distributed`。一次训练只占一张 A40，其余三张不会自动参与。

推荐显式指定卡号，避免和其他人抢 0 号卡：

```bash
nvidia-smi                       # 先看哪张卡空闲
CUDA_VISIBLE_DEVICES=0 python train_contact.py \
  --data-dir train \
  --output-dir checkpoints/flow_contact \
  --epochs 200 \
  --batch-size 32 \
  --device cuda \
  --amp \
  --num-workers 8
```

模型只有约 50.8 万参数、数据 3000 条，单张 A40 足够；为同一模型做 4 卡数据并行没有必要。要利用 4 张卡，实际可行的是并行跑 4 组独立实验：

```bash
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g nohup python train_contact.py \
    --data-dir train \
    --output-dir checkpoints/run_gpu$g \
    --seed $g \
    --epochs 200 --batch-size 32 --device cuda --amp --num-workers 4 \
    > checkpoints/run_gpu$g.log 2>&1 &
done
```

注意：

- 4 个进程各用 4 个 DataLoader worker，合计 16 个进程；CPU 核数不足时降低 `--num-workers`。
- 每个进程必须有独立的 `--output-dir`，否则会互相覆盖 `best.pt` 和 JSON 产物。
- `--seed` 同时改变数据划分和参数初始化。若要做受控对比，一次只改一个因素（例如 `--loss` 或 `--rank-weight`），其余保持一致。
- A40 的 48 GB 显存远大于 batch 32 的需要；可以把 `--batch-size` 提到 64/128，但默认值 32 与现有学习率配套，改动后需重新观察收敛。

## 10. 评估已有 checkpoint

```bash
python train_contact.py \
  --data-dir train \
  --output-dir checkpoints/eval \
  --checkpoint checkpoints/flow_contact/best.pt \
  --device cuda \
  --batch-size 64
```

注意事项：

- 评估只读取 checkpoint 中的 `model_state_dict`（`train_contact.py:483-497`），模型结构由代码中的 `FlowContactModelConfig()` 决定；改结构需要同步改代码。
- 测试集由 `--seed`、`--val-ratio`、`--test-ratio` 重新划分。保持默认值才能复现训练时保存的 `split.json`。
- 产物写入 `checkpoints/eval/test_metrics.json`。

评估指标：

| 指标 | 含义 |
|---|---|
| `score_mae` / `score_rmse` | 逐点分数回归误差 |
| `spearman` | 256 个点分数排序的 Spearman 相关 |
| `top{k}_overlap` | 预测 top-k 与真实 top-k 的重合比例（k=1,5,10） |
| `top{k}_score` | 预测 top-k 的真实平均分 |
| `top{k}_oracle_score` | 真实 top-k 的平均分（上界参考） |
| `top1_regret` | oracle 最高分与预测 top-1 分数之差 |

## 11. 训练产物

`checkpoints/flow_contact/` 下：

```text
best.pt            # 模型参数 + 优化器状态 + 最佳 epoch + 验证指标 + 配置
history.json       # 每轮 train/validation 指标与学习率
test_metrics.json  # 用 best.pt 在测试集上的最终指标
split.json         # 训练/验证/测试索引及 sample_id
args.json          # 本次命令行参数
model_config.json  # 网络结构配置
```

`checkpoints/` 没有被 `.gitignore` 忽略。为免污染 `git status`：

```bash
echo 'checkpoints/' >> .git/info/exclude
```

## 12. 可选：可视化与 baseline 环境

训练环境只装了 `numpy` + `torch`。要在远程运行 PushT 可视化或 Feedback baseline，建议**另建 venv**，避免把 GPU 版 torch 换成 CPU 版：

```bash
python3 -m venv .venv-pusht
source .venv-pusht/bin/activate
pip install -r requirements-rhp-minimal.txt
```

或者复用训练 venv，只补非 torch 依赖：

```bash
pip install gym-pusht==0.1.8 pygame==2.6.1 pymunk==6.11.1 \
  scipy==1.11.4 trimesh==4.6.2 shapely==2.1.1 \
  cvxpy==1.6.5 osqp==1.0.4
```

无图形界面时只导出视频（`README.md` 明确支持无桌面运行）：

```bash
python feedback_pusht_baseline.py \
  --episodes 1 --seed 0 --max-steps 200 --max-replans 30 \
  --steps-per-flow 40 \
  --video outputs/feedback_pusht_seed0.mp4
```

交互式窗口需要 X11 forwarding 或桌面会话：

```bash
python pusht_rhp_visualize.py \
  --backend rhp \
  --rhp-root third_party/Receding-Horizon-Pushing
```

## 13. 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `Sample directory does not exist: train` | 数据被 gitignore，未传输 | 按 §6 执行 rsync |
| `No sample files matching '*.npz'` | `train/` 为空 | 同上 |
| `--device cuda was requested but CUDA is unavailable` | 装了 CPU 轮子，或驱动不匹配 | 用 `nvidia-smi` 确认驱动，重装对应 cuXXX 轮子 |
| GPU 可用但训练极慢，或报 kernel image 错误 | 新 GPU（如 Blackwell）与旧 cu121 轮子不匹配 | 安装 cu128 版较新 torch |
| CUDA out of memory | batch 太大 | 降低 `--batch-size` 或 `--num-workers` |
| `normals_local must be unit vectors` | 数据来自不同版本管线或已损坏 | 重新生成或重新传输该批数据 |
| `--amp` 似乎无效 | AMP 只在 CUDA 下启用 | CPU 训练忽略该参数即可 |
| 首个 epoch 很慢 | 3000 个 NPZ 惰性读取与校验 | 正常；后续 epoch 走页缓存会变快 |
| `checkpoints/model_100` 软链接失效 | clone 或拷贝方式丢失了软链接 | `cd third_party/Receding-Horizon-Pushing/RHP_OCP/checkpoints && ln -sfn ../model_100 model_100` |
| `Permission denied (publickey)` | 远程没有 GitHub key | 生成 key 并添加到 GitHub，或改用 HTTPS + PAT |

## 14. 最短可执行清单

```bash
# 远程
git clone git@github.com:konpaku-ming/CV-Project.git
cd CV-Project
python3 -m venv .venv-train && source .venv-train/bin/activate
pip install -U pip
# 按驱动版本选择 cu121 / cu124，见 §5.2
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install numpy==1.26.4

# 确认 4×A40 与 CUDA
nvidia-smi --query-gpu=index,name,driver_version,compute_cap --format=csv
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"

# 本地：传数据
rsync -avP /home/ming/2026_Fall/CV/train/ <user>@<host>:~/CV-Project/train/

# 远程：验证、冒烟、正式训练
python contact_dataset.py train
python train_contact.py --data-dir train --output-dir /tmp/smoke \
  --epochs 1 --batch-size 32 --device cpu --num-workers 0
CUDA_VISIBLE_DEVICES=0 python train_contact.py \
  --data-dir train --output-dir checkpoints/flow_contact \
  --epochs 200 --batch-size 32 --device cuda --amp --num-workers 8
```

## 附录 A：核对位置

| 陈述 | 核对位置 |
|---|---|
| 训练数据与 `training_example` 被忽略 | `.gitignore:18-19` |
| 训练依赖只有 numpy + torch | `train_contact.py:22-34`；`contact_dataset.py:15` |
| 数据字段与形状 | `contact_dataset.py:18-24`、`130-142` |
| 法向与分数范围校验 | `contact_dataset.py:144-159` |
| 模型输入输出与配置 | `models/flow_contact_model.py:20-32`；`model_architecture.md` §1 |
| 约 50.8 万参数 | `TRAINING.md:138` |
| 默认超参与 CLI | `train_contact.py:38-90` |
| 数据划分 70/15/15 | `train_contact.py:135-160` |
| 早停与 `best.pt` 保存 | `train_contact.py:536`、`550` |
| 评估只加载模型参数 | `train_contact.py:483-495` |
| RHP 预训练 checkpoint 随仓库分发 | `third_party/Receding-Horizon-Pushing/RHP_OCP/model_100/checkpoint_epoch_149.pth` |
| Python 3.10–3.12 | `README.md:10` |
| CPU 版 torch 固定项 | `requirements-rhp-minimal.txt:10` |
