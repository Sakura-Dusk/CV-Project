# 本机运行记录

验证日期：2026-11-30。

## 本地副本与环境

- 上游：`https://github.com/konpaku-ming/CV-Project.git`
- 克隆版本：`e57f8ed`（Add PushT RHP setup guide）
- 本地目录：`/mnt/cloudstorfs/sjtu_home/junhao.tan/CV_work/CV-Project`
- 工作分支：`codex/local-pusht`
- 独立虚拟环境：`.venv`，Python 3.12.15
- 主要依赖：gym-pusht 0.1.8、Gymnasium 1.4.0、Pymunk 6.11.1、pygame 2.6.1、NumPy 1.26.4、PyTorch 2.5.1+cpu
- 依赖按照 `requirement_list.txt` 安装；完整安装快照保存在 `runs/environment.freeze.txt`。

服务器没有 `DISPLAY`。新增的 `pusht_rhp_headless.py` 使用 SDL dummy 驱动，并复用 `pusht_rhp_visualize.py` 中的预测和接触执行器。模型使用仓库附带的 `checkpoint_epoch_149.pth`，不需要额外训练或下载数据。

## 重新运行

```bash
cd /mnt/cloudstorfs/sjtu_home/junhao.tan/CV_work/CV-Project
source .venv/bin/activate
python pusht_rhp_headless.py --backend rhp --seed 0 --replans 3
```

默认结果目录每次自动生成并打印。几何基线可运行：

```bash
python pusht_rhp_headless.py --backend geometry --seed 0 --replans 1
```

如在有图形桌面的会话中使用交互窗口：

```bash
python pusht_rhp_visualize.py \
  --backend rhp \
  --rhp-root third_party/Receding-Horizon-Pushing
```

按键说明见 README：`P` 预测，`E` 推动一次，`A` 自动重规划，`S` 保存，`Esc` 退出。

## 实际验证结果

- `pip check` 通过，无损坏的依赖约束。
- `PushTContactEnv` 通过 Gymnasium `check_env`。
- 注册环境 `gym_pusht/PushT-v0` 完成 reset、10 步随机动作、RGB 渲染和 close；观测为 `(5,)`，RGB 图像为 `(680, 680, 3)`。
- RHP 预训练模型成功加载并在 CPU 上推理。
- 视频已逐帧解码检查；NPZ 的状态、动作、接触记录维度和有限值检查通过，存在非零接触冲量。

| 后端 | seed | 推动次数 | 控制步数 | 确认接触的推动 | 物理子步接触记录 | 最终覆盖率 | 达到目标 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RHP | 0 | 3 | 181 | 3/3 | 176 | 4.09% | 否 |
| 几何基线 | 0 | 1 | 82 | 1/1 | 42 | 23.65% | 否 |

两次运行的初始覆盖率均为 26.58%。这组结果验证运行链路，并未验证策略的目标完成能力；PushT 成功阈值是 95% 覆盖率。本轮执行器的最终退离状态均为 `retraction clearance insufficient`，后续控制评估需要继续检查退离距离和实际运动与参考 flow 的偏差。

首次运行的产物：

- `runs/rhp-seed0/`：`summary.json`、`episode.npz`、`initial.png`、`final.png`、`rollout.mp4` 和用于预览的 `rollout.gif`。
- `runs/geometry-seed0/`：对应的几何基线产物。

`runs/` 和 `.venv/` 已加入 `.gitignore`。这次没有编译可选的 BIT* 规划器，默认线性短时 flow planner 已能运行完整预测与推动流程。
