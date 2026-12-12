# PushAny 阶段 1–6：离线可视化报告

日期：2026-12-11。读取现有的 `runs/pushany-bank-step5-v1/` 和 `runs/pushany-labels-step6-v1/`，展示真实已采数据，不增加物理执行。

本页记录阶段 1–6 的历史稀疏试采，图中未知候选反映当时的采集状态。第七步已补齐四种工程几何并加入 30 形状正式数据，最新规模见 [数据清单](flow-contact-pushany-data.md)。静态报告随 PR 保存在 [Project/assets/pushany-report-v1](assets/pushany-report-v1/)。

## 查看入口

- [完整 PDF（9 页）](assets/pushany-report-v1/pushany-progress-report.pdf)：适合连续阅读、打印和分享。
- [四形状真实回放 GIF](assets/pushany-report-v1/07-four-shape-replay.gif) / [MP4](assets/pushany-report-v1/07-four-shape-replay.mp4)：4 倍慢放，不依赖 HTML 或本地服务。

## 图的内容

| 图 | 内容 |
|---|---|
| [01 几何与采样](assets/pushany-report-v1/01-geometry-and-sampling.png) | 四个形状的完整材料区域、孔洞、外部 256 合法候选、法向、圆形工具，以及已采／未知候选 |
| [02 flow 查询](assets/pushany-report-v1/02-flow-query-atlas.png) | 五类查询分别在四种形状上的目标轮廓和真实比例位移箭头 |
| [03 接触分数](assets/pushany-report-v1/03-contact-scores-and-final-state.png) | 分数着色的接触候选、已测最优点、所有已测候选的峰值／终态／初态对照 |
| [04 全量标签矩阵](assets/pushany-report-v1/04-all-query-score-matrices.png) | 128 个普通查询 × 256 候选的原始覆盖率与归一化改善量；灰色为未知 |
| [05 圆环案例](assets/pushany-report-v1/05-case-ring.png) | 初态、峰值、终态、参考 flow、接触分数和三条候选的完整覆盖率曲线 |
| [05 C 形案例](assets/pushany-report-v1/05-case-c-shape.png) | 同上，显示固定短推越过目标后的覆盖率下降 |
| [05 五角星案例](assets/pushany-report-v1/05-case-star.png) | 同上，展示凹形轮廓与旋转响应 |
| [05 箭头案例](assets/pushany-report-v1/05-case-arrow.png) | 同上，展示非对称形状 |
| [06 覆盖与质检](assets/pushany-report-v1/06-quality-and-coverage.png) | 实际采集比例、查询分布、32 个校准结果和已有独立面积复算结果 |

## 示例选取与解释

为清晰展示为什么要保留峰值和终态，先限定实测响应邻域查询、初态覆盖率小于 0.94、改善超过 0.03、峰值大于 0.8，再取峰值与终态差最大的查询；每个查询取**当前已测候选中**分数最高者。不是随机样本，也不是训练模型的预测，不用于估计总体性能。

| 形状 | 查询 / 候选 | 初态覆盖率 | 峰值覆盖率 | 终态覆盖率 | 峰值时间 |
|---|---|---:|---:|---:|---:|
| 圆环 | Q023 / #230 | 0.9372 | 0.9895 | 0.8078 | 0.79 s |
| C 形 | Q012 / #80 | 0.9266 | 0.9932 | 0.6517 | 0.73 s |
| 五角星 | Q022 / #32 | 0.9372 | 0.9899 | 0.7558 | 0.73 s |
| 箭头 | Q038 / #64 | 0.9273 | 0.9730 | 0.8033 | 0.81 s |

各图的分数和曲线都来自完整子步；动画为便于播放约每两个子步显示一帧，并额外保留四个峰值帧。未采点不会显示为 0 分。星号只表示当时已测最优，图中 C 形／星形／箭头各有 240 个未采候选；这些点已在第七步正式混合数据中补齐，历史图不据此改写。

图 03 和案例图把分数色阶限制在 0.90–1.00 以便观察当前查询的细微差别；全量矩阵的色阶为 0–1。绿色区域／轮廓表示目标，蓝色表示实际材料／工具，橙点表示记录的实际接触。离线峰值不等于已经实现在线停止与制动。

## 重新生成

入口：[Project/probes/pushany_visual_report.py](probes/pushany_visual_report.py)。

```bash
.venv/bin/python Project/probes/pushany_visual_report.py
```

脚本优先读取 `runs/.pushany-plot-deps/` 的独立绘图依赖；不会修改 `.venv` 中的第三方包。依赖安装命令见输出目录的 `README.md`。MP4 使用系统 FFmpeg 编码。

脚本核对源文件与标签文件校验和，并独立重算示例中最优／中位／低分三条曲线的完整材料面积交，要求峰值与标签误差不超过 `1e-9`。输出的 `selected-examples.json` 保存全部查询、候选、峰值子步与数值，便于追溯。
