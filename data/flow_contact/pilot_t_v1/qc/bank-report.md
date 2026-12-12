# 固定 T 最小响应库：实际采集质检

真实执行：75 条（64 候选、1 hold、6 复测、4 等变）。
总体验收：通过。

数值有效 64/64，初触成功 64/64；状态 {'ok': 64}。
材料点初态最大误差：0 px；hold 最大 RMS：0 px。
执行 flow RMS：8.4743–14.1809 px；转角 -7.3968–7.3968°。
初触 {'min': 43, 'max': 43} 子步；总窗口 {'min': 133, 'max': 133} 子步；初触位置误差最大 7.10543e-14 px。

| QC | 候选 | flow RMS 差 (px) | 通过 |
|---|---:|---:|---|
| repeat | 8 | 0 | True |
| repeat | 19 | 0 | True |
| repeat | 24 | 0 | True |
| repeat | 32 | 0 | True |
| repeat | 40 | 0 | True |
| repeat | 56 | 0 | True |
| equivariance | 8 | 1.48508888e-13 | True |
| equivariance | 32 | 1.2356581e-13 | True |
| equivariance | 40 | 5.49910488e-14 | True |
| equivariance | 56 | 1.66674847e-13 | True |

初态速度均显式清零；无物理墙、无目标裁剪。每条日志按物理子步记录；冲量按 arbiter 保存一次。
独立质量参数预检查曾调用一次 reset（内部1物理子步），没有执行短推；正式采集器不调用 reset。
本轮没有训练模型、没有RHP推理；响应库仅覆盖固定T和固定物理的局部法向短推原语。
