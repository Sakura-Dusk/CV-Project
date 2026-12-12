# 多推距响应检索与在线成功检测

日期：2026-12-04。本文记录当前实现与实际测量；后续建议单列，不将固定T仿真结果推广到图像感知或不同物理环境。

## 当前实现

接触位置保持64个，每个位置具有2、5、10、20px四档命令推距，共256条动作响应，另加一个独立hold。评分使用原来的128个材料点，直接比较全部 `(contact, 推距)` 组合与参考flow的误差；hold参与比较。精确同分时优先hold，再优先较短推距、较小接触编号。输入flow RMS≤.5px仍触发共同停止规则。hold本身不表示任务成功。

显示的contact affordance仍是64点，每点得分取四档推距中误差最小者，同时保存该点对应的最佳推距。没有先用20px选择contact再缩放，也没有将20px响应按比例生成小推距响应。

上游继续使用 `ShortFlowPlanner` 构造参考 `flow_ref`；当前没有独立的 learned `flow_pred` 网络，位姿及材料点对应来自仿真真值。

## 响应库采集

新库：`data/flow_contact/pilot_t_multiscale_v1/`。原 `pilot_t_v1` 保留。

| 数据 | 数量 | 来源 |
|---|---:|---|
| 2/5/10px响应 | 192 | 本次真实采集 |
| 20px响应 | 64 | 原库逐元素复用 |
| hold | 1个共用响应 | 原库实际无接触hold记录 |
| 重复质量检查 | 6次 | 本次额外真实执行 |
| SE(2)等变检查 | 4次 | 本次额外真实执行 |

本次正式采集共202次新物理执行。单元测试、冒烟与闭环实验的执行不计入该采集数字。新库中的256条响应全部数值有效、建立接触成功，保持相同43子步接近与接触后90子步推动。PD参数50/14、`dt=.01s`、30次目标更新及无墙物理均保持原设定，只改变命令推距。因此不同推距的平均推进速度也不同。

重复检查误差为0，等变检查最大flow RMS误差约3.15e-13px。2/5/10px实测响应与20px响应简单线性缩放的最大RMS差分别约0.087/0.187/0.257px。完整质检与来源哈希见 [采集报告](../data/flow_contact/pilot_t_multiscale_v1/qc/multiscale_report.md) 和 [manifest](../data/flow_contact/pilot_t_multiscale_v1/manifest-multiscale.json)。

## 成功检测与实际停止

执行器在准备、接近和推动阶段每3个物理子步（0.03秒）检查覆盖率，准备/查询入口也检查当前状态。沿用环境严格阈值：**覆盖率>95%**。首次命中后立即结束当前任务推动，不再补完固定90子步；记录命中时刻、位姿、覆盖率、阶段与真实已执行子步。若命中恰好发生在第90个推动子步，则该动作已完整执行；否则不与完整动作响应标签混用。

另做一段独立的实际停止检查：把PD目标固定在当下真实工具圆心，制动30子步；真实退出接触；再固定实际圆心检查静止。最后连续30子步（0.3秒）须同时满足覆盖率>95%、物体线速度≤1e-7px/s、角速度≤1e-8rad/s、工具速度≤1e-4px/s，才记录 `stable_success`。VERIFY最多180子步，达到连续窗口即可结束。

这段检查继续执行真实物理，不直接清零速度或修改位姿；不用于重新规划、重试或改写首次到达结果。demo把任务阶段和随后停止检查分开显示。`first_hit_success`回答是否到达，`stable_success`回答本次制动及退离后是否保持；它不要求整个制动过程中从未离开阈值区域。

## 对照与回放

主对照沿用seed 0–9、相同目标与短目标规划器（最大30px/10°），每轮最多启动30次推动。三组均采用相同在线成功检测和停止检查。预算对提前截断的动作也计一次，hold不计推动、但会终止该轮并如实记录未成功。

- `lookup`：原64接触×20px检索，加入在线停止。
- `lookup-multiscale`：64接触×四档推距＋hold联合检索。
- `rhp-contact`：原冻结模型contact按几何距离投影到同一合法接触，使用20px统一执行器及在线停止；适配器限制仍存在。

运行产物位于 `runs/pusht-multiscale-closed-loop-v1/`。采集机器上的原始 `frames.npz` 保存真实状态、时间、覆盖率、阶段与决策编号；`terminal_frame` 是任务结束边界，之后为独立停止检查。逐子步状态、控制目标与接触计数保存在 `executor_trace.json`。启动时的源码快照保存在 `source/`。本分支提交完整响应库、独立demo/视频、每条episode摘要和审计报告；闭环原始NPZ与逐子步JSON未纳入Git，查看demo不需要这些原始日志。发布清单及复现范围见[说明](flow-contact-release.md)。

## 已测结果

| 方法 | 首次到达成功 | 实际停止后保持成功 | 启动推动次数 |
|---|---:|---:|---:|
| 固定20px检索＋在线停止 | 8/10 | 6/10 | 197 |
| **四档推距检索＋hold＋在线停止** | **10/10** | **9/10** | **170** |
| RHP contact＋20px＋在线停止 | 0/10 | 0/10 | 300 |

稳定成功率以全部10个初态为分母；未首次到达的初态不运行停止检查，也不计稳定成功。原模型组保留旧适配器，其低成绩不能推广为RHP方法整体性能。

原历史固定20px实验只在完整动作终点检查，为1/10成功；本次固定20px在线停止的8/10说明终止检查本身解释了很大一部分改善。多推距组进一步使原未到达的seed 5、7到达，并使seed 1停止后保持成功。主对照的成功条件和检查频率完全相同。

| seed | 首次到达覆盖率 | 停止后覆盖率 | 启动推动数 | 稳定成功 |
|---|---:|---:|---:|---|
| 0 | 95.05% | 95.45% | 21 | 是 |
| 1 | 95.05% | 95.23% | 28 | 是 |
| 2 | 95.68% | **94.39%** | 12 | **否** |
| 3 | 95.91% | 96.14% | 12 | 是 |
| 4 | 95.03% | 95.48% | 18 | 是 |
| 5 | 95.14% | 95.38% | 16 | 是 |
| 6 | 95.10% | 95.57% | 12 | 是 |
| 7 | 95.20% | 95.54% | 16 | 是 |
| 8 | 95.12% | 95.59% | 17 | 是 |
| 9 | 95.15% | 95.49% | 18 | 是 |

多推距组共启动170次推动：20px154次、10px9次、5px5次、2px2次；其中160次完整执行，10次在首次到达后提前截断。本轮实际闭环没有选择hold，故不能把改善归因于hold。seed 0最后一次选择5px；seed 1和7也使用了2px。seed 2在20px推动中先命中，停止后失去阈值，是当前尚未解决的实际停止问题，未继续重试。

在原有400个clean test请求上，多推距库的平均flow RMS误差为4.672px，固定20px为5.223px。它们是同一批离线请求的响应匹配误差，不是新的闭环成功率；20个近零请求均按共同规则hold。记录见[clean test评估](../runs/pusht-multiscale-closed-loop-v1/clean-test-evaluation.json)。

这些结果仅覆盖固定T、相同物理与10个配对初态，未独立测试新的seed集合或噪声输入。四档推距与在线检测均按预先约定实现，没有为提高成绩改变95%阈值、预算或失败后重试。

## 查看demo

- [交互回放](../runs/pusht-multiscale-closed-loop-v1/demo.html)：全部30条episode，支持切换方法和seed、播放、逐帧、拖动时间轴，以及跳转到任务终点或停止后终态。
- [seed 0完整视频](../runs/pusht-multiscale-closed-loop-v1/media/multiscale-seed0.mp4)：8倍速，包含21次推动和独立停止检查；首次95.05%、停止后95.45%。
- [seed 2完整视频](../runs/pusht-multiscale-closed-loop-v1/media/multiscale-seed2.mp4)：8倍速，保留首次95.68%后停止降到94.39%的失败案例。
- [前三推GIF](../runs/pusht-multiscale-closed-loop-v1/media/multiscale-preview.gif)：seed 0前三次推动的连续4倍速过程，没有拼接终态。

绿色表示最终目标，橙色表示当前短目标，蓝线/箭头表示参考flow，红点表示选定contact，红箭头长度对应命令推距，蓝圆表示真实工具。停止检查段隐藏旧参考flow和contact。所有媒体从保存的真实状态和时间离线生成，不重跑物理，不插值位姿，不剪去换边或制动过程。输入哈希、帧数与完整视频解码验收见[媒体manifest](../runs/pusht-multiscale-closed-loop-v1/media/media-manifest.json)。

## 验证与当前限制

原实验时完整63项测试通过，包括原有查询/基线、新库轨迹与哈希、256动作联合检索、SE(2)等变、真实多推距执行、中途截断、hold非成功、真实停止探针和浏览器HTTP。另在多推距浏览器后端复跑了P/E、reset后再次P/E及保存，原无窗口多推距入口也已完成一次实际推动。发布时新增7项迁移验证，独立导出目录的70项完整测试及多推距浏览器/无窗口冒烟均通过，见[发布验证](flow-contact-release.md)。

[物理审计](../runs/pusht-multiscale-closed-loop-v1/physics_audit.json)核对30个episode、667次决策及606,249个物理子步。649次完整动作与对应推距库响应的最大flow RMS差约8.85e-6px；18次提前截断从完整动作终点比较中排除。逐步PD、工具速度积分、成功检查时钟、首次命中后任务终止及独立稳定窗口均通过。固定20px两组在任务结束之前的状态与控制目标，和旧实验对应轨迹逐子步相同；区别来自及时终止，而非改变前面的运动。

HTML的脚本语法、全部30条轨迹的数据长度与索引、4,810个阶段/决策边界绘制及交互按钮通过Node DOM模拟检查；没有使用真实浏览器做画面自动化。两段MP4和GIF通过完整解码检查，首尾/任务终点PNG已目视检查。

当前仍有seed 2在第一次到达后未能保持成功。这一例在到达前仍选择20px，说明增加小步动作不会自动保证每个到达状态都容易制动。后续若要提高稳定性，应单独验证减速/制动策略，或把实际停止后的响应纳入规划；不能把当前推窗末端的库标签直接当作停止后位姿。本次保留该失败结果，没有追加控制重试。

## 运行命令

```bash
# 已采集库不会被覆盖；重新采集请指定新的output
.venv/bin/python flow_contact_multiscale.py \
  --base-bank-dir data/flow_contact/pilot_t_v1 \
  --output data/flow_contact/pilot_t_multiscale_v2

# 原浏览器与无窗口入口
.venv/bin/python pusht_rhp_web.py --backend lookup-multiscale --port 8874 --seed 0
.venv/bin/python pusht_rhp_headless.py --backend lookup-multiscale --seed 0 --replans 3

# 重跑相同三组10个初态，使用新的结果目录
.venv/bin/python pusht_multiscale_demo.py --output runs/pusht-multiscale-closed-loop-v2

# 先复跑上面的v2命令生成完整原始日志，再重建HTML、审计或生成媒体
.venv/bin/python pusht_multiscale_demo.py \
  --output runs/pusht-multiscale-closed-loop-v2 --render-existing

# 只读审计与离线媒体；媒体目录已有内容时请指定新的--output
.venv/bin/python pusht_multiscale_audit.py --run-dir runs/pusht-multiscale-closed-loop-v2
.venv/bin/python pusht_multiscale_media.py --run-dir runs/pusht-multiscale-closed-loop-v2

.venv/bin/python -m unittest discover -s tests -v
```

原浏览器按P预览，E在真实退离并静止后重新计算flow再执行，A连续规划；在线成功后保留成功状态直到R重置。多推距后端可通过 `--bank-dir` 指定其他已验收的同schema库。默认原入口的lookup及rhp-contact也启用在线检测；原历史离线runner保持其原终点判定，用于复现旧实验。
