# 响应库 contact 接入原 PushT 演示：闭环结果与 demo

日期：2026-12-04。本文记录本机已完成的小规模试验；分析与后续建议在末尾单列。

本文保留的是整段推动结束后检查成功的历史结果。后续已加入在线首次到达检测与四档推距检索，见[新版结果](flow-contact-multiscale-results.md)。旧版1/10表示完整动作终点成功；同样轨迹按过程中是否曾达到阈值统计为8/10。当前浏览器等实时入口采用新版在线检测。

## 已实现的链路

保留原演示的 `ShortFlowPlanner`，将 contact 后端换成已有的 64 候选响应库。每轮链路为：

```text
当前真实物体位姿 + 最终目标
→ 原短目标规划器（最大平移30px / 旋转10°）
→ 当前材料点到短目标的参考 flow_ref
→ 将请求旋转到物体局部坐标，与库中128个固定材料点的实测响应比较
→ 选择误差最小的合法 contact
→ 小球真实退离、绕行、建立接触、执行固定法向20px命令短推
→ 重新观察并规划
```

原有代码的上游 **不是 learned flow 预测网络**。RHP 预训练模型原先根据点云与相对目标输出 contact、方向和推距；flow 是规划器根据刚体位姿构造的 `flow_ref`。本次完成的是“保留原参考 flow，替换 contact”，没有验证独立 `flow_pred` 网络。当前位姿和材料点对应也直接来自仿真。

实现入口：`pusht_contact_pipeline.py`、`pusht_lookup_backend.py`、`pusht_lookup_executor.py`。原浏览器、无窗口和 pygame 入口均可通过 `--backend lookup` 使用该链路。

## 对照设置

主对照使用相同的 seed 0–9，共 10 个初态；相同目标、短目标规划器、128 个显示采样点和物理参数。每轮最多完成 30 次库原语推动，达到环境原有成功条件（目标覆盖率 **>95%**）则结束。检索评分固定使用库的128个材料点，不随显示采样点数改变。

| 方法 | contact 来源 | 方向、推距和执行器 |
|---|---|---|
| `lookup` | 最小参考 flow 误差的库候选 | 内法向、20px，真实连续换边的库原语执行器 |
| `rhp-contact` | 原冻结 RHP 输出的接触点，按几何距离投影到同一64个合法候选 | 与 lookup 完全相同；丢弃模型方向、推距 |
| `rhp`（另列参考） | 原冻结 RHP 的原输出 | 保留原方向、推距、有墙环境与旧执行器；最多30次重规划尝试 |

`rhp-contact` 投影只看接触几何，不看库中哪个响应更接近目标。该组用于在相同合法候选和控制器下比较接触选择；它仍包含原 3D RHP 到二维 PushT 适配器的限制。`rhp` 是整系统参考，其差异不能单独归因于 contact 方法。

主对照沿用响应库的无墙环境、固定T形状与固定物理。工具半径15px，`dt=.01s`，PD参数50/14；从静止预接触状态出发，43个子步建立接触，接触后执行90个子步。20px是工具PD目标的命令推进距离，不等于物体移动20px。

工具位置、物体位姿及速度在推动和换边时均通过真实物理积分更新。一次推动后的退出接触本身可能使物体移动，因此在退出并静止后才构造新 flow。手动模式按 E 也会重新观察；执行器会拒绝物体已移动的旧查询。

## 已测结果

所有初态的平均初始覆盖率为5.18%。覆盖率定义为当前物体与目标区域的交集面积除以目标面积；下表的最终值取整轮最后记录状态。

| 方法 | 成功数 | 平均最终覆盖率 | 最终覆盖率中位数 | 已完成的固定库原语 |
|---|---:|---:|---:|---:|
| 响应库 lookup | **1/10** | **88.30%** | 86.31% | 288 |
| RHP contact + 相同短推 | 0/10 | 1.84% | 0.00% | 300 |

原 RHP 整系统参考为0/10成功、平均最终覆盖率2.69%；共213次重规划尝试，25次接触确认。旧执行器的失败尝试不能计为实际推动，结果文件将该组 `actual_pushes` 记为 `null`，并单列尝试数与接触确认数。

lookup 的逐初态结果如下；没有筛掉失败初态。

| seed | 最终覆盖率 | 完成推动数 | 达到成功阈值 |
|---|---:|---:|---|
| 0（默认 demo） | 86.34% | 30 | 否 |
| 1 | 86.08% | 30 | 否 |
| 2 | 91.57% | 30 | 否 |
| 3 | 93.09% | 30 | 否 |
| 4 | **95.46%** | 18 | 是 |
| 5 | 86.29% | 30 | 否 |
| 6 | 88.59% | 30 | 否 |
| 7 | 85.12% | 30 | 否 |
| 8 | 84.64% | 30 | 否 |
| 9 | 85.82% | 30 | 否 |

机器可读结果：[comparison.json](../runs/pusht-lookup-closed-loop-v1/comparison.json)。完整逐轮预测、准备阶段与执行诊断在 `runs/pusht-lookup-closed-loop-v1/episodes/<方法>-seed<编号>/summary.json`，同目录保留 `frames.npz`、`episode.npz` 和主对照的 `executor_trace.json`。

## 查看 demo

- [交互回放](../runs/pusht-lookup-closed-loop-v1/demo.html)：无需启动服务，支持切换3种方法与10个初态、播放/暂停、拖动时间轴、逐帧和查看终态。默认 lookup / seed 0。
- [seed 0 完整视频](../runs/pusht-lookup-closed-loop-v1/media/lookup-seed0.mp4)：全部30推，8倍仿真速度，35秒，最终86.34%，未成功。
- [seed 4 完整视频](../runs/pusht-lookup-closed-loop-v1/media/lookup-seed4.mp4)：全部18推，8倍仿真速度，18.37秒，最终95.46%，成功。
- [GIF 预览](../runs/pusht-lookup-closed-loop-v1/media/lookup-preview.gif)：seed 0 前三推的连续过程，4倍速，没有拼接整轮终态。

绿色轮廓表示最终目标，橙色轮廓表示当前这次规划的短目标，蓝色线段/箭头表示这次观察时生成的参考 flow，红点及红箭头表示选定 contact 与推动方向，蓝圆表示真实小球。准备下一次观察的阶段会清除旧 flow 和 contact。画面保留真实工具换边轨迹；工具可以移出原512×512画布，回放视野会包含整段轨迹。

媒体由已经记录的真实状态离线绘制，没有为视频重跑物理。时间取已核对的物理子步；视频帧按时间采样，没有插值物体位姿或剪掉换边过程。媒体输入哈希、编码格式、完整解码与帧数检查见 [media-manifest.json](../runs/pusht-lookup-closed-loop-v1/media/media-manifest.json)。

## 复跑与验证

在仓库根目录激活现有 `.venv` 后运行。已有结果目录受保护，重新试验请使用新目录。

```bash
# 原浏览器入口：P预览，E按当前状态重新计算并执行，A连续推动
.venv/bin/python pusht_rhp_web.py --backend lookup --port 8874 --seed 0

# 原无窗口入口，保存录屏和日志
.venv/bin/python pusht_rhp_headless.py --backend lookup --seed 0 --replans 3

# 重跑全部三组、10个初态
.venv/bin/python pusht_lookup_demo.py \
  --output runs/pusht-lookup-closed-loop-v2 \
  --methods lookup rhp-contact rhp --seeds 0 1 2 3 4 5 6 7 8 9 --replans 30

# 仅重建已有回放，不运行物理
.venv/bin/python pusht_lookup_demo.py \
  --output runs/pusht-lookup-closed-loop-v1 --render-existing

# 只读复核物理记录；离线生成媒体
.venv/bin/python pusht_lookup_audit.py
.venv/bin/python pusht_lookup_media.py --run-dir runs/pusht-lookup-closed-loop-v1

# 完整测试（其中HTTP集成测试会实际执行两次短推）
.venv/bin/python -m unittest discover -s tests -v
```

本次验证结果：40项数据/检索/执行器测试通过，另1项HTTP集成测试通过。HTTP测试包含页面与JPEG、P/E、reset后再次P/E、接触日志和NPZ保存；原无窗口 lookup 入口也完成了一次接触确认和90子步推动。

[物理审计](../runs/pusht-lookup-closed-loop-v1/physics_audit.json)核对了20个主对照 episode、588次推动及556,356个物理子步：工具逐步PD公式误差为0，位置积分最大误差约5.68e-14px，空移与等待阶段没有接触；执行得到的128点 flow 与所选库响应RMSE最大8.85e-6px。记录支持工具连续运动和库原语一致性。

运行时的精确源文件快照保存在 `execution_source_snapshot/`；原始统计元数据保存在 `original_metadata/`。后续仅纠正原 RHP 尝试次数命名并更新HTML，未改物理记录或覆盖率，详见 `metadata-corrections.json`。

## 分析与后续建议

在这10个固定T初态上，检索能够把物体推到接近目标的位置，但只有1个成功，当前结果不能表述为已经解决 PushT。seed 0 在第20推达到91.96%，最终反而降到86.34%，末8次在候选58/0之间交替。

288次检索推动中有53次，即使库内最优响应也不优于 hold；主设定仍对非零请求选择一个推动，只有可见flow RMS≤.5px才停止。固定20px动作集合在目标附近可能过大，短目标规划器也没有针对这一动作集合做多步规划。该证据支持优先扩充短推距响应并改进末端控制，但本次没有为提高成功率临时缩短推距或调整成功阈值。

目前结论仅适用于仿真真值位姿、固定T、无墙和同一物理。接入真正的 learned flow 输出、图像感知噪声、保留墙的环境、不同物体或物理，以及更可靠的末端收敛，都需要另行测试。冻结 RHP 的低成绩也受到原适配器与原训练分布限制，不能推广为 RHP 方法本身的整体性能。
