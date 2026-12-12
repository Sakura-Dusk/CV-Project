# 响应库接触闭环：真实轨迹媒体

所有画面由已记录状态离线绘制，没有重跑物理。

- [seed 0 完整视频](lookup-seed0.mp4)：8 倍仿真速度，30 次短推，最终覆盖率 86.34%，未达到成功阈值。
- [seed 4 完整视频](lookup-seed4.mp4)：8 倍仿真速度，18 次短推，最终覆盖率 95.46%，成功。
- [GIF 预览](lookup-preview.gif)：仅 seed 0 前三次短推的连续过程，4 倍速；没有拼接整轮终态。
- 首尾 PNG 保留 seed、当前覆盖率和最终结果。

绿色为最终目标，橙色为本次短目标，蓝箭头为参考 flow，红点为所选 contact，蓝圆为真实工具。
flow 仍由原 ShortFlowPlanner 的 SE(2) 目标构造；响应库负责选择 contact。
完整校验、输入哈希、精确仿真时长、帧数与编码信息见 [manifest](media-manifest.json)。
