# 多推距响应检索：真实闭环与停止检查

所有媒体从本轮真实记录离线渲染，没有重跑物理或插值物体位姿。

完整 MP4 为 8 倍仿真速度，包含任务首次到达后的真实制动、退离与 VERIFY；两个阶段在画面上分开标明。

- [seed 0 完整视频](multiscale-seed0.mp4)：任务终点 95.05%；停止后 95.45%；稳定检查通过。
- [seed 2 完整视频](multiscale-seed2.mp4)：任务终点 95.68%；停止后 94.39%；稳定检查未通过。

[GIF 预览](multiscale-preview.gif)只含 seed 0 前三次真实短推的连续过程，4 倍速，没有拼接整轮终态。

每个 seed 另存 initial／terminal／poststop 三张真实状态 PNG。首次到达、停止后保持、hold 三种结果分别解释。

输入哈希、帧数、真实时间、编码和完整解码校验见 [media manifest](media-manifest.json)。
