# PushAny 静态图与真实回放

本目录读取现有 Step 5/6 数据，不重跑物理、不生成假模型预测。

- `pushany-progress-report.pdf`：9 页完整报告。
- `01-*`：完整几何、外部合法候选与真实采集覆盖。
- `02-*`：五类短 flow 查询，箭头按实际比例绘制。
- `03-*`：接触分数及终态对照，空心点为未知。
- `04-*`：所有查询 × 候选的 Cmax 与归一化改善量。
- `05-case-*`：四个真实案例，含初态、峰值、终态、flow、分数和曲线。
- `06-*`：查询/采集覆盖、校准与验收结果。
- `07-four-shape-replay.gif / .mp4`：四形状同时回放，4 倍慢放，末尾停留供对照。
- `selected-examples.json`：示例索引、数值与对照候选，可追溯到原始 NPZ。

示例选择规则：实测响应邻域、C0<0.94、改善>0.03、峰值>0.8；在满足条件者中取峰值与终态差最大者。
这是用于说明过冲的示例筛选，不是总体性能报告。星号/最优仅指当前已测候选；未采点是未知，不是 0 分。
原始完整子步用于所有数值和曲线；动画约每两子步显示一帧，额外保留各形状峰值帧，不作新物理积分。
局部 x/y 坐标遵循原始数据；屏幕仅为绘制视角。离线峰值不代表已验证的在线停止能力。

重新生成：
`PYTHONPATH=runs/.pushany-plot-deps .venv/bin/python Project/probes/pushany_visual_report.py`

若没有绘图库，可以安装到独立目录（不修改现有仿真环境）：
`.venv/bin/python -m pip install --target runs/.pushany-plot-deps --no-deps matplotlib==3.10.8 pillow==12.1.0 contourpy==1.3.3 cycler==0.12.1 fonttools==4.61.1 kiwisolver==1.4.9 packaging==25.0 pyparsing==3.3.1 python-dateutil==2.9.0.post0 six==1.17.0`
