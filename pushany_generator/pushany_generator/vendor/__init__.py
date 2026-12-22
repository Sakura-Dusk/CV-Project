"""PushAny analytic-v4 几何和 Gym 实现，来自 12 × 3000 任务的代码快照。

上游为 Sakura-Dusk/CV-Project 的 5ee64f0f767173c626cd88f5792c1c6ff905fe1b。
analytic_import 读取轮廓和字形，analytic_geometry 构造解析候选与保孔网格。
analytic_env 使用 pushany_env 的刚体和覆盖率，施力和桌壁由 generate.py 设置。
共享几何模块改为同目录导入，默认 BIT* 可执行文件与采集任务一致。
"""
