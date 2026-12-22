# PushAny 的 BIT* 规划器

[bitstar.cpp](bitstar.cpp) 读取位姿与轮廓，构建桌壁和碰撞模型，调用 [BITStarPlanner::plan](include/object_planner/bit_star.hpp#L198)。**搜索实现直接写在 `bit_star.hpp` 中**。当前入口最多搜索 20 批，每批请求 200 个样本，启用路径简化。修改这些参数请改 `bitstar.cpp` 中的 `params`，这里的值会覆盖头文件默认值。

## 修改后编译运行

在 `pushany_generator/` 根目录操作。使用 Linux x86-64、支持 C++17 和静态链接的 g++、Bash 和 tar。`headers.tar.gz` 随包提供 Eigen 3.4.0 和 xsimd 8.1.0 头文件及许可说明，编译无需联网。

```bash
python -m pip install -r requirements.txt
bash bitstar/build.sh
python generate.py --planner bitstar/build/plan --out local_data --shapes geo-star --samples 1 --training-only
```

每次改动源码后重新执行编译命令，再指定一个新的输出目录。`build.sh` 把依赖解压到 `bitstar/build/include/`，生成 `bitstar/build/plan`。省略 `--planner` 时仍使用原版 `vendor/plan` 并校验其 SHA-256。自编译程序通过 `--planner` 单独选择，无需替换原版。

## 从哪里改

| 目的 | 文件与函数 |
|---|---|
| 采样、剪枝、近邻 | [bit_star.hpp](include/object_planner/bit_star.hpp#L427) 中的 `prune`、`sample_informed`、`find_k_nearest` |
| 顶点与边的优先队列、扩展、重连 | [bit_star.hpp](include/object_planner/bit_star.hpp#L290) 中的 `run_batch`、`expand_vertex`、`process_edge`、`connect` |
| 位姿距离、边代价、启发式 | [cost_function.hpp](include/object_planner/cost_function.hpp#L288) |
| 球树构造与碰撞检测 | [sphere_tree_builder.hpp](include/object_planner/sphere_tree_builder.hpp) 和 [batched_collision_checker.hpp](include/object_planner/batched_collision_checker.hpp) |
| 位姿类型、边的离散化 | [data_structures.hpp](include/object_planner/data_structures.hpp) 和 [segment_discretization.hpp](include/object_planner/segment_discretization.hpp) |
| 回溯和简化路径 | [extract_path](include/object_planner/bit_star.hpp#L551) 和 [cost_aware_shortcut.hpp](include/object_planner/cost_aware_shortcut.hpp#L212) |

## 与生成脚本的接口

[generate.py](../generate.py) 的 `plan` 向标准输入写入起点、终点的 `x y θ`，整数点数 `64` 以及 64 对局部轮廓坐标。位置按桌面边长 512 归一化，角度用弧度。C++ 成功时向标准输出逐行写入 `x y θ`，至少包含两个路点。调试信息应写到 `std::cerr`。退出码 2 表示输入错误，3 表示无可用路径。

Python 的 `first_step` 用第一个后继路点计算短步目标，将规划中心平移限制在 17 个桌面单位内，转角限制在 ±0.21 rad 内。每个有效候选从相同初态独立推动 100 个物理子步，用含初态的 101 帧相对短步目标的峰值覆盖率评分。Python 的 `--seed` 控制场景采样，C++ 搜索使用独立随机源，绕行路点可能变化。

七个算法头文件来自 [new_object_planner 固定提交 8cca82f](https://github.com/YZY14606/new_object_planner/tree/8cca82f059afc858b0a7f8732f4c0d860cfe117c/include/object_planner)，与原采集工具包逐字节一致。
