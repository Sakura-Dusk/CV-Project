# Push-T 单步 flow → contact 数据生成

输入当前和最终 T 块位姿。BIT* 规划至最终目标，采集器取第一个后继路标，截取最多 17 单位平移和 0.21 rad 转角作为参考动作。对 256 个边界点从同一初态逐点实推，按各自相对短步目标的峰值覆盖率打分。每份训练 NPZ 包含 points_local、normals_local、flow_ref、contact_score，格式见 docs/flow_to_contact_dataset_spec.zh.md。

## 从一个场景开始

以下命令在解压后的 flow_contact_generator 目录运行。使用 Linux x86_64（或同架构的 WSL2）和 Python 3.11。运行环境需要能导入 OpenCV 和 Pygame。bin/plan 是实际采集使用的静态 Linux 程序。服务器使用 torch 2.6.0+cu118，采集过程在 CPU 上运行。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
chmod +x bin/plan
sha256sum -c SHA256SUMS
python clients/flow_contact_data/collect.py --out pilot_one --plan-bin ./bin/plan --samples 1 --seed 41
python clients/flow_contact_data/score_study.py pilot_one
python clients/flow_contact_data/demo.py pilot_one
```

在浏览器打开 pilot_one/demo.html 可以查看 24 组分数、每个材料点的真实推动回放和 BIT* 一步 flow。collect.py 要求新建输出目录。也可用 `--start X Y RAD --goal X Y RAD` 替换 `--samples 1` 来指定起终位姿。

## 生成正式训练格式

```bash
python clients/flow_contact_data/batch.py --out batch_one --plan-bin ./bin/plan --samples 1 --workers 1 --seed 20261210
```

这条入口与 3,000 场景任务相同。每个场景保存一份固定 Logit（T=0.4，c=0.9）的训练样本、一份物理轨迹和场景记录。`--samples` 表示包括已完成场景在内的目标总数；同一目录续跑时保留原种子和运行环境。

## 源码与采集环境

| 文件或目录 | 用途 |
|---|---|
| clients/flow_contact_data/collect.py、batch.py | 生成起终位姿、调用规划器、构造一步 flow、实推、写入训练文件 |
| clients/contact_peers/yuan_rollout.py、picture_flow/ | 规划器坐标变换、路径截步、刚体几何 |
| deploy/contact_peers/bitstar.cpp、third_party/new_object_planner/include/object_planner/ | 实验适配器、BIT* 算法及构造碰撞树所需的头文件 |
| third_party/gym-pusht-0.1.8/ | 采集服务器安装的 Gym 环境 Python 源码和许可证。运行时通过 requirements.txt 安装对应的发行版 |
| clients/flow_contact_data/scores.py、score_study.py、check_stroke.py | 单点分数变换、分布比较、行程检验 |
| clients/flow_contact_data/demo.py、viewer.html、sample_heatmaps.py、sample_heatmaps.html | 校验物理轨迹与四字段文件、生成交互 Demo、抽样展示训练热图 |
| deploy/flow_contact_data/ | 原有 gpu15 小样启动器和训练数据同步工具 |
| deploy/contact_peers/setup_gpu15.sh | 原服务器构建脚本，含 Eigen、xsimd 8.1.0、固定编译命令和上游下载地址；也部署 Yuan 的其他资产 |
| tests/ | 场景采样和规划器调用协议的回归测试 |

采集脚本会校验规划器二进制的 SHA-256。随包的 bin/plan 与 gpu15 版本相同，值为 `7d99178b47f10374a1db943af407b859faa4084ec2fd9c1ada55972f06536cb7`。BIT* 上游固定提交为 `8cca82f059afc858b0a7f8732f4c0d860cfe117c`。核心批采集代码与 gpu15 的 `random_3000.i3ELGCgo` 任务逐文件核对。依赖清单记录该环境的直接依赖版本，安装时需要可用的软件包源。
