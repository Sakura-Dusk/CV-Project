# 历史实验索引

[当前 PushT 实验](../README.md)使用双粒度轨迹规划。下面的命令均从仓库根目录执行。归档模块通过 `python -m` 加载，共用根目录的物理环境和适配器。

## 固定响应库与多推距检索

[lookup/](lookup/) 收录响应采集、查询、评测、闭环执行、可视化和审计。`lookup` 使用固定 20 px 推距，`lookup-multiscale` 在 64 个接触位置、2/5/10/20 px 推距与保持不动之间选择。

```bash
.venv-pusht/bin/python -m archive.lookup.pusht_headless --backend lookup-multiscale --seed 0 --replans 3
.venv-pusht/bin/python -m archive.lookup.pusht_web --backend lookup --port 8874 --seed 0
```

原命令 `python pusht_headless.py` 和 `python pusht_web.py` 仍可用。在浏览器按 `P` 预览，`E` 执行，`A` 连续重规划，`R` 重置，`S` 保存轨迹。其他脚本按同名模块调用，例如 `python -m archive.lookup.pusht_multiscale_audit --help`。导入代码时使用 `from archive.lookup.pusht_lookup_backend import LookupAdapter`。

- [发布清单](lookup/flow-contact-release-assets.json)中的路径相对于仓库根目录。固定响应库留在 [data/flow_contact/](../data/flow_contact/)，保留采集时的源码校验值。
- 历史结果包括[基线评测](../runs/flow-contact-baselines-clean-v1/)、[固定推距](../runs/pusht-lookup-closed-loop-v1/)和[多推距](../runs/pusht-multiscale-closed-loop-v1/)。环境版本见 [environment.freeze.txt](../runs/environment.freeze.txt)。
- 回归测试位于 [tests/lookup/](../tests/lookup/)。Web 集成测试需要绑定本地回环地址。

## 四步窗口与早期 Adaptive Flow

[加权选点实验](adaptive/waypoint-planning.md)与[逐路标控制](adaptive/waypoint-control.md)记录四步窗口、分数阈值、MPC 和旧版停止规则。旧策略仍由当前可视化入口的 `--adaptive-policy waypoint` 启用。

```bash
.venv-pusht/bin/python pusht_flow_contact_viz.py --adaptive-policy waypoint --adaptive-window 4
.venv-pusht/bin/python -m archive.adaptive.adaptive_flow_weighted_eval --sequences 2 --horizon 4 --output runs/weighted-check.json
.venv-pusht/bin/python -m archive.adaptive.target_replan_experiment --seeds 0 --max-replans 1 --output runs/target-check.json
```

两个归档评测脚本默认读取 `outputs/flow_contact_ddp_4gpu_bs32/best.pt`。原来的 `outputs/flow_contact/best.pt` 使用 12 个输入特征，当前编码器使用 14 个。旧版直接目标实验仍每轮评估一个短步，只执行与生成器几何和法向对齐的 256 个基础候选，退杆使用现有的逐路标控制接口。新跑出的指标用于验证流程，复现原有数值还需匹配当时的模型和控制器版本。

[探索脚本](../Project/probes/)和实验摘要保留。旧版 `runs/adaptive-flow-*` 等目录中的中间 NPZ 已清理，依赖这些文件的历史分析需要重新采样。

## PushAny 阶段记录

PushAny 包、命令行入口、示例和 `data/pushany/mixed-v1/` 保留原位置。安装及使用见[独立手册](../PUSHANY_README.md)。[阶段总览](pushany/flow-contact-5.3-goals.md)收录研究问题和各阶段实现索引，另见[数据清单](pushany/flow-contact-pushany-data.md)、[采集规划](pushany/flow-contact-5.3-pushany-data-generation-plan.md)和[候选点协议](pushany/flow-contact-pushany-candidate-contract.md)。

## Feedback 物理基线

[Feedback 基线](../feedback_pusht_baseline.py)也为当前实验提供环境和直接施力控制，保留在仓库根目录。独立运行 Family-of-Modes MPC 对照可使用

```bash
.venv-pusht/bin/python feedback_pusht_baseline.py --episodes 1 --seed 0 --max-steps 200 --max-replans 30 --steps-per-flow 40
```
