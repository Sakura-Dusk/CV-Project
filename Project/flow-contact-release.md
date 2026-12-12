# §5.1 发布文件与复现范围

日期：2026-12-04。分支：`codex/flow-contact-5-1-multiscale-lookup`。

本次提交包含 §5.1 数据生成、两组基线、固定推距闭环及四档推距＋在线停止的最终实现。最终方法使用现有 `ShortFlowPlanner` 的参考 `flow_ref`，联合检索64个接触×2/5/10/20px推距和独立hold；没有训练或接入新的flow预测网络。结果及限制见[多推距报告](flow-contact-multiscale-results.md)。

## 已提交的实验资产

| 路径 | 提交内容 |
|---|---|
| `data/flow_contact/pilot_t_v1/` | 原manifest及其全部160个文件，包括真实rollouts、质检、几何和响应库；另附全部7个clean查询文件 |
| `data/flow_contact/pilot_t_multiscale_v1/` | 原manifest及其全部411个文件，包括202次新增真实执行、四档响应、质检和采集源码快照 |
| `data/flow_contact/source/` | 历史gym-pusht 0.1.8环境源码及MIT许可证，用于验证采集来源哈希；运行时仍使用安装的gym-pusht |
| `runs/flow-contact-baselines-clean-v1/` | 完整基线报告、预测、案例HTML、中点加密响应及重放检查 |
| `runs/pusht-lookup-closed-loop-v1/` | 独立HTML、视频、比较、各episode摘要、审计/验证报告、历史元信息更正与源码快照 |
| `runs/pusht-multiscale-closed-loop-v1/` | 独立HTML、视频、比较、全部30个episode摘要、离线评估、审计/验证报告、日志与源码快照 |
| `runs/environment.freeze.txt` | 原实验环境的依赖版本快照 |

逐文件大小与SHA256见[发布资产清单](flow-contact-release-assets.json)。该清单描述本次提交的实验资产；代码和文档由Git记录。

`runs/` 和 `data/flow_contact/` 继续忽略新产生的本地结果；上表资产已显式纳入版本管理。两版闭环目录中的 `artifact-manifest.json` 以及媒体manifest保留原始实验来源记录，可能列出未提交的原始日志或记录原机绝对路径，不能作为本分支的文件完整性清单。

## 克隆后直接可用

按README安装依赖后，可直接启动多推距浏览器/无窗口入口，并运行全部测试；这些操作不需要重采响应库。

```bash
.venv/bin/python pusht_rhp_web.py --backend lookup-multiscale --port 8874 --seed 0
.venv/bin/python pusht_rhp_headless.py --backend lookup-multiscale --seed 0 --replans 3
.venv/bin/python -m unittest discover -s tests -v
```

直接打开[最终交互demo](../runs/pusht-multiscale-closed-loop-v1/demo.html)或[基线案例](../runs/flow-contact-baselines-clean-v1/baseline_examples.html)即可查看结果。HTML内嵌全部回放数据，不依赖Python服务或外部资源。

原始manifest和采集物理数据未为发布而重写。加载器优先查找当前checkout同级的基础库，并继续校验完整文件哈希、几何和20px响应一致性；历史来源按预期SHA256解析到当前checkout或采集源码快照。旧home目录不存在时也可以运行。

## 完整逐子步审计与媒体再生成

两次闭环实验的 `episodes/*/executor_trace.json`、`frames.npz` 和 `episode.npz` 体积较大，保留在采集机器，没有纳入Git。原始测量不因打包而重跑或替换；已提交的审计报告对应原始实验。

在新克隆中，要重新运行逐子步审计、重建HTML或导出媒体，先在新输出目录复跑。仅有已提交的摘要无法重新生成这些原始日志。以下命令生成同一协议下的新测量，具体数值依赖安装环境；原报告仍保留原测量结果。

```bash
.venv/bin/python pusht_multiscale_demo.py --output runs/pusht-multiscale-reproduction
.venv/bin/python pusht_multiscale_audit.py --run-dir runs/pusht-multiscale-reproduction
.venv/bin/python pusht_multiscale_demo.py \
  --output runs/pusht-multiscale-reproduction --render-existing
.venv/bin/python pusht_multiscale_media.py --run-dir runs/pusht-multiscale-reproduction
```

审计器的旧固定20px轨迹逐子步对比需要原实验的完整原始日志；缺少该日志时会略过这一可选对比，仍可审计新实验本身。原实验的逐子步对比结果已保存在提交的 `physics_audit.json` 中。

## 本次发布验证

从Git暂存区导出独立目录后，全部70项测试通过，无跳过项；原实验报告中的63项是当时测试数量，本次新增了7项跨目录解析与错误库拒绝测试。另在导出目录复跑多推距浏览器HTTP测试（预测、执行、重置后再次执行及保存）和无窗口单次真实推动，均通过。加载器实际使用的基础库及6个历史来源全部位于导出目录，未借用原checkout的数据路径。

发布清单的825个资产逐项通过大小/SHA256检查；本次相关文档的77个本地链接均指向已提交文件。原采集manifest、物理记录和冻结源码保持原字节。
