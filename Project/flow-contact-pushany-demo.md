# PushAny 真实推动 demo

日期：2026-12-11。使用第三步 `PushAnyContactEnv`，从每个图形的外部 256 候选中自动选一个左侧接触点，先接近，再沿该点内法向推动 20 px。这里展示的是环境贯通 demo，不是 contact 模型预测结果。

## Demo 内容

| 图形 | 结构 | 首次接触 | 物体最终位姿 | coverage（初始 → 最终） |
|---|---|---:|---|---:|
| C 形凹槽 | 外部凹部 | 是 | `[263.44, 255.52, −0.128]` | `0.517 → 0.534` |
| 五角星 | 多分支凹角 | 是 | `[259.46, 256.70, −0.191]` | `0.450 → 0.477` |
| 非对称箭头 | 非对称尖角和斜边 | 是 | `[262.71, 257.21, 0.188]` | `0.634 → 0.683` |
| 带孔方环 | 完整孔洞 | 是 | `[263.49, 255.50, −0.130]` | `0.482 → 0.582` |

每个 demo 都保存了 MP4、初始／最终 PNG、完整控制步轨迹和 summary。运行产物在 `runs/pushany-demos-v1/<shape>/`，该目录按仓库约定属于运行产物，不纳入 Git。

## 查看或重新生成

```bash
# 交互式查看四个图形、时间步和轨迹
# 从本次对话中的 PushAny pushing demo 预览进入

# 重新生成 MP4 和轨迹
.venv/bin/python Project/probes/pushany_demo_media.py \
  --output runs/pushany-demos-v2
```

也可以只传入某个已有输入：

```bash
.venv/bin/python Project/probes/pushany_demo_media.py \
  --output runs/pushany-demo-star \
  examples/pushany_inputs/star.json
```

每次 demo 都从预接触状态开始，接触点来自 ShapeAsset 当前外部 256 候选。脚本固定的是 demo 动作选择，不代表几何启发式或学习模型已经完成 contact 选择；coverage 目标姿态固定为向右平移 30 px。

## 结果边界

这些 demo 验证了：导入轮廓、保孔凸分解、Pymunk 多凸块刚体、圆形工具接触、法向推动、渲染和轨迹记录可以串起来。它们没有验证从任意工具位置转移到接触点、浏览器上传／切换、孔内推动或模型泛化；这些仍按 5.3 计划的后续步骤实现。
