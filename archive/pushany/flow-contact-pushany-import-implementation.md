# 5.3 第二步：PNG/JPEG 与静态 SVG 导入

日期：2026-12-11。性质：**已实现功能与验收记录**。对应 [5.3 阶段目标](flow-contact-5.3-goals.md) 的第二步；通用 gym、浏览器上传和物理响应采集仍是后续步骤。

## 已实现

入口：[flow_contact_pushany_import.py](../../flow_contact_pushany_import.py)。它负责文件解析、连通区域选择、导入预览和调用 `build_shape_asset`，不创建 gym，也不执行推动。

- PNG/JPEG/BMP/TIFF：支持 alpha、黑白阈值、暗／亮前景和显式开闭运算参数。
- 多连通区域：默认报错并返回每个区域的面积和 bbox；通过 `component_index` 明确选择，避免静默丢弃图形。
- 孔洞：从位图轮廓层级提取，继续交给 ShapeAsset 保孔处理。
- SVG：支持 `polygon`、`rect`、`circle`、`ellipse`、`path`，以及嵌套 `g` 的 matrix/translate/scale/rotate；路径支持 M/L/H/V、C/S、Q/T 曲线离散。
- 安全和边界：不执行 script、DOCTYPE、外部 entity；开放线、image/use/text 和 A/a 椭圆弧明确报错。
- 资产：保存原文件、`asset.json`、`geometry.npz`、`import_report.json` 和 `import_preview.png`。

导入结果遵守 [schema v3 候选合同](flow-contact-pushany-candidate-contract.md)：当前外部区域有 256 个合法候选，完整边界独立保存，默认 512 点。

## 运行

```bash
.venv/bin/python flow_contact_pushany_import.py \
  --input examples/pushany_inputs/ring.svg \
  --output runs/pushany-import-ring

.venv/bin/python flow_contact_pushany_import.py \
  --input my_shape.png \
  --output runs/my-shape \
  --foreground bright --threshold 127
```

Python 接口：

```python
from flow_contact_pushany_import import import_shape, ImportConfig

result = import_shape("my_shape.png", config=ImportConfig(foreground="auto"))
assert result.asset.points_local.shape == (256, 2)
assert result.asset.geom_valid_mask.all()
```

导入失败抛出 `ShapeImportError`；多区域抛出带 `components` 明细的 `MultipleComponentsError`。

## 验收

新增 [13 项导入测试](../../tests/test_flow_contact_pushany_import.py)，覆盖 alpha／亮暗前景、孔洞、形态学参数、多区域选择、SVG transform、曲线 path、嵌套孔洞、文件安全拒绝、坏 XML，以及资产保存／哈希／重载。

示例：[ring.svg](../../examples/pushany_inputs/ring.svg)。已用 CLI 生成 `runs/pushany-import-ring-v1`，预览显示 SVG 材料区域、孔洞和外部 256 个合法候选。

完整测试命令：

```bash
.venv/bin/python -m unittest discover -s tests -v
```

结果：**112 项通过**，约 92 秒。导入测试本身 13 项通过。测试验证解析和 ShapeAsset 合同，尚未验证 gym 中的实际推动。

## 当前边界

复杂照片的前景分割不自动完成，用户需要提供清晰 mask 或调整阈值。SVG stroke-only、A/a 椭圆弧和复杂 filter/mask/clip-path 需要先转成静态填充轮廓。

下一步环境已实现，见 [第三步环境实现记录](flow-contact-pushany-env-implementation.md)，并已接入独立 [PushAny 浏览器入口](flow-contact-pushany-web-implementation.md)。旧 PushT 浏览器入口仍保持原任务，不混用两套资产和响应库。
