# 5.3 第四步：PushAny 浏览器导入与手动推动

日期：2026-12-11。性质：**已实现功能与验收记录**。对应 [5.3 阶段目标](flow-contact-5.3-goals.md) 的第四步；逐点响应采集、标签生成和 contact 训练仍是后续步骤。

## 1. 入口和功能

新增 [pushany_web.py](../pushany_web.py) 与 [pushany_web.html](../pushany_web.html)，独立于旧的 `pusht_rhp_web.py`。启动：

```bash
.venv/bin/python pushany_web.py \
  --port 8875 \
  --shape examples/pushany_inputs/ring.svg \
  --output runs/pushany-web-v1
```

不要直接双击 `pushany_web.html`。它只是前端页面，必须由上面的 Python 服务提供；直接以 `file://` 打开时页面会提示“需要启动服务”。

浏览器打开 `http://127.0.0.1:8875` 后可以：

1. 查看默认 ShapeAsset 的实时 Pymunk 场景；
2. 选择 PNG/JPEG/BMP/TIFF/SVG 文件并上传解析；
3. 查看材料区域、孔洞、外部候选数量和采样质量的预览；
4. 点击“应用图形”，在安全 reset 边界切换到新环境；
5. 在画布内移动鼠标，手动控制圆形推动器；
6. 重置当前图形、保存当前轨迹。

导入和物理分别运行在安全的边界上：HTTP 线程只解析文件并交换轻量状态，Pymunk 环境始终由主线程操作；应用新图形会清空旧状态、创建新环境并重新 reset。旧 PushT 浏览器入口保持不变。

## 2. 文件上传合同

- 请求为本机同源 JSON `POST /import`，字段为 `filename` 和 `content_base64`。
- 最大文件大小 8MB；扩展名限定为 PNG/JPEG/BMP/TIFF/SVG。
- 服务端将原始文件保存到 `runs/pushany-web-v1/uploads/`，再调用统一 `import_shape`。
- 多连通区域、坏 SVG、开放路径和不支持格式返回 422 及可读错误，不自动丢弃区域。
- 成功响应包含形状名称、孔洞数、辅助边界点数、外部 256 候选数、采样质量和几何哈希。
- 点击应用后，解析后的资产另存到 `output/assets/<name>-<geometry-hash>/`；轨迹另存为 `episode-<timestamp>.npz`。

当前 browser 只使用外部区域的 256 个合法候选；孔洞候选仍是资产中的独立集合，不允许从外部传送工具进入孔洞。

## 3. 验收

新增 [PushAny web 集成测试](../tests/test_pushany_web_integration.py)，在本机随机端口启动真实 HTTP 服务，验证：

- 默认页面、状态 JSON 和 JPEG 帧可访问；
- 不支持扩展名返回 422；
- SVG 上传返回预览且候选数为 256；
- 应用后形状名、资产目录和 reset 状态更新；
- 鼠标输入使环境推进；
- 保存轨迹产生 NPZ；
- 重置清空当前步骤和接触计数。

本步测试 1 项通过；全仓库回归测试应包含几何、导入、环境、旧 PushT 查询／执行和浏览器集成。

## 4. 当前边界与下一步

当前界面是本机单用户入口，不处理多用户会话，也不提供孔内推动。手动推动时工具直接由鼠标目标控制，尚未自动规划从任意工具位置到 256 候选的转移路径。

下一步进入第五步：实现按外部 256 合法候选扫描的响应库采集，保存真实子步轨迹、接触日志、hold 和质检结果。浏览器采集按钮可以在响应库合同冻结后再接入，避免把正在修改的原语写进正式数据。
