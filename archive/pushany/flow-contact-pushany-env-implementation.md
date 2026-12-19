# 5.3 第三步：PushAnyContactEnv 通用 gym 环境

日期：2026-12-11。性质：**已实现功能与验收记录**。对应 [5.3 阶段目标](flow-contact-5.3-goals.md) 的第三步；浏览器接入、逐点响应采集和 contact 训练仍是后续步骤。

## 1. 已实现内容

入口为 [pushany_env.py](../../pushany_env.py)，不修改 `.venv` 内的第三方 `gym-pusht`，也不影响旧 `PushTEnv`。

- 读取 `ShapeAsset` 的凸分解，创建一个 Pymunk dynamic body 和多个凸 collision shape；所有 shape 共享同一个质量、惯量和刚体姿态。
- 保持统一的圆形 kinematic 工具、位置 PD、`dt=0.01`、30 Hz、无墙和零接触摩擦设定。
- `reset` 显式设置物体／工具／目标姿态并清零速度、力、轨迹和接触日志，不调用隐藏的物理步。
- `state` observation 为 `[tool_x, tool_y, object_x, object_y, object_angle]`。
- `environment_state_agent_pos` 的 `environment_state` 是当前外部区域的 256 个合法候选世界坐标，形状固定为 `[512]`；不依赖凸分解块数量。
- 支持 `pixels`、`rgb_array` 和 `human` 渲染；目标与 coverage 使用完整外环／内孔区域，凸分解只用于物理碰撞。
- 每个物理子步记录物体／工具完整状态和接触事件，支持保存控制步轨迹、子步轨迹和接触数组。
- `coverage()` 对当前完整材料区域与目标完整材料区域求面积交，并限制到 `[0,1]`。
- info 中记录当前 pose、工具状态、coverage、接触数、ShapeAsset 几何／采样哈希和当前 `exterior_only` 策略。

当前环境只支持 ShapeAsset 已标记可用的外部 256 候选。孔洞区域候选仍保存在资产中，但不会因为构造环境而自动启用孔内工具。

## 2. 直接运行

```python
from flow_contact_pushany_import import import_shape
from pushany_env import PushAnyContactEnv

asset = import_shape("examples/pushany_inputs/ring.svg").asset
env = PushAnyContactEnv(asset, obs_type="state", render_mode="rgb_array")
observation, info = env.reset(seed=0)

# action 是工具圆心的世界坐标目标；当前无墙，不会被裁剪到 0–512。
observation, reward, terminated, truncated, info = env.step([220, 220])
frame = env.render()                         # [680, 680, 3]
env.save_episode("runs/pushany-episode.npz")
env.close()
```

也可以直接传保存后的 ShapeAsset 目录：

```python
env = PushAnyContactEnv("runs/pushany-import-ring-v1", render_mode="rgb_array")
```

`reset(options=...)` 支持 `object_pose`、`tool_pose`、`goal_pose`，三者都是 `[x, y, angle]`。工具初始圆形与物体重叠会立即报错，不通过隐式推进来“解决”重叠。

## 3. 几何与 coverage 合同

物理和几何使用同一个资产，但职责不同：

| 用途 | 数据 |
|---|---|
| Pymunk 碰撞 | `asset.convex_parts`，每块绑定到同一 dynamic body |
| coverage | `asset.rings` 构造完整带孔 Polygon |
| 模型候选 | `asset.points_local`，当前外部区域独立生成的 256 点 |
| 几何预览 | `asset.boundary_points_local` 和完整 rings |

因此孔洞不会在碰撞或 coverage 中被填实；Pymunk 的内部三角／凸块接缝也不作为模型候选点。目标姿态可以包含平移和旋转，coverage 直接在世界坐标中计算。

## 4. 验收

新增 [11 项环境测试](../../tests/test_pushany_env.py)，覆盖：

- ShapeAsset 目录加载、凸块／质量／惯量和无墙检查；
- state、candidate、pixel observation 合同；
- 无隐藏 reset 积分、控制步／物理子步时钟和 Gymnasium 五元组；
- 凹形工具接触与实际刚体位姿变化；
- 带孔 coverage、目标姿态和 `[0,1]` 截断；
- reset 选项、轨迹保存、接触列和 reset 后日志清空。

本机环境测试 11 项通过；和既有几何、导入、查询、lookup、浏览器测试合计 **123 项通过**。当前测试只验证环境可运行和接口语义，不代表任何学习模型已经对任意形状泛化。

## 5. 当前边界与下一步

环境的局部动作直接把工具放在调用方给定的合法预接触位置，尚未实现从任意实际工具位置出发的换边／退离路径。`human` 浏览器入口还没有 ShapeAsset 上传和切换逻辑；旧 PushT web 入口仍只服务旧 T／响应库。

ShapeAsset 导入和 `PushAnyContactEnv` 已接入独立 [PushAny 浏览器入口](flow-contact-pushany-web-implementation.md)：先预览、确认材料区域和 256 候选，再在安全 reset 边界应用新环境，清空旧状态并支持手动推动。
