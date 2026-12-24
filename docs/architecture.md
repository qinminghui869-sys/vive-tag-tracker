# 系统架构与数据流

本文档描述 `vive-tag-tracker` 的代码分层、模块职责边界以及核心工作流的数据流向。

## 1. 分层架构

实现位于 `src/vive_tag_tracker/`，按“入口 → 编排 → 领域能力 → 基础内核”自顶向下分层：

```mermaid
flowchart TB
  CLI["cli<br/>命令行解析与分发"] --> PIPE["pipeline<br/>端到端业务编排"]
  CLI --> VIS

  PIPE --> TRK["tracking<br/>标签检测 / 姿态对齐 / 轨迹传播"]
  PIPE --> DATA["data<br/>L3 Parquet 读写与修复导出"]
  PIPE --> VIS["visualization<br/>视频渲染与标签打印"]
  PIPE --> REP["reporting<br/>质量诊断 / 回读校验 / 报告"]

  DATA --> HND["hands<br/>MANUS 刚体对齐与世界点"]
  VIS --> HND
  REP --> DATA
  REP --> HND

  TRK --> CORE["core<br/>配置 / SE(3) 几何 / DS 投影模型"]
  DATA --> CORE
  VIS --> CORE
  REP --> CORE
```

### 包职责一览

| 层级 / 包 | 核心模块 | 职责 |
| --- | --- | --- |
| `cli` | `__init__.py` | `vive-tag` CLI 参数解析、子命令路由与统一错误退出码（成功 `0`，预期异常 `2`） |
| `pipeline` | `repair.py`, `hand_overlay.py` | 高层流程编排：单条/批量原生修复（`repair`）、全视频 3D 人手贴合（`fit-hands`） |
| `tracking` | `detection.py`, `fisheye.py`, `cache.py`, `delta.py`, `mount.py`, `trajectory.py` | AprilTag 36h11 检测与 IPPE 求解、去畸变/双球视频观测缓存、外参对齐与位移增量传播 |
| `data` | `dataset.py`, `parquet.py`, `repair.py` | 去畸变相机参数与帧时间读取、Parquet 列替换/统计更新/回读校验、原生采样率六表修复导出 |
| `hands` | `rigid.py`, `world_points.py` | MANUS 25 节点手掌正交基刚体对齐（90/35 mm 通用外参）、21 关节点世界坐标生成 |
| `visualization` | `overlay.py`, `review.py`, `labels.py` | 25 点骨架叠加、左 25 点 / 右 21 点对比验收视频、50 × 40 mm 标签 PDF/PNG 生成 |
| `reporting` | `quality.py`, `checks.py`, `reports.py` | 帧级质量状态（`TAG_OBSERVED`/`VIVE_PROPAGATED`/`FROZEN`/`GAP`/`OUT_OF_RANGE`）、独立 SciPy 回读验证、Markdown/CSV/JSON 报告 |
| `core` | `config.py`, `geometry.py`, `fisheye.py` | 标签与检测默认阈值模板、SE(3) 刚体变换与插值、Double-Sphere (`ds`) / 针孔统一投影模型 |

> **向后兼容策略**：顶层遗留模块（`config.py`、`geometry.py`、`detection.py`、`dataset.py`、`hand_overlay.py`、`labels.py`）保留为 `sys.modules` 导入别名；所有新增代码应直接从分层子包导入。

## 2. 核心工作流

### 2.1 原生采样率 L3 修复（`repair` / `repair-batch`）

```mermaid
flowchart LR
  A["左目去畸变视频<br/>(headband_left_rgb_rectified)"] --> B["tracking.cache<br/>检测 ID 0/5 并可选缓存"]
  B --> C["tracking.delta<br/>对齐与位移增量传播"]
  C --> D["data.repair<br/>原生采样率更新 6 表与 meta"]
  C --> E["reporting.quality<br/>帧级质量诊断（--with-review）"]
  D --> F["visualization.review<br/>同步渲染对比视频（--with-review）"]
  D --> G["reporting.checks<br/>独立 SciPy SLERP 回读复算"]
  F --> G
  G --> H["reporting.reports<br/>验收报告与汇总（--with-review）"]
```

1. **标签检测与时间对齐**：读取 `calibrations/rectify_params.yaml` 去畸变针孔内参（等价于 `xi=alpha=0` 的 Double-Sphere 模型）与 `videos/chunk-000/observation.images.headband_left_rgb_rectified/episode_000000.mp4`，检测 ID `0`（左）与 `5`（右）的 28 mm 标签；`--with-review` 模式下原子写入 `diagnostics/detections.json`。
2. **双腕修复** 按下文的位移增量算法修复原生腕部轨迹，姿态独立对齐。
3. **六表导出** 同步双腕、`action` 和 `observation.state`，按同一组安装外参重建双手 21 点世界坐标。
4. **独立回读与可选视觉验收**：默认轻量模式下仅写出 6 张 Parquet 表与更新后的 `meta/`，并在内存中通过 `reporting.checks` 独立使用 SciPy `Slerp` 复算全部世界坐标；传入 `--with-review` 时，额外通过 `visualization.review` 渲染 `hand_fit.mp4`、`points_reprojection.mp4`、`comparison.mp4` 并执行逐帧视频解码校验。
5. **批处理容错**：`repair-batch` 并行执行单条修复；传入 `--with-review` 时汇总至根目录 `summary.csv`、`summary.json` 与 `report.md`，任一失败均返回非零退出码。

<a id="delta"></a>
#### 位移增量修复（`fixed_mount_v2`）

时间偏移固定为零。记 `T_A_B` 为从 B 到 A 的变换。[配置加载器](../src/vive_tag_tracker/core/config.py) 从本地 JSON 读取 `T_head_rectified_camera`，校验矩阵形状、有限值、正交性和旋转方向。该变换已包含去畸变旋转。该矩阵对应当前头戴安装方式，更换设备后需复核。

- `T_wrist_tag` 的平移为 (0, 0.0315, 0) m。正贴旋转为单位阵，反贴绕局部 Y 轴转 180°。反贴由清单或 `--flip-y` 指定。输出记录物理安装矩阵 `B_physical`，手部重建使用归一化后的 `B_wrist_tag`。MANUS 的 90/35 mm 参数独立。
- 可见时按 `T_world_head @ T_head_rectified_camera @ T_camera_tag @ inv(T_wrist_tag)` 得到腕部视觉位姿。每条记录每腕计算视觉旋转与 VIVE 旋转之差 `R_visual @ R_vive.T`，逐元素取中值后用 SVD 投影至 SO(3)。该旋转左乘原始姿态，位置单独补偿。

1. 若连续至少 100 ms 的腕部位姿完全相同，且随后恢复更新，则从重复段起点到末尾后约 45 ms 做位置线性插值和姿态 SLERP。未恢复的尾段保持原样。
2. 每个可见时刻计算偏移 $d_i=p_{Tag}(t_i)-p_{VIVE}(t_i)$，其中 $p_{Tag}$ 是从标签换算的腕部世界位置。剔除与偏移中值相距超过 120 mm 的观测，剩余偏移按轴做三点中值滤波。无可用锚点时返回 `UNANCHORED`。
3. 在腕部原始时间戳上计算 $p(t)=p_{VIVE}(t)+\operatorname{lerp}(d_i,d_{i+1},u)$，其中 $u=(t-t_i)/(t_{i+1}-t_i)$。首尾使用最近偏移，单锚点使用常量偏移。

有效锚点少于 10 个时记录 `sparse_anchors=true`。长时间遮挡仍依赖 VIVE。插值不能还原冻结期间的真实动作，建议结合 `freeze_intervals_s` 和验收视频复核。

### 2.2 全视频 3D 人手贴合（`fit-hands` / `fit-hands-batch`）

- 默认使用 `rectified` 去畸变针孔模型，传入 `--camera-stream fisheye` 使用双球模型。
- 取 `head_pose`、`left_wrist_pose`、`right_wrist_pose` 三路有限值时间交集裁剪首尾越界帧，避免断流外推漂移。
- 去畸变视频复用 `tracking.delta`，鱼眼视频沿用 `tracking.trajectory`，通过 `hands.rigid` 1:1 保留 MANUS 原始骨长贴合，导出 `hand_overlay_rgb.mp4`、`fitted_hand_trajectories.npz` 与 `summary.json`。

## 3. 工程安全不变量

- **源数据只读保护**：`repair` 与 `repair-batch` 均拒绝将输出目录指向源目录或其子/父目录，防止意外覆盖原始采集数据。
- **独立回读复验**：`reporting/checks.py` 与 `hands/world_points.py` 采用独立插值实现交叉校验全部 6 张表，确保无静默数值回退。
