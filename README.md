# VIVE Tag Tracker

基于顶部单张 AprilTag 与 HTC VIVE 闭环融合的**离线腕部轨迹修复**、**L3 数据集增量导出**与**全视频 3D 人手（MANUS）贴合**工具包。

## 功能总览

统一通过 `vive-tag` CLI 提供三项能力（前两项默认均基于左目去畸变视频，可独立运行）：

| 命令 | 输入 | 输出（相对 `--out`） |
| --- | --- | --- |
| `repair` / `repair-batch` | 单条 L3 session 或包含多条 session 的父目录；除公共输入外，还需 `action.parquet`、`observation.state.parquet`、`meta/info.json`（及可选 `meta/episodes_stats.jsonl`） | **默认轻量导出**：每条写入 6 张增量 Parquet 表（修复双腕位姿、`action`/`state` 双腕列、双侧 21 点世界坐标）及更新后的 `meta/`，并自动执行独立回读校验；加 `--with-review` 额外产出诊断表、对比视频与验收报告 |
| `fit-hands` / `fit-hands-batch` | 单条或多条 L3 session（可选同视频流检测缓存）；默认去畸变左目，原始鱼眼传 `--camera-stream fisheye` | `hand_overlay_rgb.mp4`、`fitted_hand_trajectories.npz`（25 点相机坐标/像素/位姿/状态）、`summary.json`；批处理另写 `batch_manifest.json` |
| `labels` | 内置 28 mm 配置或 `--config` JSON（无需采集数据，输出目录须不存在） | `labels-print.pdf`（50 × 40 mm）、`labels.pdf`（A4）、`left_id0.png`、`right_id5.png`、`manifest.json` |

**公共输入（每条 L3 session 下）**：
- 视频与内参：`videos/chunk-000/observation.images.headband_left_rgb_rectified/episode_000000.mp4`、`calibrations/rectify_params.yaml`。
- 数据表（`data/chunk-000/episode_000000/`）：`observation.images.headband_left_rgb_rectified.parquet`、`observation.head_pose.parquet`、`observation.left_wrist_pose.parquet`、`observation.right_wrist_pose.parquet`、`observation.hand_skeleton.parquet`（帧数不符时自动读取 `calibrations/frame_mapping.parquet` 与原始左目时间戳表）。

## 安装

需要 **Python ≥ 3.10**（使用 `fit-hands` 或 `repair --with-review` 视频编码时需含 `libx264` 的 **FFmpeg**）：

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
vive-tag --help
```

## 顶部标签规范

每侧 VIVE 顶部贴一张 AprilTag 36h11 标签（无支架），左手 **ID `0`**、右手 **ID `5`**，黑框 **28 mm**、整纸 **50 × 40 mm**。坐标系：`+X` 朝标签印刷左方，`+Y` 垂直手背向上，`+Z` 朝手指方向。

- 打印素材：[单张热敏 PDF](assets/labels/labels-print.pdf) · [A4 裁切 PDF](assets/labels/labels.pdf) · [中文粘贴操作指南（PDF）](docs/sticker-installation.pdf) · [贴标与打印规范](docs/calibration.md)

## 快速开始

### 1. 原生采样率 VIVE 修复与六表导出（推荐用于 L3 训练数据）

默认使用 [Tag 锚点与 VIVE 位移增量](docs/architecture.md#delta)。请使用同一条记录的原始腕部表和已对时的去畸变左目视频，每侧至少需要 10 帧标签观测。升级后请使用新输出目录，避免复用旧轨迹。

```bash
# 批量处理（默认轻量导出：仅 6 表 + meta/，跳过 results 与 --out）
vive-tag repair-batch /path/to/L3_sessions --out /path/to/export --workers 3

# 单条修复（默认轻量导出）
vive-tag repair /path/to/L3_sessions/L3-001-episode --out /path/to/export/L3-001-episode

# 完整验收模式（额外生成 diagnostics/、comparison.mp4 与 report.md）
vive-tag repair-batch /path/to/L3_sessions --out /path/to/results --workers 3 --with-review
```

- 轻量模式无需 FFmpeg；`--with-review` 模式重复运行可自动复用检测缓存，加 `--overwrite` 重新拟合与渲染（更换输入、内参或标签尺寸请换新输出目录）。

### 2. 全视频 3D 人手贴合

采用跨人守恒的通用刚体外参（1:1 保留 MANUS 原始骨长，默认 `--dy-mm 90.0 --d-mcp-mm 35.0`），按三路 VIVE 交集自动裁剪首尾越界帧，详见 [docs/hand-fitting.md](docs/hand-fitting.md)：

```bash
vive-tag fit-hands /path/to/L3-001-episode --out /path/to/out/hand_fit_L3-001
vive-tag fit-hands-batch /path/to/ep1 /path/to/ep2 --out /path/to/out_root --workers 4
```

### 3. 生成顶部标签素材

```bash
vive-tag labels --out output/labels
```

## 项目结构与文档

```text
src/vive_tag_tracker/
├── cli/            # vive-tag 命令行入口
├── pipeline/       # 业务编排（repair、hand_overlay）
├── tracking/       # AprilTag 检测、闭环自标定与轨迹传播
├── data/           # 去畸变流读取、Parquet 工具与原生修复导出
├── hands/          # MANUS 刚体对齐与 21 点世界坐标转换
├── visualization/  # RGB 叠加、对比验收视频与标签 PDF
├── reporting/      # 帧级质量诊断、独立回读校验与报告
└── core/           # 默认阈值、SE(3) 几何与 Double-Sphere 投影
```

| 文档 | 内容 |
| --- | --- |
| [架构与数据流](docs/architecture.md) | 8 层包架构、模块职责边界、工作流数据流与安全不变量 |
| [数据格式与协议](docs/data-format.md) | L3 输入布局、`repair` 增量六表、可选验收产物与质量状态 |
| [3D 人手贴合规范](docs/hand-fitting.md) | 通用刚体外参推导、轨迹修复方法与输出字段 |
| [MANUS 世界坐标约定](docs/world-points.md) | 21 关节点世界坐标变换、SLERP 插值与缺失值规则 |
| [标签粘贴与打印规范](docs/calibration.md) | 物理安装规范、热敏打印设置与采集建议 |
| [排错与复验指南](docs/troubleshooting.md) | 常见状态码（`UNANCHORED`/`FROZEN`/`GAP`）与故障排查 |

## 开发与校验

```bash
pip install -e '.[dev]'
ruff check . && ruff format --check . && pytest -q && python -m build
```

贡献规范见 [CONTRIBUTING.md](CONTRIBUTING.md)，许可证为 [MIT License](LICENSE)。
