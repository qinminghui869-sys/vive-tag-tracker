# VIVE Tag Tracker

基于顶部单张 AprilTag 与 HTC VIVE 轨迹融合的**离线腕部轨迹矫正**及**整段鱼眼 RGB 视频 3D 人手（MANUS）贴合**工具包。

## 核心能力

1. **全视频 3D 人手贴合（`fit-hands` / `fit-hands-batch`）**：以 Double-Sphere (`ds`) 左目鱼眼视频中可见 AprilTag 帧为锚点，结合头/腕 VIVE 闭环自标定与 SLERP 残差传播，自动补齐遮挡与翻腕帧，并基于**不依赖个体的通用外参**将 MANUS 25 节点人手骨架贴合至整段 RGB 视频。
2. **腕部轨迹矫正与数据集重建（`detect` → `calibrate` → `correct` → `rebuild`）**：按严格验证协议离线矫正 L3 分字段 Parquet 数据集中的腕部轨迹，输出可溯源质量表与独立数据集副本。
3. **顶部贴纸生成（`labels`）**：一键导出 50 × 40 mm 实际尺寸单页热敏打印与 A4 裁切 PDF。

## 安装

需要 Python 3.10 及以上版本与 `ffmpeg`：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .            # 核心功能（含 fit-hands 与轨迹矫正）
pip install -e '.[preview]' # 可选：启用 Rerun 3D 预览
vive-tag --help
```

## 顶部标签安装规范

每侧 VIVE 追踪器顶部仅贴一张 AprilTag 36h11 标签（无支架），详见[中文粘贴操作指南（PDF）](docs/sticker-installation.pdf)与[安装标定说明](docs/calibration.md)：

| 设备 | AprilTag 36h11 ID | 黑框边长 | 整张贴纸尺寸 | 打印素材 |
| --- | :---: | :---: | :---: | --- |
| 左手 | `0` | `28 mm` | `50 × 40 mm` | [单张贴纸 PDF](assets/labels/labels-print.pdf) / [A4 裁切 PDF](assets/labels/labels.pdf) |
| 右手 | `5` | `28 mm` | `50 × 40 mm` | 同上 |

坐标系约定：`+X` 朝标签印刷左方，`+Y` 垂直离开手背向上，`+Z` 朝手指方向。

## 快速开始：全视频 3D 人手贴合

使用通用外参将 MANUS 25 节点骨架贴合到左目鱼眼视频（默认按三路 VIVE 流的有效时间交集自动裁剪首尾越界帧，避免断流外推漂移）：

```bash
# 单条数据运行（自动检测 AprilTag 或通过 --detections 复用已有检测）
vive-tag fit-hands /path/to/L3-001-episode \
  --out /path/to/output/hand_fit_L3-001 \
  --dy-mm 90.0 --d-mcp-mm 35.0 --norm-mid-mm 80.0

# 多条数据并行批处理
vive-tag fit-hands-batch /path/to/ep1 /path/to/ep2 /path/to/ep3 \
  --out /path/to/output_root \
  --workers 4
```

### 默认通用外参（跨采集员免单独量尺）

| 参数 | 默认值 | 物理含义 |
| --- | :---: | --- |
| `--dy-mm` | `90.0` | 顶部 AprilTag 黑框中心上表面沿 `-Y` 垂直下移至中指掌骨轴心的距离 |
| `--d-mcp-mm` | `35.0` | 中指 MCP 掌指关节（`node11`）沿中指掌骨往手腕后退至 VIVE 垂足的固定距离 |
| `--norm-mid-mm` | `80.0` | 通用带套中指指骨归一化基准长度（自动消除 MANUS 个体标定膨胀偏差） |

详细几何原理、双人实测推导与输出字段说明见 [docs/hand-fitting.md](docs/hand-fitting.md)。

## 腕部轨迹矫正与 L3 数据集重建

适用于已完成安装外参测量与独立标定录制的 L3 矫正数据集，详细字段与校验规则见 [docs/data-format.md](docs/data-format.md)：

```bash
vive-tag init-config --out configs/local.json
vive-tag labels --config configs/local.json --out output/labels
vive-tag inspect /path/to/dataset --config configs/local.json --out output/inspection.json

# 1. 标定固定安装变换 B
vive-tag detect /path/to/calib/data/chunk-000/episode_000000 \
  --config configs/local.json --out output/calib-detections.json
vive-tag calibrate /path/to/calib/data/chunk-000/episode_000000 \
  --config configs/local.json --observations output/calib-detections.json \
  --out configs/calibrated.json

# 2. 矫正、重建独立副本与预览
EPISODE=/path/to/dataset/data/chunk-000/episode_000000
vive-tag detect "$EPISODE" --config configs/calibrated.json --out output/detections.json
vive-tag correct "$EPISODE" --config configs/calibrated.json \
  --observations output/detections.json --out output/correction
vive-tag rebuild --correction output/correction/correction.json --out /path/to/rebuilt-dataset
vive-tag preview --correction output/correction/correction.json \
  --observations output/detections.json --out output/preview
```

## 项目结构

```text
src/vive_tag_tracker/
  hand_overlay.py     # 鱼眼 AprilTag + VIVE 闭环自标定与 3D 人手通用外参贴合
  detection.py        # AprilTag 36h11 解码与平面 IPPE PnP 求解
  calibration.py      # 固定安装变换 B 标定与留出验证
  correction.py       # 锚点构建与 SE(3) 轨迹矫正
  geometry.py         # SE(3) 插值、分段重置与姿态转换
  dataset.py          # L3 分字段 Parquet 与内参读取
  rebuild.py          # 独立数据集原子重建与摘要校验
  preview.py          # 视频叠加与 Rerun 轨迹对比导出
  labels.py           # 50 × 40 mm 实尺标签 PDF/PNG 生成
  cli.py              # vive-tag 统一命令行入口
configs/              # 未标定安装配置模板
assets/labels/        # 顶部贴纸打印文件
docs/                 # 粘贴指南、标定规范、数据约定与人手贴合文档
tests/                # 几何、检测、人手贴合、同步与重建单元测试
```

## 开发与校验

```bash
pip install -e '.[dev]'
pytest -q
ruff check src tests
```

贡献规范见 [CONTRIBUTING.md](CONTRIBUTING.md)，项目采用 [MIT License](LICENSE)。
