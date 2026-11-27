# VIVE Tag Tracker

使用顶部 AprilTag 校准 HTC VIVE Ultimate Tracker，并离线重建 L3 格式的腕部轨迹。相机输入为 `observation.images.headband_left_rgb_rectified`；标签不可见时，根据可靠标签锚点与 Vive 相对运动补齐轨迹。

每台设备只贴一张标签，无支架。项目包含标签打印、安装标定、视频检测、轨迹矫正、完整数据集副本重建和可视化工具。

## 标签安装

[标签粘贴操作指南（PDF）](docs/sticker-installation.pdf)：先确认手指方向和左右设备，再按图粘贴。

| 设备 | AprilTag 36h11 ID | 黑框边长 | 整张贴纸尺寸 |
| --- | --- | --- | --- |
| 左手 | 0 | 28 mm | 50 × 40 mm |
| 右手 | 5 | 28 mm | 50 × 40 mm |

标签居中粘贴在已测量的 **50 × 40 mm 顶部平坦区域**。纸张完整保留一模块白边，不跨圆角，不覆盖按键、指示灯或摄像头视场。整张贴纸与平坦区域同尺寸，图案和文字内容四周额外留 2.5 mm 空白。右侧文字区印有“左 / 右”和 ID，与标签白边分开。

标签机使用[单张贴纸 PDF](assets/labels/labels-print.pdf)：每页一张，页面为 **50 × 40 mm**。在打印软件中设置同尺寸纸张，按 **100% / 实际大小**打印，关闭裁边、自动缩放与重新生成二维码。也可导入 `left_id0.png`、`right_id5.png`，将整图尺寸设为 50 × 40 mm。

普通 A4 打印使用[带裁切标记的 PDF](assets/labels/labels.pdf)，按实际大小打印并核对 50 mm 标尺。两种文件使用同一贴纸排版。打印后必须量得黑框 28 mm；详细设置见[中文粘贴指南](docs/calibration.md)。

设备原点为外壳包围盒中心，不含可拆底座；+Y 离开手背，+Z 朝手指，+X 按右手系定义为左向。标签中心不等于设备原点，必须测量二者的固定关系。

## 安装

需要 Python 3.10 或更新版本。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[preview]'
vive-tag --help
```

不需要 Rerun 时安装 `pip install -e .`，运行预览时添加 `--no-rrd`。

## 使用

```bash
vive-tag init-config --out configs/local.json
vive-tag labels --config configs/local.json --out output/labels
vive-tag inspect /path/to/dataset --config configs/local.json --out output/inspection.json
```

先按[安装与标定说明](docs/calibration.md)填写标签四角、相机外参、姿态约定与同步参数，再处理独立标定片段：

```bash
vive-tag detect /path/to/calibration/data/chunk-000/episode_000000 \
  --config configs/local.json --out output/calibration-detections.json
vive-tag calibrate /path/to/calibration/data/chunk-000/episode_000000 \
  --config configs/local.json --observations output/calibration-detections.json \
  --out configs/calibrated.json
```

对目标片段使用标定后的配置重新检测，然后矫正、重建和预览：

```bash
EPISODE=/path/to/dataset/data/chunk-000/episode_000000
vive-tag detect "$EPISODE" --config configs/calibrated.json --out output/detections.json
vive-tag correct "$EPISODE" --config configs/calibrated.json \
  --observations output/detections.json --out output/correction
vive-tag rebuild --correction output/correction/correction.json --out /path/to/rebuilt-dataset
vive-tag preview --correction output/correction/correction.json \
  --observations output/detections.json --out output/preview
```

`rebuild` 复制整个源数据集，并只矫正指定片段；其余片段保持原样，不标记为已矫正。输出目录必须不存在，且不能位于源数据集内。每次处理都从原始数据开始。

无标签的测试数据可在 `detect` 和 `correct` 中使用 `--diagnostic`，验证读取、同步和重建；诊断副本保留原始目标字段，`complete` 始终为 `false`。

## 矫正与质量

源 Vive 位姿为 `S(t)`，设备几何系到源局部系的固定变换为 `B`，标签提供设备世界位姿 `V(tᵢ)`：

```text
P(t) = S(t) B
A(tᵢ) = V(tᵢ) P(tᵢ)⁻¹
T_corrected(t) = A(t) P(t)
```

锚点间对 `A` 的平移线性插值、旋转 SLERP；首尾沿最近锚点传播源轨迹。跟踪重定位后重新分段，不跨坐标重置插值。世界手点只应用 `A`，不额外应用 `B`。

顶部单标签可以估计六自由度位姿，但手腕翻转、遮挡、距离较远或标签接近侧视时会降低可观测性。单平面多解未消除的观测不作为锚点。输出覆盖率不等于实测精度；质量表分别记录标签支持、Vive 传播、运动估计和无锚定状态。只有左右设备所有目标时间点都有有效输出和本段锚定，才判定完整。

当前仓库提供合成测试与数据一致性检查，不包含实物标定结果或真实贴标精度承诺。详细字段和输出见[数据约定](docs/data-format.md)。

## 项目结构

```text
src/vive_tag_tracker/  检测、标定、矫正与重建
configs/              未标定安装配置示例
assets/labels/        唯一顶部标签打印材料
ci/                   GitHub Actions 配置模板
docs/                 安装标定与数据约定
tests/                几何、检测、同步及重建测试
```

开发检查与贡献方式见 [CONTRIBUTING.md](CONTRIBUTING.md)。代码采用 [MIT License](LICENSE)。
