# VIVE Tag Tracker

使用腕部 AprilTag 和 HTC VIVE 轨迹离线修复 L3 数据，并将 MANUS 骨架投影到左目视频。修复保留原始采样率，输出到独立目录。

## 安装

需要 Python 3.10 或更高版本。生成视频还需支持 `libx264` 的 FFmpeg。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
vive-tag --help
```

## 准备数据

1. 在左右腕 VIVE 顶部分别粘贴 ID 0 和 5 的 AprilTag 36h11，黑框边长 28 mm。可直接下载 [热敏 PDF](assets/labels/labels-print.pdf)、[A4 PDF](assets/labels/labels.pdf) 和 [粘贴指南](docs/sticker-installation.pdf)，或运行 `vive-tag labels --out output/labels` 生成素材。
2. 按 [L3 输入布局](docs/data-format.md) 准备同一条记录的原始 VIVE 三表、去畸变左目视频、内参、时间戳和 MANUS 骨架。修复还需要 action、state 和 meta。
3. 为去畸变左目指定外参文件。可直接使用包含 `T_head_rectified_camera` 的 JSON，或填写 [模板](configs/camera.example.json)。矩阵为 4×4 刚体变换，从去畸变左目坐标系到头部 VIVE，平移单位为米。默认读取工作目录下的 `configs/local.camera.json`，其他路径通过环境变量指定。

```bash
export VIVE_CAMERA_CONFIG=/path/to/left_camera_to_head_vive.json
```

## 修复腕部轨迹

```bash
# 单条记录
vive-tag repair /data/sessions/episode01 --out /data/export/episode01

# 批量修复并生成验收视频和报告
vive-tag repair-batch /data/sessions --out /data/review --workers 3 --with-review
```

默认输出双腕位姿、action、state、左右手 21 点世界坐标共六张 Parquet 表及更新后的 meta，并独立回读校验。使用原始输入和新输出目录，避免重复修正。更换输入或内参后请使用新目录，`--overwrite` 可能复用检测缓存。

- **安装方向**　标签中心位于腕部 VIVE 局部 Y 轴正向 31.5 mm。双腕反贴时加 `--flip-y`。批量参数应用于整个目录，安装方向不同的记录应分开处理。
- **遮挡与复核**　每腕至少需要一个有效视觉锚点。少于 10 个时标记为 `sparse_anchors`。长遮挡和追踪冻结会降低可靠性，建议用 `--with-review` 复核。

## 查看人手贴合

```bash
vive-tag fit-hands /data/sessions/episode01 --out /data/overlay/episode01
vive-tag fit-hands-batch /data/sessions/episode01 /data/sessions/episode02 --out /data/overlays
```

默认使用去畸变左目，输出叠加视频、25 点轨迹和统计摘要。原始鱼眼视频使用 `--camera-stream fisheye`，该模式单独估计外参，不支持 `--flip-y`。

## 开发与参考

[架构与修复算法](docs/architecture.md) · [数据格式](docs/data-format.md) · [贴标规范](docs/calibration.md) · [人手贴合](docs/hand-fitting.md) · [世界坐标](docs/world-points.md) · [排错与复验](docs/troubleshooting.md) · [开发与测试](CONTRIBUTING.md) · [MIT 许可](LICENSE)
