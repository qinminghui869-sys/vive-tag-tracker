# 排错与复验指南

## 常见状态与错误排查

| 现象 / 状态码 | 原因说明 | 建议处理方式 |
| --- | --- | --- |
| `Camera calibration missing` | 未找到左目外参文件 | 检查 `VIVE_CAMERA_CONFIG` 或工作目录下的 `configs/local.camera.json` |
| `sparse_anchors` | 单腕仅有 1 至 9 个有效锚点 | 复核长遮挡和首尾轨迹 |
| `UNANCHORED` 或可用观测过少 | 单侧整段缺少有效 AprilTag 锚点 | 检查标签 ID（左 `0` / 右 `5`）、贴装平整度、双球/去畸变相机内参及严重遮挡；批处理单条报错详情见输出根目录 `summary.json` |
| `FROZEN` | 头部或对应腕部 VIVE 连续 ≥ 100 ms 位姿完全相同 | 画面保留估计并标注 `FROZEN`，不代表真实静止运动，训练过滤时请结合 `diagnostics/quality.parquet` |
| `GAP` | VIVE 采样插值间隔超过 30 ms | 检查原始 VIVE 丢帧或无线干扰；对应时间段在 `report.md` 列出视频秒区间 |
| `OUT_OF_RANGE` | 视频帧超出 VIVE 有效时间范围 | `repair` 保留原始视频帧并隐藏对应骨架；`fit-hands` 默认按三路 VIVE 交集裁剪首尾越界帧 |
| 视频帧数与左目时间戳行数不一致 | 视频编码帧数与 `observation.images.headband_left_rgb_rectified.parquet` 不匹配 | 优先使用去畸变 Parquet 时间戳，帧数不同时自动读取 `calibrations/frame_mapping.parquet` 映射；若仍失败请排查采集同步 |
| 已有输出目录拒绝写入 / 映射版本不匹配 | 输出目录缺少完成标记或由旧版点映射生成 | 更换全新输出目录重跑，或显式传入 `--overwrite` |

## 缓存复用与并发注意事项

- **默认轻量导出（无需 FFmpeg 渲染）**：`repair` / `repair-batch` 默认仅输出 6 张 Parquet 表与更新后的 `meta/info.json`、`meta/episodes_stats.jsonl`，跳过 `diagnostics/`、`videos/` 与 `report.md`（仍执行 6 张表的独立回读复算校验）。如需视觉验收视频与诊断表，请显式传入 `--with-review`。
- **复用检测并重跑拟合/渲染**：在 `--with-review` 模式下对已有输出目录传 `--overwrite`，会保留 `diagnostics/detections.json` 检测缓存，重新执行轨迹拟合、六表导出、渲染与回读检查。
- **彻底重跑**：更换输入数据、相机内参或标签黑框尺寸时，**必须使用新的输出目录**，避免复用过期的检测缓存。
- **并发写保护**：不要让多个进程同时写入同一个输出目录。

## 可选外部 Rerun 查看器（`open_manus.py`）

仓库根目录的 `open_manus.py` 仅作为本地交互式查看辅助脚本，依赖外部 `vive_correct` 包，不参与本项目任何点表或轨迹计算：

```bash
PYTHONPATH=/path/to/vive_repair python open_manus.py /path/to/episode_000000
```

运行后将在 `outputs/manus/` 生成视图数据并自动拉起 Rerun。
