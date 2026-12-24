# 数据格式与协议规范

本项目面向 L3 分字段 Parquet 数据集（非通用 LeRobot 转换器），本文档规定输入布局、`repair` 增量输出协议及质量状态语义。

## 1. 输入数据集布局

```text
dataset/
├── data/chunk-000/episode_000000/
│   ├── observation.head_pose.parquet
│   ├── observation.left_wrist_pose.parquet
│   ├── observation.right_wrist_pose.parquet
│   ├── observation.hand_skeleton.parquet                      # MANUS 原始 50 节点（左右各 25）
│   ├── observation.images.headband_left_rgb.parquet           # 左目鱼眼逐帧时间戳（fit-hands fisheye / frame_mapping 使用）
│   ├── observation.images.headband_left_rgb_rectified.parquet # 去畸变左目逐帧时间戳（repair / fit-hands rectified 使用）
│   ├── observation.state.parquet
│   └── action.parquet
├── videos/chunk-000/
│   ├── observation.images.headband_left_rgb/episode_000000.mp4
│   └── observation.images.headband_left_rgb_rectified/episode_000000.mp4
├── calibrations/
│   ├── rectify_params.yaml                                    # 去畸变针孔内参（repair / fit-hands rectified 使用）
│   └── frame_mapping.parquet                                  # 可选：去畸变视频与原始时间戳帧数不一致时用于显式映射
└── meta/
    ├── calibrations.jsonl                                     # 含双球鱼眼 cam0 内参（fit-hands fisheye 使用）
    ├── info.json
    └── episodes_stats.jsonl
```

### 基础字段与同步约定

- **时间与位姿**：所有表使用秒级 `timestamp`。腕部与头部姿态字段为 `x, y, z, roll, pitch, yaw`（米、度）；`action` 与 `observation.state` 中使用 `left_wrist_`、`right_wrist_` 前缀。
- **相机内参**：
  - 去畸变流（`repair` / `repair-batch` / `fit-hands --camera-stream rectified`）：读取 `calibrations/rectify_params.yaml` 中的 `cameras.headband_left_rgb_rectified.intrinsics: [fx, fy, cx, cy]` + `resolution`，或顶层 `P1` + `resolution`（无畸变）。
  - 鱼眼流（`fit-hands --camera-stream fisheye`）：读取 `meta/calibrations.jsonl` 中 `ego_headband.camera-camchain.cam0` 的 Double-Sphere (`ds`) 参数 `[xi, alpha, fx, fy, cx, cy]`。
- **逐帧时间映射**：优先使用去畸变视频对应 Parquet 的逐帧时间戳；若帧数不匹配，自动读取 `calibrations/frame_mapping.parquet`（连续 `frame_index` 与 `left_source_index`）映射至原始图像时间戳，禁止用帧率替代采集时间。

---

## 2. `repair` / `repair-batch` 增量输出协议

`repair` 输出为**增量目录**，需配合原始 L3 session 使用。**默认仅输出 L3 增量交付文件**（可直接合回数据集）；传 `--with-review` 时额外输出验收与诊断产物（无需合入 L3 数据集）：

```text
out/
├── data/chunk-000/episode_000000/     # 【默认输出 · L3 交付】6 张更新后的增量 Parquet 表
├── meta/                              # 【默认输出 · L3 交付】覆盖更新原 L3 已有元数据
│   ├── info.json                      # 补充点表特征声明、tracker_offset_s 与 B_wrist_tag
│   └── episodes_stats.jsonl           # 更新 4 张腕部相关表与 2 张点表统计
├── diagnostics/                       # 【仅 --with-review 生成，无需合入 L3】
│   ├── detections.json                # AprilTag 检测缓存
│   ├── trajectories.npz               # 固定外参与轨迹修正结果（dt、world_camera、两侧原生时间戳/A/B 及视频帧 status）
│   ├── quality.parquet                # 左目视频逐帧质量表（仅下游需过滤 FROZEN/GAP 时按需留存）
│   ├── metrics.json                   # 机器可读指标与回读校验结果
│   └── frame_*.jpg                    # 关键对比抽帧
├── videos/                            # 【仅 --with-review 生成，无需合入 L3】
│   ├── hand_fit.mp4                   # 25 点标签贴合视频
│   ├── points_reprojection.mp4        # 回读 21 点世界坐标重投影视频
│   └── comparison.mp4                 # 左 25 点 / 右 21 点同步对比视频
└── report.md                          # 【仅 --with-review 生成，无需合入 L3】
```

> 批处理 `repair-batch` 默认仅在每个 session 子目录生成 `data/` 与 `meta/`，可直接与原 L3 目录合并；传 `--with-review` 时额外在输出根目录生成 `summary.csv`、`summary.json`、`report.md`。

### 六张增量 Parquet 表

| Parquet 表（`.parquet`） | 时间轴与更新范围 |
| --- | --- |
| `observation.left_wrist_pose`、`observation.right_wrist_pose` | 保持各自原始采样时间轴，更新 `x, y, z`（米）与 `roll, pitch, yaw`（度） |
| `action`、`observation.state` | 保留全部原有列，仅更新 `left_wrist_` 与 `right_wrist_` 前缀的 12 个位姿分量 |
| `observation.hand_left_points`、`observation.hand_right_points` | 保持骨架原始 `timestamp` 与 `episode_index`，写入 21 × 3 个 `float32` 世界坐标（详见 [docs/world-points.md](world-points.md)） |

- **样本匹配规则**：更新 `action` 与 `observation.state` 时，优先选取 6 个原始分量完全一致且时间最接近的腕部样本；未匹配行直接按本行时间戳应用世界修正，并在报告中记录未匹配行数。
- **帧级质量表（`diagnostics/quality.parquet`，`--with-review` 模式）**：与左目视频逐帧对齐，包含 `timestamp`、`tracker_time`、`left`、`right` 及两侧 `*_anchor` 布尔列。状态枚举：
  - `TAG_OBSERVED`：存在有效 AprilTag 内点观测
  - `VIVE_PROPAGATED`：根据 VIVE 位移和插值偏移估计
  - `FROZEN`：头部或腕部连续 ≥ 100 ms 位姿完全不变
  - `GAP`：VIVE 插值间隔 > 30 ms
  - `OUT_OF_RANGE`：超出 VIVE 有效时间范围
