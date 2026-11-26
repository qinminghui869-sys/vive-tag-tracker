# 数据约定

## 输入布局

当前适配 L3 分字段 Parquet 数据集，不是通用 LeRobot 转换器：

```text
dataset/
  data/chunk-000/episode_000000/
    observation.left_wrist_pose.parquet
    observation.right_wrist_pose.parquet
    observation.head_pose.parquet
    observation.hand_left_points.parquet
    observation.hand_right_points.parquet
    observation.images.headband_left_rgb_rectified.parquet
    observation.state.parquet
    action.parquet
  videos/chunk-000/observation.images.headband_left_rgb_rectified/
    episode_000000.mp4
  calibrations/rectify_params.yaml
  meta/
```

所有表使用秒级 `timestamp`。腕部与头部姿态字段为 `x,y,z,roll,pitch,yaw`；`action`、`observation.state` 的腕部字段使用 `left_wrist_`、`right_wrist_` 前缀。世界手点按同名前缀的 `_x,_y,_z` 三列处理，输入必须确认为世界坐标。局部骨架不能放入这些世界手点字段。

矫正相机内参支持 `rectify_params.yaml` 中的 `cameras.headband_left_rgb_rectified.intrinsics: [fx,fy,cx,cy]` 与 `resolution: [width,height]`，或顶层 `P1` 和 `resolution`。输入已经矫正，PnP 不再添加畸变参数。

优先使用矫正视频对应 Parquet 的逐帧时间戳。帧数不匹配时，需要 `calibrations/frame_mapping.parquet` 的连续 `frame_index` 与 `left_source_index`，将原始 `observation.images.headband_left_rgb.parquet` 时间戳映射至视频。不得直接用帧率替代采集时间。每段视频须有对应映射；当前实现不接受跨片段混合映射。

同一姿态流重复时间戳只在差异 ≤ 2 mm / 1° 时允许合并用于插值，原始输出行序不变；冲突重复值会报错。

## 输出与状态

| 阶段 | 主要输出 |
| --- | --- |
| `inspect` | 各片段的帧数、分辨率、时间映射、流缺失与重定位检查 |
| `detect` | 逐帧角点、PnP 接受或拒绝原因、设备相机/世界位姿、输入摘要 |
| `calibrate` | 带左右安装变换 `B` 和留出验证结果的配置 |
| `correct` | `correction.json`、左右轨迹及质量 Parquet |
| `rebuild` | 独立数据集副本、`vive_tag_tracker/<episode>/` 下的配置、处理清单与逐表质量 |
| `preview` | `overlay.mp4`、`comparison.rrd`、`trajectory_comparison.csv`、预览清单 |

质量包含 `state`、`source_state`、`anchored`、`segment`、`source_gap_s` 与 `anchor_distance_s`。`state` 区分标签支持、源轨迹传播、运动估计与无锚定；标签支持状态指可靠锚点支持的时刻，不代表每一个输出点都是独立光学测量。

源缺口 ≤ 50 ms 正常插值；更长双端缺口允许运动估计。单端最多外推 0.5 s，之后保持该估计位姿，持续标为运动估计。无有效源轨迹不能凭空生成可靠位姿。锚点首尾外传播不设置精度承诺，距离最近锚点的时间会记录在质量表中。

## 重建保证与范围

- 六类目标文件使用同一矫正轨迹，按各自时间戳采样；腕部输出使用设备几何原点。
- 世界手点只应用世界修正 `A`；原有 null/NaN 缺失值保留，不生成缺失骨架。
- 视频、局部骨架、屈指和其他字段复制保留。目标表保持行数、行序、时间戳、Arrow 字段类型与元数据。
- 更新已有统计中的目标维度、数据集大小与文件数；没有的元数据文件不凭空推断生成。
- 暂存目录内完成验证，成功后同文件系统原子重命名；失败清理暂存目录。
- 校验未修改文件摘要、目标表回读结果和源文件摘要；禁止覆盖已有输出或把目标目录放进源数据集。
- 一次重建只矫正一个指定片段，其余片段完整复制。请为各片段使用不同输出目录，不要把上次重建输出作为下一次输入。

`complete=true` 要求被处理片段的所有目标时间点均已锚定且有输出。它不代表整个多片段数据集完成矫正，也不代表缺失手点已补齐，更不代表达到某个定位精度。
