# MANUS 21 关节点世界坐标约定

实现位于 `src/vive_tag_tracker/hands/world_points.py`，由 `vive-tag repair` / `repair-batch` 自动调用并导出至增量输出目录。

## 1. 节点选择与输出格式

- 从每侧 MANUS 25 节点骨架中选取 **21 个关节点**，索引为：`0, 1–4, 6–9, 11–14, 16–19, 21–24`（右手节点在 `observation.hand_skeleton.parquet` 中索引偏移 `+25`）。
- 输出至 `observation.hand_left_points.parquet` 与 `observation.hand_right_points.parquet`，保留骨架原始 `timestamp`、`episode_index` 及行序，包含 21 × 3 个 `float32` 世界坐标列（单位：米，OpenVR `TrackingUniverseStanding` 世界坐标系）。
- 同时更新 `meta/info.json`（含 `tracker_offset_s` 与 `B_wrist_tag`）与 `meta/episodes_stats.jsonl`。

## 2. 坐标变换流程

1. **掌骨正交基与 90/35 mm 刚体外参**：以原始 25 节点构建掌骨正交基，应用与 `hand_fit.mp4` 一致的 90/35 mm 通用刚体外参将骨架映射至 Tag 坐标系，再按上述顺序选取 21 个关节点。
2. **腕部外参映射**：左乘已归一化的固定安装变换（局部 Y 轴正向 31.5 mm） `B_wrist_tag`，变换至修复后的 VIVE 腕部局部系。
3. **世界位姿变换**：按骨架时间 `t + tracker_offset_s` 插值查询修复后的腕部世界位姿，将 21 点变换至 OpenVR 世界坐标系。

## 3. 位姿插值与有效性规则

- **欧拉角约定**：`roll, pitch, yaw` 单位为度，旋转顺序为 $R_z(\text{yaw})\,R_y(\text{pitch})\,R_x(\text{roll})$。
- **重复时间戳**：同一时间戳取原始最后一行。
- **插值方式**：平移采用线性插值，旋转采用最短路径四元数 SLERP。
- **缺口与越界**：插值区间超过 `0.03 s`（30 ms）或超出腕姿有效时间范围时输出 `NaN`。训练阶段应按有限值过滤无效行。

## 4. 视觉验收一致性说明（`--with-review`）

在 `--with-review` 生成的对比视频 `videos/comparison.mp4` 中，左图在图像时刻对原始骨架插值后变换（25 点），右图从磁盘回读 21 点世界坐标表后再插值投影。“先插值再变换”与“先变换再插值”在快速运动时存在极小理论差异，验收报告会给出共同可投影关节点的像素偏差中位数与 P95 以量化一致性。
