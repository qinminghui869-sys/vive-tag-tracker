# 全视频 3D 人手贴合与通用外参规范

本文档说明 `vive-tag fit-hands` / `fit-hands-batch` 将 MANUS 25 节点人手骨架贴合至左目去畸变 RGB 视频（`observation.images.headband_left_rgb_rectified`，针孔模型）的几何建模、通用外参依据与输出格式。

![四项实测距离与通用外参物理守恒示意图](images/hand-extrinsic.png)

## 1. 通用刚体外参建模（1:1 保留 MANUS 原始骨架）

基于多采集员（`L3-001` 与 `L3-003`）实测的四个物理距离，提炼出两个跨人守恒的刚体外参参数；**全流程仅做刚体旋转与平移，完全不修改 MANUS 原始骨架的骨长与尺寸**：

| 测量项 / 导出量 | L3-001 实测 | L3-003 实测 | 通用参数设置 | 守恒依据 |
| --- | :---: | :---: | :---: | --- |
| ① 顶部 Tag 黑框中心上表面 → 手套背侧外表面 $h_{\text{ext}}$ | `72.0 mm` | `65.0 mm` | — | 手更厚时背衬上顶使外露高度同步减小 |
| ② 佩戴手套后的手掌总厚度 $t_{\text{glove}}$ | `37.0 mm` | `48.0 mm` | — | 与 ① 呈现正负互补抵消 |
| **导出：纯 Y 轴垂直外参** $\Delta y = h_{\text{ext}} + 0.5\,t_{\text{glove}}$ | `90.5 mm` | `89.0 mm` | **`--dy-mm 90.0`** | 跨人偏差 `< 1.0 mm`（`< 1.7%`） |
| ④ 中指 MCP 掌指关节 → VIVE 正下方垂足 $d_{\text{mcp}}$ | `35.0 mm` | `35.0 mm` | **`--d-mcp-mm 35.0`** | 由手套指蹼缝线与背侧底座刚性结构决定 |
| ③ 中指指骨长度（MCP → Tip，参考测量） | `83.0 mm` | `71.0 mm` | *不缩放* | 直接保留 MANUS 原始 1:1 骨架长度 |

### 坐标变换公式

对每只手原始 25 节点 MANUS 骨架 $\boldsymbol{p}_k \in \mathbb{R}^3$（`node00` 为手腕，`node11` 为中指 MCP）：

1. **解剖学手掌平面对齐**：由中指掌骨方向 $\hat{\boldsymbol{e}}_{\text{fwd}} = \operatorname{unit}(\boldsymbol{p}_{11} - \boldsymbol{p}_0)$ 与刚性掌根连线（`node05` 与 `node20`）构造右手正交基 $R_{\text{palm}} = [\hat{\boldsymbol{e}}_{\text{left}},\,\hat{\boldsymbol{e}}_{\text{up}},\,\hat{\boldsymbol{e}}_{\text{fwd}}]^\top$，消除 MANUS 标定偏航角差异。
2. **中指掌骨定锚 + 纯 Y 轴下移**：以 $\boldsymbol{p}_{\text{ref}} = \boldsymbol{p}_{11} - d_{\text{mcp}}\,\hat{\boldsymbol{e}}_{\text{fwd}}$ 为锚点，直接平移至 Tag 坐标系正下方 $[0,\,-\Delta y,\,0]^\top$（纯刚体变换，所有骨长严格保持原值）：
   $$\boldsymbol{p}_{k,\text{tag}} = R_{\text{palm}}(\boldsymbol{p}_k - \boldsymbol{p}_{\text{ref}}) + \begin{bmatrix}0 \\ -\Delta y \\ 0\end{bmatrix}$$

## 2. 闭环 VIVE 轨迹自标定与整段传播

1. **严格对齐 VIVE 有效时长**：取 `head_pose`、`left_wrist_pose`、`right_wrist_pose` 三路有限值时间戳的交集 $[t_{\min}, t_{\max}]$，自动裁去首尾无有效 VIVE 数据的越界视频帧，避免断流惯性外推漂移。
2. **联合闭环自标定**：利用可见 AprilTag 帧位姿 $T_{\text{cam}\leftarrow\text{tag},s}(t_i)$ 与 VIVE 位姿 $H(t),\,S_s(t)$，通过 `soft_l1` 鲁棒非线性最小二乘联合求解头-相机外参 $M_{\text{hc}} = T_{\text{head}\leftarrow\text{cam}}$、腕-标签外参 $B_L, B_R$ 与硬件时间偏置 $\Delta t$：
   $$\widehat{T}_{\text{cam}\leftarrow\text{tag},s}(t) = M_{\text{hc}}^{-1}\,H(t+\Delta t)^{-1}\,S_s(t+\Delta t)\,B_s$$
3. **锚点残差 SLERP 传播**：在全部内点可见帧上计算世界系残差 $A_{\text{world},s}(t_i) = H(t_i) M_{\text{hc}} T_{\text{obs},s}(t_i)\,[S_s(t_i) B_s]^{-1}$，在遮挡或翻腕帧间执行平移线性 + 旋转 SLERP 插值，实现 100% 连续无跳变覆盖。

## 3. 输出文件说明

单条 `fit-hands` 在 `--out` 目录下输出：

| 文件 | 说明 |
| --- | --- |
| `hand_overlay_rgb.mp4` | H.264 编码的左目叠加视频，标注双手 25 节点骨架、`-Y` 垂线及 `TAG_OBSERVED` / `VIVE_PROPAGATED` 状态 |
| `fitted_hand_trajectories.npz` | 逐帧时间戳、相机系左右手 `25 × 3` 坐标（原始 1:1 骨长）、`T_cam_tag` 变换矩阵与状态 |
| `summary.json` | 有效帧区间、裁剪帧数、通用外参、闭环标定矩阵与位置/旋转残差统计 |

批处理 `fit-hands-batch` 额外在输出根目录生成汇总清单 `batch_manifest.json`。

## 4. 去畸变左目视频

`fit-hands` 和 `fit-hands-batch` 默认使用 `--camera-stream rectified`，使用
`observation.images.headband_left_rgb_rectified` 视频、对应时间戳及
`calibrations/rectify_params.yaml` 的针孔内参。直接在去畸变相机系中检测、
拟合和投影，不与原鱼眼相机位姿混用。如需原始鱼眼视频，指定 `--camera-stream fisheye`。缓存检测结果必须来自所选视频流。
已有检测文件必须与选择的视频流和帧编号一致。

NPZ 额外包含 `source_frame_index`、`camera_stream`、`projection_intrinsics`
以及左右手 `hand_pixel_left/right`（每帧 25 × 2 像素坐标；无效投影为 NaN）。
`projection_intrinsics` 按 `[xi, alpha, fx, fy, cx, cy]` 保存，针孔模式的
`xi=alpha=0` 与标准针孔投影严格等价。
