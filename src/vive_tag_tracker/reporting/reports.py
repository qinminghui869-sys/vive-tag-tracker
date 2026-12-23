"""Human-readable and machine-readable batch results."""

import csv
import json

from ..data.repair import SIDES
from ..visualization.review import FILES


def report(out, m):
    lines = [
        f"# {out.name}",
        f"{m['frames']} 帧，{m['fps']} fps，VIVE 时间偏移 {m['dt_offset_ms']} ms。",
    ]
    lines += [
        " · ".join(f"[{f}](videos/{f}.mp4)" for f in FILES),
        "标签内点残差中位数使用参与拟合的观测计算，不能代表独立手指精度。覆盖率排除越界、断流及连续 100 ms 以上的重复位姿。",
    ]
    for side in SIDES:
        s = m["sides"][side]
        lines += [
            f"## {side}",
            f"标签内点 {s['inlier_tag_frames']}/{s['raw_tag_frames']}，有效覆盖 {s['coverage_ratio']:.2%}，无效关节点行 {m['export'][side]['invalid']}。",
        ]
        delta = m["projection_delta_px"][side]
        lines.append(
            f"同名关节点投影差异中位数 {delta['median']:.3f} px，P95 {delta['p95']:.3f} px。"
        )
        for k, label in [("before", "修复前"), ("after", "修复后")]:
            a = s[k]
            pixel_error = "无有效投影" if a["px"] is None else f"{a['px']:.3f} px"
            lines.append(f"{label} {a['mm']:.3f} mm，{a['deg']:.3f}°，{pixel_error}。")
        for label, segments in s["intervals_s"].items():
            lines.append(
                label + "（视频秒） " + ("、".join(f"{a}–{b}" for a, b in segments) or "无")
            )
    lines += ["## 腕部样本匹配", "以下为未匹配原始腕姿、改用本行时间修正的行数。"]
    lines += [f"- {key} {count}" for key, count in m["export"].items() if key not in SIDES]
    lines += [
        "## 回读验证",
        f"每个视频解码 {m['checks']['decoded_frames_per_video']} 帧。关节点独立复算最大坐标误差 {max(m['checks']['max_coordinate_error_m'].values()):.3g} m。",
        "## 对比帧（左 25 点，右 21 点）",
    ]
    lines += [
        f"![{p.stem}](diagnostics/{p.name})"
        for p in sorted((out / "diagnostics").glob("frame_*.jpg"))
    ]
    (out / "report.md").write_text("\n\n".join(lines))
    (out / "diagnostics/metrics.json").write_text(json.dumps(m, indent=2, allow_nan=False))


def summary(out, rows):
    (out / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    flat = []
    lines = [
        "# VIVE 修复验收",
        "六表为增量文件，需配合原始 L3 数据使用。左侧画面使用 25 点标签外参，右侧回读同一标签外参生成的 21 点表。",
        "| 数据 | 帧数 | 左手覆盖 | 右手覆盖 | 结果 |",
        "|---|---:|---:|---:|---|",
    ]
    for name, m in rows.items():
        if "error" in m:
            lines.append(f"| {name} | — | — | — | {m['error']} |")
            flat.append(dict(dataset=name, error=m["error"]))
            continue
        left, right = [m["sides"][s]["coverage_ratio"] for s in SIDES]
        lines.append(
            f"| [{name}]({name}/report.md) | {m['frames']} | {left:.2%} | {right:.2%} | [对比视频]({name}/videos/comparison.mp4) |"
        )
        for side in SIDES:
            s = m["sides"][side]
            flat.append(
                dict(
                    dataset=name,
                    side=side,
                    frames=m["frames"],
                    coverage=s["coverage_ratio"],
                    anchors=s["inlier_tag_frames"],
                    **{k + "_" + c: x for k in ("before", "after") for c, x in s[k].items()},
                )
            )
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in flat for k in row)))
        w.writeheader()
        w.writerows(flat)
    (out / "report.md").write_text("\n".join(lines[:1] + ["", lines[1], ""] + lines[2:]))
