"""Synchronized rectified left review of rigid fits and exported world coordinates."""

import subprocess

import cv2
import numpy as np

from ..core.fisheye import project_ds
from ..data.repair import SIDES, read, values
from ..hands.rigid import BONES, transform_hand_to_tag
from ..hands.world_points import NAMES, NODES
from ..tracking.cache import camera

FILES = ("hand_fit", "points_reprojection", "comparison")
EDGES = [(0 if j == 0 else 4 * i + j, 4 * i + j + 1) for i in range(5) for j in range(4)]


def sample(table, cols, q):
    t = table["timestamp"].to_numpy()
    order = np.argsort(t, kind="stable")
    t = t[order]
    x = values(table, cols)[order].reshape(len(t), -1, 3)
    h = np.clip(np.searchsorted(t, q), 1, len(t) - 1)
    d = t[h] - t[h - 1]
    w = ((q - t[h - 1]) / np.maximum(d, 1e-12))[:, None, None]
    result = x[h - 1] * (1 - w) + x[h] * w
    result[(q < t[0]) | (q > t[-1]) | (d > 0.03)] = np.nan
    return result


def transform(m, x):
    return np.einsum("nij,nkj->nki", m[:, :3, :3], x) + m[:, None, :3, 3]


def pixels(root, out, ts, sol, fit, k):
    skel = sample(
        read(root, "observation.hand_skeleton"),
        [f"node{i:02d}_{a}" for i in range(50) for a in "xyz"],
        ts,
    )
    pix = []
    for i, side in enumerate(SIDES):
        pts, _ = transform_hand_to_tag(skel[:, 25 * i : 25 * i + 25], i == 0)
        world = sample(read(out, f"observation.hand_{side}_points"), NAMES, ts)
        pair = transform(fit[5 * i], pts), transform(np.linalg.inv(sol["world_camera"]), world)
        pix.append([project_ds(x.reshape(-1, 3), k)[0].reshape(len(ts), -1, 2) for x in pair])
    return pix


def draw(im, uv, edges, color):
    ok = np.isfinite(uv).all(1) & (np.abs(uv) < 20000).all(1)
    coords = np.where(ok[:, None], uv, 0).round().astype(int).tolist()
    for a, b in edges:
        if ok[a] and ok[b]:
            cv2.line(im, coords[a], coords[b], color, 4, cv2.LINE_AA)
    for i in np.flatnonzero(ok):
        cv2.circle(im, coords[i], 5, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(im, coords[i], 3, color, -1, cv2.LINE_AA)


def render(root, out, ts, sol, fit, quality):
    path, k = camera(root)
    pix = pixels(root, out, ts, sol, fit, k)
    differences = {}
    for side, (left, right) in zip(SIDES, pix, strict=True):
        diff = np.linalg.norm(left[:, NODES] - right, axis=2)
        ok = (
            (np.abs(left[:, NODES]).max(axis=2) < 10000)
            & np.isfinite(diff)
            & ~np.isin(quality[side], ["OUT_OF_RANGE", "GAP"])[:, None]
        )
        if not ok.any():
            raise ValueError(f"{side}: no comparable projected points")
        differences[side] = dict(
            zip(("median", "p95"), np.percentile(diff[ok], [50, 95]), strict=True)
        )
    folder = out / "videos"
    folder.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    w, h, fps, n = [cap.get(i) for i in (3, 4, 5, 7)]
    w, h = int(w), int(h)
    if n != len(ts):
        raise ValueError("Frame count mismatch")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{2 * w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-filter_complex_threads",
        "2",
        "-filter_complex",
        f"format=yuv420p,split=3[a][b][c];[a]crop={w}:{h}:0:0[l];[b]crop={w}:{h}:{w}:0[r]",
    ]
    for name, ch in zip(FILES, "lrc", strict=True):
        cmd += [
            "-map",
            f"[{ch}]",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            str(folder / (name + ".mp4")),
        ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i in range(len(ts)):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Decode failed at {i}")
                pair = np.hstack((frame, frame))
                for j, title in enumerate(("MANUS 25 | Tag", "Tag 21 | Parquet")):
                    im = pair[:, j * w : (j + 1) * w]
                    cv2.rectangle(im, (0, 0), (w, 54), (25, 25, 25), -1)
                    cv2.putText(
                        im,
                        f"{title}   #{i}",
                        (15, 37),
                        0,
                        1,
                        (250, 250, 250),
                        2,
                        16,
                    )
                    for hand, side in enumerate(SIDES):
                        color = ((60, 245, 150), (50, 165, 255))[hand]
                        status = quality[side][i]
                        uv = pix[hand][j][i]
                        if status not in ("OUT_OF_RANGE", "GAP") and np.isfinite(uv).any():
                            draw(im, uv, EDGES if j else BONES, color)
                        elif status not in ("OUT_OF_RANGE", "GAP"):
                            status = "NO POINTS"
                        cv2.putText(
                            im,
                            side.upper() + " " + status,
                            (620 + hand * 640, 37),
                            0,
                            0.93,
                            color,
                            2,
                            16,
                        )
                if i in (len(ts) // 4, len(ts) // 2, 3 * len(ts) // 4):
                    cv2.imwrite(
                        str(out / "diagnostics" / f"frame_{i}.jpg"), cv2.resize(pair, (1600, 500))
                    )
                proc.stdin.write(memoryview(pair))
        if proc.returncode:
            raise RuntimeError("Video encoding failed")
    finally:
        cap.release()
    return dict(frames=len(ts), fps=fps, projection_delta_px=differences)
