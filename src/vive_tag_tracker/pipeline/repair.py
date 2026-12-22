"""One fit for native-rate L3 export and optional full-length video review."""

import numpy as np

from ..data.repair import SIDES, rebuild, stream
from ..tracking.cache import observations, timestamps
from ..tracking.trajectory import fit_episode_trajectories


def solve(root, out, export_only=True):
    diag = out / "diagnostics"
    obs, quads = observations(root, None if export_only else diag / "detections.json")
    ts = timestamps(root)
    streams = [stream(root, k) for k in ("head", "left_wrist", "right_wrist")]
    sol = {}
    fit, status, metrics = fit_episode_trajectories(ts, *streams, obs, solution=sol)
    metrics["point_mapping"] = "tag25_to_21_v1"
    for side in SIDES:
        if side not in sol:
            raise ValueError(f"{side}: UNANCHORED")
    if not export_only:
        arrays = dict(
            dt=sol["dt"],
            timestamp=ts,
            tracker_time=sol["time"],
            world_camera=sol["world_camera"],
        )
        for side, tid in zip(SIDES, (0, 5), strict=True):
            t, a, b = sol[side]
            arrays.update(
                {side + "_time": t, side + "_A": a, side + "_B": b, side + "_status": status[tid]}
            )
        diag.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(diag / "trajectories.npz", **arrays)
    metrics["export"] = rebuild(root, out, sol)
    return ts, streams, sol, fit, status, metrics, obs, quads


def run(root, out):
    from ..reporting.quality import assess
    from ..visualization.review import render

    data = solve(root, out, export_only=False)
    ts, _, sol, fit, _, metrics, _, _ = data
    quality = assess(root, out, *data)
    metrics.update(render(root, out, ts, sol, fit, quality))
    return metrics


def process(root, out, overwrite=False, export_only=True):
    """Repair one L3 session; defaults to exporting only the 6 Parquet tables and meta files."""
    import json

    from ..reporting.checks import check
    from ..reporting.reports import report
    from ..tracking.cache import EP
    from ..visualization.review import FILES

    if out == root or root.is_relative_to(out) or out.is_relative_to(root):
        raise ValueError("Repair output must be separate from the input session")
    if sorted((root / "data").glob("chunk-*/episode_*")) != [root / EP]:
        raise ValueError("Expected one episode at data/chunk-000/episode_000000")
    if (out / EP / "observation.hand_skeleton.parquet").exists() or (
        out / "videos/chunk-000"
    ).exists():
        raise ValueError("Refusing to write into an L3 source session")

    if export_only:
        if (out / EP).exists() and not overwrite:
            raise FileExistsError(
                "Existing output directory found. Use a new directory or --overwrite"
            )
        _, _, sol, _, _, result, _, _ = solve(root, out, export_only=True)
        result["export_only"] = True
        result["checks"] = check(root, out, solution=sol, check_videos=False)
        return result

    marker = out / "diagnostics/metrics.json"
    if (
        not marker.exists()
        and not overwrite
        and (out / EP).exists()
        and not (out / "diagnostics/trajectories.npz").exists()
    ):
        raise FileExistsError(
            "Existing output has no repair record. Use a new directory or --overwrite"
        )
    complete = (
        all((out / "videos" / (f + ".mp4")).is_file() for f in FILES)
        and len(list((out / EP).glob("*.parquet"))) == 6
        and all(
            (out / p).is_file()
            for p in (
                "diagnostics/quality.parquet",
                "diagnostics/trajectories.npz",
                "meta/info.json",
                "meta/episodes_stats.jsonl",
            )
        )
    )
    if marker.exists() and complete and not overwrite:
        result = json.loads(marker.read_text())
        if result.get("point_mapping") != "tag25_to_21_v1":
            raise ValueError("Old point mapping. Use a fresh output or --overwrite.")
    else:
        marker.unlink(missing_ok=True)
        result = run(root, out)
    result["checks"] = check(root, out)
    report(out, result)
    return result


def batch(root, out, workers, overwrite, export_only=True):
    from concurrent.futures import ProcessPoolExecutor

    from ..reporting.reports import summary
    from ..tracking.cache import EP

    roots = sorted(
        r
        for r in root.iterdir()
        if r.name != "results" and r.resolve() != out and (r / EP).is_dir()
    )
    if not roots or out == root or any(out.is_relative_to(r) for r in roots):
        raise ValueError("Expected session directories and a distinct output directory")
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {
            r.name: pool.submit(
                process, r.resolve(), (out / r.name).resolve(), overwrite, export_only
            )
            for r in roots
        }
        for name, job in jobs.items():
            try:
                rows[name] = job.result()
            except Exception as exc:
                rows[name] = {"error": str(exc)}
    if not export_only:
        summary(out, rows)
    failures = {k: v["error"] for k, v in rows.items() if "error" in v}
    if failures:
        raise ValueError(failures)
    return dict(completed=list(rows), output=str(out), export_only=export_only)
