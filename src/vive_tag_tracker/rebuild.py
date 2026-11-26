"""Standalone full copies, six-feature correction, metadata, and atomic publication.

Data layout and field-preservation approach are adapted from vive_repair's
parquet_correction.py and dataset_meta.py; this module has no runtime dependency
on that repository and applies world A only to existing world hand points.
"""

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import digest, save_json, signature
from .correction import quality_table, trajectories
from .dataset import TARGETS, binding, dataset_root
from .geometry import pose_values


def replace(table, column, values, preserve_nulls=False):
    field = table.schema.field(column)
    if not pa.types.is_floating(field.type):
        raise ValueError(f"Expected floating coordinate {column}")
    mask = table[column].is_null().to_numpy() if preserve_nulls else None
    return table.set_column(
        table.schema.get_field_index(column), field, pa.array(values, type=field.type, mask=mask)
    )


def correct_table(table, feature, models, config, diagnostic=False):
    times = table["timestamp"].to_numpy().astype(float)
    result = table
    changed = []
    evidence = {}
    sides = (
        ["left", "right"]
        if feature in ["action", "observation.state"]
        else ["left" if "left" in feature else "right"]
    )
    for side in sides:
        corrected, A, q = models[side].sample(times)
        evidence[side] = quality_table(times, q)
        if diagnostic:
            continue
        if feature.startswith("observation.hand_"):
            for x in table.column_names:
                if not x.endswith("_x"):
                    continue
                cols = [x[:-1] + a for a in "xyz"]
                xyz = np.column_stack([table[c].to_numpy() for c in cols])
                valid = np.isfinite(xyz).all(axis=1) & q["anchored"]
                updated = xyz.copy()
                updated[valid] = (
                    np.einsum("nij,nj->ni", A[valid, :3, :3], xyz[valid]) + A[valid, :3, 3]
                )
                for j, c in enumerate(cols):
                    result = replace(result, c, updated[:, j], True)
                    changed.append(c)
        else:
            prefix = f"{side}_wrist_" if feature in ["action", "observation.state"] else ""
            cols = [prefix + c for c in ["x", "y", "z", "roll", "pitch", "yaw"]]
            values = pose_values(corrected, config["pose"]["sequence"], config["pose"]["degrees"])
            # Keep one device geometry frame even in an unanchored reset segment.
            # B is known here; A is identity without an anchor and the sidecar marks this.
            use = np.isfinite(values).all(axis=1)
            for j, c in enumerate(cols):
                v = table[c].to_numpy().copy()
                v[use] = values[use, j]
                mask = table[c].is_null().to_numpy().copy()
                mask[use] = False
                field = table.schema.field(c)
                result = result.set_column(
                    result.schema.get_field_index(c), field, pa.array(v, type=field.type, mask=mask)
                )
                changed.append(c)
    return result, changed, evidence


def verify_table(before, actual, expected, changed):
    if len(actual) != len(before) or not actual.schema.equals(before.schema, check_metadata=True):
        raise ValueError("Rebuild changed row count or Arrow schema")
    for c in before.column_names:
        wanted = expected[c] if c in changed else before[c]
        got = actual[c]
        if not wanted.is_null().equals(got.is_null()):
            raise ValueError(f"{c}: changed null mask")
        if pa.types.is_floating(wanted.type):
            same = np.array_equal(wanted.to_numpy(), got.to_numpy(), equal_nan=True)
        else:
            same = wanted.equals(got)
        if not same:
            raise ValueError(f"{c}: roundtrip/non-target verification failed")


def statistics(table, columns):
    out = {k: [] for k in ["min", "max", "mean", "std"]}
    for c in columns:
        a = table[c].to_numpy().astype(float)
        a = a[np.isfinite(a)]
        for key, fn in [("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std)]:
            out[key].append(float(fn(a)) if len(a) else None)
    out["count"] = [len(table)]
    return out


def update_stats(root, episode, changes):
    if not any(changes.values()):
        return
    p = root / "meta/episodes_stats.jsonl"
    if not p.exists():
        return
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    records = []
    found = False
    for line in p.read_text().splitlines():
        record = json.loads(line)
        if record["episode_index"] == int(episode.name.split("_")[-1]):
            found = True
            for key, changed in changes.items():
                if not changed:
                    continue
                table = pq.read_table(episode / (key + ".parquet"))
                names = info.get("features", {}).get(key, {}).get("names")
                if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                    names = [
                        c
                        for c in table.column_names
                        if c not in ["timestamp", "episode_index", "frame_index", "index"]
                        and pa.types.is_floating(table.schema.field(c).type)
                    ]
                new = statistics(table, names)
                old = record.setdefault("stats", {}).get(key)
                if old:
                    for stat in ["min", "max", "mean", "std"]:
                        if len(old[stat]) != len(names):
                            raise ValueError(f"Statistic dimension mismatch for {key}")
                        for i, c in enumerate(names):
                            if c not in changed:
                                new[stat][i] = old[stat][i]
                record["stats"][key] = new
        records.append(record)
    if not found:
        raise ValueError("Episode absent from statistics metadata")
    p.write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records)
    )


def relocate_manifest(root):
    """Replace stale machine-specific media paths with portable dataset-relative paths."""
    p = root / "calibrations/dataset_manifest.json"
    if not p.exists():
        return
    doc = json.loads(p.read_text())
    for key, row in doc.get("videos", {}).items():
        if not isinstance(row, dict) or "path" not in row:
            continue
        old = str(row["path"])
        marker = "/videos/"
        if marker in old and (root / ("videos/" + old.split(marker, 1)[1])).exists():
            row["path"] = "videos/" + old.split(marker, 1)[1]
    if (root / "calibrations/frame_mapping.parquet").exists():
        doc["frame_mapping"] = "calibrations/frame_mapping.parquet"
    if isinstance(doc.get("source_episode"), str) and "/data/" in doc["source_episode"]:
        doc["source_episode"] = "data/" + doc["source_episode"].split("/data/", 1)[1]
    save_json(p, doc)


def rebuild(correction, destination):
    config = correction["config"]
    e = Path(correction["input"]["episode"])
    if correction["config_sha256"] != signature(config) or correction["input"] != binding(e):
        raise ValueError("Correction evidence is stale or source has changed")
    original = dataset_root(e)
    dest = Path(destination).resolve()
    if dest == original or original in dest.parents or dest in original.parents:
        raise ValueError("Destination must be separate from source dataset")
    if dest.exists():
        raise ValueError("Destination exists; never overwrite a published dataset")
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="." + dest.name + ".staging-", dir=dest.parent))
    try:
        shutil.copytree(original, stage, dirs_exist_ok=True, symlinks=False)
        target = stage / e.relative_to(original)
        models = trajectories(e, config, correction)
        changes = {}
        files = {}
        summary = {}
        audit = stage / "vive_tag_tracker" / e.name
        audit.mkdir(parents=True, exist_ok=True)
        for key in TARGETS:
            before = pq.read_table(e / (key + ".parquet"))
            updated, changed, qualities = correct_table(
                before, key, models, config, correction["diagnostic"]
            )
            p = target / (key + ".parquet")
            if changed:
                pq.write_table(updated, p)
            verify_table(before, pq.read_table(p), updated, changed)
            changes[key] = changed
            files[str(p.relative_to(stage))] = {
                "sha256": digest(p),
                "rows": len(updated),
                "changed_columns": changed,
            }
            for side, q in qualities.items():
                pq.write_table(q, audit / f"{key}.{side}.quality.parquet")
                anchored = q["anchored"].to_numpy()
                state = q["source_state"].to_numpy()
                summary[f"{key}.{side}"] = {
                    "rows": len(q),
                    "anchored_rows": int(anchored.sum()),
                    "motion_estimated_rows": int(np.sum(state == "motion_estimated")),
                }
        update_stats(stage, target, changes)
        relocate_manifest(stage)
        save_json(audit / "installation.json", config)
        save_json(audit / "correction.json", correction)
        complete = (
            all(v["rows"] and v["rows"] == v["anchored_rows"] for v in summary.values())
            and not correction["diagnostic"]
        )
        manifest = {
            "schema_version": 1,
            "source": str(original),
            "destination": str(dest),
            "episode": e.name,
            "complete": complete,
            "diagnostic": correction["diagnostic"],
            "files": files,
            "quality": summary,
            "other_episodes": "copied unchanged; not claimed corrected",
            "hand_point_missing_values": "preserved; wrist coverage does not imply hand-point completeness",
        }
        save_json(audit / "rebuild_manifest.json", manifest)
        readme = stage / "meta/readme.json"
        if readme.exists():
            doc = json.loads(readme.read_text())
            doc["file_count"] = sum(p.is_file() for p in stage.rglob("*"))
            # Fixed point includes the size of this metadata file itself.
            for _ in range(6):
                doc["size_bytes"] = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())
                save_json(readme, doc)
        # Verify every untouched source file, not just the six coordinate tables.
        touched = {
            str((e / (k + ".parquet")).relative_to(original)) for k, v in changes.items() if v
        }
        touched |= {
            "meta/episodes_stats.jsonl",
            "meta/readme.json",
            "calibrations/dataset_manifest.json",
        }
        for src in original.rglob("*"):
            if src.is_file() and str(src.relative_to(original)) not in touched:
                if digest(src) != digest(stage / src.relative_to(original)):
                    raise ValueError(f"Copy checksum mismatch: {src}")
        if binding(e) != correction["input"]:
            raise ValueError("Source changed during reconstruction")
        # Rename is atomic on this filesystem; no partial dataset is published.
        os.rename(stage, dest)
        return {"output": str(dest), "complete": complete, "diagnostic": correction["diagnostic"]}
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
