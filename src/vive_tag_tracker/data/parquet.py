"""Parquet column replacement, schema/value read-back verification, and stats updates."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def replace(table, column, values, preserve_nulls=False):
    field = table.schema.field(column)
    if not pa.types.is_floating(field.type):
        raise ValueError(f"Expected floating coordinate {column}")
    mask = table[column].is_null().to_numpy() if preserve_nulls else None
    return table.set_column(
        table.schema.get_field_index(column), field, pa.array(values, type=field.type, mask=mask)
    )


def verify_table(before, actual, expected, changed):
    if len(actual) != len(before) or not actual.schema.equals(before.schema, check_metadata=True):
        raise ValueError("Table update changed row count or Arrow schema")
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
