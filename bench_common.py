"""Validation and run-level partitioning shared by both CLI tools."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def assert_disjoint(splits, expected=None):
    if set(splits) != {"train", "validation", "test"} or any(not ids for ids in splits.values()):
        raise ValueError("Provide nonempty train, validation, and test partitions.")
    all_ids = [run_id for ids in splits.values() for run_id in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Run ID appears more than once across the split assignments.")
    if expected is not None and set(all_ids) != set(expected):
        raise ValueError("Split assignments do not match the raw run IDs.")


def read_records(path, channels, sample_rate, minimum):
    records = pd.read_csv(path, dtype={"run_id": "string"}, keep_default_na=False)
    required = ["run_id", "timestamp_s", *channels]
    missing = sorted(set(required) - set(records.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if records.empty or records.run_id.str.strip().eq("").any():
        raise ValueError("Supply data with a nonblank run_id on every row.")
    numeric = required[1:]
    records[numeric] = records[numeric].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(records[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Timestamps and sensor values must be finite numbers on every row.")
    for run_id, group in records.groupby("run_id", sort=False):
        times = group.timestamp_s.to_numpy()
        if len(times) < minimum:
            raise ValueError(f"{run_id}: need at least {minimum} samples, got {len(times)}.")
        if pd.Index(times).has_duplicates:
            raise ValueError(f"{run_id}: duplicate timestamp; resolve duplicates in the source.")
        intervals = np.diff(times)
        if np.any(intervals < 0):
            raise ValueError(f"{run_id}: timestamps out of order; sort the source within this run.")
        if not np.allclose(intervals, 1 / sample_rate, rtol=0, atol=1e-7):
            raise ValueError(f"{run_id}: expected consecutive samples at {sample_rate} Hz; check gaps and units.")
    return records


def read_split(path, records):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    splits = manifest["splits"]
    assert_disjoint(splits, records.run_id.unique())
    return {name: records[records.run_id.isin(ids)] for name, ids in splits.items()}

