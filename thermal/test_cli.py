"""Run from the repository root with python -m unittest thermal.test_cli."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from bench_common import assert_disjoint, read_records
from thermal.cli import CHANNELS, HOP, RATE, ROOT, SIZE, make_windows


class ThermalTests(unittest.TestCase):
    def test_split_leakage_is_rejected(self):
        manifest = json.loads((ROOT / "data/splits.json").read_text(encoding="utf-8"))
        raw_ids = pd.read_csv(ROOT / "data/raw.csv", usecols=["run_id"]).run_id.unique()
        assert_disjoint(manifest["splits"], raw_ids)
        manifest["splits"]["validation"].append(manifest["splits"]["test"][0])
        with self.assertRaisesRegex(ValueError, "appears more than once"):
            assert_disjoint(manifest["splits"])

    def test_windows_only_see_past_and_label_at_end(self):
        time = np.arange(2 * SIZE)
        frame = pd.DataFrame({
            "run_id": "X", "timestamp_s": time, **{name: time for name in CHANNELS},
            "commanded_state": np.where(time < SIZE - 2, "idle", "heat_load"),
        })
        info, windows = make_windows(frame, labelled=True)
        self.assertEqual(info.timestamp_s.iloc[0], SIZE - 1)
        self.assertEqual(info.label.iloc[0], 1)
        self.assertTrue(info.near_transition.iloc[0])
        np.testing.assert_array_equal(windows[0, 0], np.arange(SIZE))
        perturbed = frame.copy()
        perturbed.loc[SIZE:, CHANNELS] = -999
        _, new_windows = make_windows(perturbed)
        np.testing.assert_array_equal(windows[0], new_windows[0])

    def test_invalid_input(self):
        sample = pd.read_csv(ROOT / "examples/unlabelled.csv").iloc[:SIZE].copy()
        cases = [
            (sample.drop(columns=CHANNELS[0]), "Missing required"),
            (sample.iloc[:-1], "need at least"),
            (sample.iloc[::-1], "out of order"),
            (pd.concat([sample, sample.iloc[-1:]]), "duplicate timestamp"),
            (sample.assign(timestamp_s=sample.timestamp_s * 2), "expected consecutive"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            for frame, error in cases:
                with self.subTest(error=error):
                    frame.to_csv(path, index=False)
                    with self.assertRaisesRegex(ValueError, error):
                        read_records(path, CHANNELS, RATE, SIZE)

    def test_unlabelled_csv_inference(self):
        source = ROOT / "examples/unlabelled.csv"
        raw = pd.read_csv(source)
        self.assertEqual(list(raw.columns), ["run_id", "timestamp_s", *CHANNELS])
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "predictions.csv"
            subprocess.run([sys.executable, "-m", "thermal.cli", "score", str(source), str(target)], check=True)
            actual = pd.read_csv(target)
        reference = pd.read_csv(ROOT / "reports/test_predictions.csv").query("run_id == 'T054'")
        self.assertEqual(list(actual.columns), ["timestamp_s", "run_id", "predicted_state"])
        self.assertEqual(len(actual), 1 + (len(raw) - SIZE) // HOP)
        self.assertEqual(actual.timestamp_s.to_list(), reference.timestamp_s.to_list())
        self.assertEqual(actual.predicted_state.to_list(), reference.cnn.to_list())

