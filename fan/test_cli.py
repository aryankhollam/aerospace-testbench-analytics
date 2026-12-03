"""Run from the repository root with python -m unittest fan.test_cli."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from bench_common import assert_disjoint, read_records
from fan.cli import CHANNELS, RATE, ROOT, SIZE, evaluate, persistent_alarm


class FanTests(unittest.TestCase):
    def test_split_leakage_is_rejected(self):
        manifest = json.loads((ROOT / "data/splits.json").read_text(encoding="utf-8"))
        raw_ids = pd.read_csv(ROOT / "data/raw.csv", usecols=["run_id"]).run_id.unique()
        assert_disjoint(manifest["splits"], raw_ids)
        manifest["splits"]["test"].append(manifest["splits"]["train"][0])
        with self.assertRaisesRegex(ValueError, "appears more than once"):
            assert_disjoint(manifest["splits"])

    def test_persistence_and_pre_onset_alarm(self):
        np.testing.assert_array_equal(
            persistent_alarm([2, 2, 2, 2, 1, 2, 2, 2], 1),
            [False, False, True, True, False, False, False, True],
        )
        frame = pd.DataFrame({
            "run_id": ["X"] * 5, "timestamp_s": [1, 2, 3, 4, 5],
            "condition": ["injected"] * 5, "injection_onset_s": [4.0] * 5,
        })
        result = evaluate(frame, [2] * 5, 1)
        self.assertEqual(result["anomalous_detected"], 0)
        self.assertEqual(result["anomalous_runs_with_pre_onset_alarm"], 1)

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
            target = Path(tmp) / "scores.csv"
            subprocess.run([sys.executable, "-m", "fan.cli", "score", str(source), str(target)], check=True)
            predictions = pd.read_csv(target)
            self.assertEqual(list(predictions.columns), ["timestamp_s", "run_id", "anomaly_score", "alarm_flag"])
            self.assertEqual(len(predictions), 45)
            self.assertTrue(np.isfinite(predictions.anomaly_score).all())
            self.assertEqual(predictions.run_id.unique().tolist(), ["F052"])
            self.assertGreater(predictions.alarm_flag.sum(), 0)

