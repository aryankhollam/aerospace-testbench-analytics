"""Synthetic cooling-fan experiment and offline CSV scorer."""
import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bench_common import assert_disjoint, read_records, read_split, write_json

ROOT = Path(__file__).resolve().parent
RATE = 512
SIZE = 512
HOP = 128
PERSIST = 3
TARGET = 0.10
SEED = 2417
CHANNELS = ["fan_speed_rpm", "accel_m_s2"]
FEATURES = ["rms_m_s2", "peak_to_peak_m_s2", "order1_m_s2", "order2_m_s2"]


def simulate():
    rng = np.random.default_rng(SEED)
    splits = {
        "train": [f"F{i:03d}" for i in range(24)],
        "validation": [f"F{i:03d}" for i in range(24, 40)],
        "test": [f"F{i:03d}" for i in range(40, 60)],
    }
    assert_disjoint(splits)
    times = np.arange(12 * RATE) / RATE
    runs = []
    for number, run_id in enumerate(sum(splits.values(), [])):
        anomaly = 36 <= number < 40 or number >= 50
        onset = rng.uniform(4.0, 7.0) if anomaly else np.nan
        typical_speed = rng.uniform(2300, 5100)
        speed = typical_speed + rng.uniform(140, 400) * np.sin(
            2 * np.pi * times / rng.uniform(4, 9) + rng.uniform(0, 6.28)
        )
        speed += rng.uniform(-35, 35) * (times - 6)
        noise = rng.uniform(0.06, 0.18)
        if number in {30, 45}:
            speed = 4100 + 1250 * np.sin(2 * np.pi * times / 5)
            noise = 0.24
        phase = 2 * np.pi * np.cumsum(speed / (60 * RATE)) + rng.uniform(0, 6.28)
        amplitude = 0.30 + 0.00011 * speed + rng.uniform(-0.07, 0.07)
        if anomaly:
            increase = 0.12 if number in {38, 51} else rng.uniform(0.23, 0.69)
            amplitude = amplitude + increase * np.clip((times - onset) / 0.6, 0, 1)
        accel = amplitude * np.sin(phase) + 0.16 * np.sin(2 * phase + 0.25)
        accel += rng.normal(0, noise, len(times))
        runs.append(pd.DataFrame({
            "run_id": run_id, "timestamp_s": times, "fan_speed_rpm": speed,
            "accel_m_s2": accel, "condition": "injected" if anomaly else "healthy",
            "injection_onset_s": onset,
        }))
    return pd.concat(runs, ignore_index=True), splits


def generate(root):
    records, splits = simulate()
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    records.to_csv(data / "raw.csv", index=False, float_format="%.10g")
    write_json(data / "splits.json", {"data_seed": SEED, "training_seed": SEED, "splits": splits})


def extract_features(records):
    rows = []
    taper = np.hanning(SIZE)
    for run_id, run in records.groupby("run_id", sort=False):
        time = run.timestamp_s.to_numpy()
        speed = run.fan_speed_rpm.to_numpy()
        accel = run.accel_m_s2.to_numpy()
        if np.any((speed <= 0) | (2 * speed / 60 >= RATE / 2)):
            raise ValueError(f"{run_id}: rpm must be positive with the second harmonic below Nyquist.")
        phase = 2 * np.pi * np.cumsum(speed / (60 * RATE))
        for start in range(0, len(run) - SIZE + 1, HOP):
            stop = start + SIZE
            signal = accel[start:stop]
            angle = phase[start:stop]
            harmonic = [
                2 * abs(np.sum(taper * signal * np.exp(-1j * order * angle))) / taper.sum()
                for order in (1, 2)
            ]
            rows.append((run_id, time[stop - 1], np.sqrt(np.mean(signal**2)), np.ptp(signal), *harmonic))
    return pd.DataFrame(rows, columns=["run_id", "timestamp_s", *FEATURES])


def features_by_split(root):
    raw = read_records(root / "data/raw.csv", CHANNELS, RATE, SIZE)
    partitions = read_split(root / "data/splits.json", raw)
    output = {}
    for name, rows in partitions.items():
        features = extract_features(rows)
        metadata = rows[["run_id", "condition", "injection_onset_s"]].drop_duplicates()
        metadata["injection_onset_s"] = pd.to_numeric(metadata.injection_onset_s, errors="coerce")
        output[name] = features.merge(metadata, on="run_id", validate="many_to_one", sort=False)
        output[name].to_csv(root / f"data/features_{name}.csv", index=False)
    return output


def keras_on_cpu():
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(SEED)
    return tf.keras


def reconstruction(model, x, scaling):
    normalized = ((x - scaling["mean"]) / scaling["scale"]).astype(np.float32)
    return np.mean((normalized - model(normalized, training=False).numpy()) ** 2, axis=1)


def persistent_alarm(scores, threshold, consecutive=PERSIST):
    above = np.asarray(scores) > threshold
    active = np.zeros(len(above), dtype=bool)
    if len(above) >= consecutive:
        active[consecutive - 1:] = np.lib.stride_tricks.sliding_window_view(above, consecutive).all(axis=1)
    return active


def choose_threshold(frame, scores):
    """Use healthy validation run peaks of rolling minima for strict '>' alarms."""
    healthy = frame.assign(score=scores).query("condition == 'healthy'")
    critical = healthy.groupby("run_id").score.apply(lambda s: s.rolling(PERSIST).min().max())
    allowed = int(TARGET * len(critical))
    threshold = float(np.sort(critical.to_numpy())[-allowed - 1])
    return threshold, {"healthy_runs": len(critical), "falsely_flagged": int((critical > threshold).sum())}


def train(root, keras, partitions):
    folder = root / "artifacts"
    folder.mkdir(parents=True, exist_ok=True)
    x = partitions["train"].query("condition == 'healthy'")[FEATURES].to_numpy()
    scaling = {"mean": x.mean(axis=0).tolist(), "scale": x.std(axis=0).tolist()}
    normalized = ((x - scaling["mean"]) / scaling["scale"]).astype(np.float32)
    model = keras.Sequential([
        keras.Input((len(FEATURES),)),
        keras.layers.Dense(8, activation="tanh"),
        keras.layers.Dense(2, name="bottleneck"),
        keras.layers.Dense(8, activation="tanh"),
        keras.layers.Dense(len(FEATURES)),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(normalized, normalized, batch_size=64, epochs=32, verbose=0)
    val = partitions["validation"]
    threshold, calibration = {}, {}
    scores = {
        "rms": val.rms_m_s2.to_numpy(),
        "autoencoder": reconstruction(model, val[FEATURES].to_numpy(), scaling),
    }
    for method, values in scores.items():
        threshold[method], calibration[method] = choose_threshold(val, values)
    model.save(folder / "fan.keras")
    write_json(folder / "scaling.json", scaling)
    write_json(folder / "thresholds.json", {
        "thresholds": threshold, "validation": calibration, "target_fraction": TARGET,
        "consecutive_windows": PERSIST,
    })
    return model, scaling, threshold, calibration


def evaluate(frame, scores, threshold):
    scored = frame.assign(score=scores)
    details = []
    for run_id, group in scored.groupby("run_id", sort=False):
        onset = group.injection_onset_s.iloc[0]
        active = persistent_alarm(group.score, threshold)
        events = group.timestamp_s[active & ~np.r_[False, active[:-1]]].to_numpy()
        before = events[events < onset]
        after = events[events >= onset]
        details.append({
            "run_id": run_id, "condition": group.condition.iloc[0], "windows": len(group),
            "onset_s": float(onset) if np.isfinite(onset) else None,
            "alarm_times_s": events.tolist(),
            "pre_onset_alarms": len(before),
            "detection_delay_s": float(after[0] - onset) if len(after) else None,
        })
    healthy = [row for row in details if row["condition"] == "healthy"]
    injected = [row for row in details if row["condition"] == "injected"]
    delays = [row["detection_delay_s"] for row in injected if row["detection_delay_s"] is not None]
    return {
        "healthy_runs": len(healthy), "anomalous_runs": len(injected),
        "healthy_falsely_flagged": sum(bool(row["alarm_times_s"]) for row in healthy),
        "anomalous_detected": len(delays), "anomalous_missed": len(injected) - len(delays),
        "anomalous_runs_with_pre_onset_alarm": sum(row["pre_onset_alarms"] > 0 for row in injected),
        "median_detected_delay_s": float(np.median(delays)) if delays else None,
        "threshold": threshold, "runs": details,
    }


def plot_example(frame, scores, result, target):
    details = next(
        (row for row in result["runs"] if row["detection_delay_s"] is not None),
        next(row for row in result["runs"] if row["condition"] == "injected"),
    )
    run_id = details["run_id"]
    example = frame.assign(score=scores).query("run_id == @run_id")
    fig, (signal, alarm) = plt.subplots(2, 1, sharex=True, figsize=(9, 5.4), layout="constrained")
    signal.plot(example.timestamp_s, example.rms_m_s2, color="#176678", lw=2)
    signal.set(ylabel="RMS (m/s²)", title=f"{run_id} · Held-out cooling-fan run")
    alarm.plot(example.timestamp_s, example.score, color="#176678", lw=2, label="Autoencoder score")
    alarm.axhline(result["threshold"], color="#a65f00", ls="--", label="Validation threshold")
    for axis in (signal, alarm):
        axis.axvline(details["onset_s"], color="#394150", ls=":", label="Injection onset")
        if details["alarm_times_s"]:
            axis.axvline(details["alarm_times_s"][0], color="#bd2940", label="First alarm")
        axis.grid(alpha=0.2)
    alarm.legend(loc="upper left", fontsize=8)
    alarm.set(xlabel="Window end (s) · Synthetic data", ylabel="Reconstruction MSE")
    fig.savefig(target, dpi=135)
    plt.close(fig)
    return run_id


def run_experiment(root, generate_first):
    start = perf_counter()
    if generate_first:
        generate(root)
    partitions = features_by_split(root)
    keras = keras_on_cpu()
    model, scaling, threshold, calibration = train(root, keras, partitions)
    test = partitions["test"]
    scores = reconstruction(model, test[FEATURES].to_numpy(), scaling)
    results = {
        "data": "synthetic", "python": platform.python_version(), "device": "CPU",
        "command": "python -m fan.cli all" if generate_first else "python -m fan.cli train-evaluate",
        "seed": SEED,
        "model": {"framework": "TensorFlow/Keras", "keras_version": keras.version(),
                  "parameters": model.count_params(), "training_data": "healthy synthetic windows"},
        "splits": {name: {"runs": part.run_id.nunique(), "windows": len(part)} for name, part in partitions.items()},
        "split_manifest": json.loads((root / "data/splits.json").read_text(encoding="utf-8")),
        "validation": calibration,
        "rms": evaluate(test, test.rms_m_s2.to_numpy(), threshold["rms"]),
        "autoencoder": evaluate(test, scores, threshold["autoencoder"]),
    }
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    results["plotted_run"] = plot_example(test, scores, results["autoencoder"], reports / "fan_alarm.png")
    results["runtime_s"] = round(perf_counter() - start, 2)
    write_json(reports / "results.json", results)
    print(reports / "results.json")


def score(root, source, target):
    records = read_records(source, CHANNELS, RATE, SIZE)
    features = extract_features(records)
    folder = root / "artifacts"
    if not (folder / "fan.keras").is_file():
        raise ValueError("Missing fan model; run python -m fan.cli all from the repository root.")
    model = keras_on_cpu().models.load_model(folder / "fan.keras", compile=False)
    scaling = json.loads((folder / "scaling.json").read_text(encoding="utf-8"))
    policy = json.loads((folder / "thresholds.json").read_text(encoding="utf-8"))
    output = features[["timestamp_s", "run_id"]].copy()
    output["anomaly_score"] = reconstruction(model, features[FEATURES].to_numpy(), scaling)
    output["alarm_flag"] = output.groupby("run_id", sort=False).anomaly_score.transform(
        lambda values: persistent_alarm(
            values.to_numpy(), policy["thresholds"]["autoencoder"], policy["consecutive_windows"]
        )
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(target, index=False)
    print(f"{len(output)} windows written to {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Experiment directory")
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("generate", "train-evaluate", "all"):
        actions.add_parser(name)
    scorer = actions.add_parser("score")
    scorer.add_argument("source", type=Path)
    scorer.add_argument("target", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "generate":
            generate(args.root)
        elif args.action == "score":
            score(args.root, args.source, args.target)
        else:
            run_experiment(args.root, args.action == "all")
    except (ValueError, OSError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()

