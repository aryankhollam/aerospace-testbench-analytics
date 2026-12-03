"""Synthetic equipment-bay thermal experiment and offline CSV scorer."""
import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import torch

from bench_common import assert_disjoint, read_records, read_split, write_json
from thermal.model import CLASSES, ThermalCNN, configure_cpu, fit_models, normalize, predict, summary_features

ROOT = Path(__file__).resolve().parent
RATE = 1
SIZE = 12
HOP = 2
SEED = 3169
CHANNELS = ["ambient_c", "equipment_c", "airflow_m3_s", "current_a"]
STATE_NUMBERS = {state: index for index, state in enumerate(CLASSES)}


def simulate():
    rng = np.random.default_rng(SEED)
    splits = {
        "train": [f"T{i:03d}" for i in range(42)],
        "validation": [f"T{i:03d}" for i in range(42, 54)],
        "test": [f"T{i:03d}" for i in range(54, 70)],
    }
    assert_disjoint(splits)
    runs = []
    for run_id in sum(splits.values(), []):
        phases = list(rng.permutation(3))
        for _ in range(rng.integers(2, 5)):
            phases.append(int(rng.choice([index for index in range(3) if index != phases[-1]])))
        dwell = rng.integers(24, 85, len(phases))
        commands = np.repeat(phases, dwell)
        time = np.arange(len(commands), dtype=float)
        ambient = rng.uniform(17, 33) + rng.uniform(-1.5, 1.5) * np.sin(time / 100)
        equipment = np.empty(len(time))
        equipment[0] = ambient[0] + rng.uniform(1, 17)
        flow_targets = np.array([0.095, 0.14, 0.34]) * rng.uniform(0.77, 1.28, 3)
        current_targets = np.array([1.35, 5.6, 2.35]) * rng.uniform(0.74, 1.30, 3)
        heat = np.array([24, 175, 19]) * rng.uniform(0.78, 1.22, 3)
        capacity = rng.uniform(300, 470)
        lag_flow = rng.uniform(3, 8)
        lag_current = rng.uniform(2, 6)
        flow = np.empty(len(time))
        current = np.empty(len(time))
        flow[0] = flow_targets[commands[0]]
        current[0] = current_targets[commands[0]]
        for index in range(1, len(time)):
            state = commands[index]
            flow[index] = flow[index - 1] + (flow_targets[state] - flow[index - 1]) / lag_flow
            current[index] = current[index - 1] + (current_targets[state] - current[index - 1]) / lag_current
            conductance = 2.4 + 18 * flow[index - 1]
            thermal_loss = conductance * (equipment[index - 1] - ambient[index - 1])
            equipment[index] = equipment[index - 1] + (heat[state] - thermal_loss) / capacity
        runs.append(pd.DataFrame({
            "run_id": run_id, "timestamp_s": time,
            "ambient_c": ambient + rng.normal(0, rng.uniform(0.04, 0.18), len(time)),
            "equipment_c": equipment + rng.normal(0, rng.uniform(0.08, 0.35), len(time)),
            "airflow_m3_s": flow + rng.normal(0, rng.uniform(0.013, 0.046), len(time)),
            "current_a": current + rng.normal(0, rng.uniform(0.12, 0.45), len(time)),
            "commanded_state": np.array(CLASSES)[commands],
        }))
    return pd.concat(runs, ignore_index=True), splits


def generate(root):
    records, splits = simulate()
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    records.to_csv(data / "raw.csv", index=False, float_format="%.9g")
    write_json(data / "splits.json", {"data_seed": SEED, "training_seed": SEED, "splits": splits})


def make_windows(records, labelled=False):
    window_batches = []
    metadata = []
    for run_id, run in records.groupby("run_id", sort=False):
        ends = np.arange(SIZE - 1, len(run), HOP)
        indices = ends[:, None] - np.arange(SIZE - 1, -1, -1)
        window_batches.append(run[CHANNELS].to_numpy(dtype=np.float32)[indices].transpose(0, 2, 1))
        endpoints = run.timestamp_s.to_numpy()[ends]
        info = pd.DataFrame({"timestamp_s": endpoints, "run_id": run_id})
        if labelled:
            if "commanded_state" not in run or not run.commanded_state.isin(CLASSES).all():
                raise ValueError(f"{run_id}: supply a valid commanded_state for every training/evaluation row.")
            labels = run.commanded_state.map(STATE_NUMBERS).to_numpy(dtype=np.int64)
            times = run.timestamp_s.to_numpy()
            changes = times[1:][labels[1:] != labels[:-1]]
            latest = np.searchsorted(changes, endpoints, side="right") - 1
            age = endpoints - np.r_[-np.inf, changes][latest + 1]
            info["label"] = labels[ends]
            info["near_transition"] = age < SIZE / RATE
            info["seconds_since_change"] = np.where(np.isfinite(age), age, np.nan)
        metadata.append(info)
    return pd.concat(metadata, ignore_index=True), np.concatenate(window_batches)


def evaluate(truth, predicted):
    labels = list(range(len(CLASSES)))
    report = classification_report(
        truth, predicted, labels=labels, target_names=CLASSES, output_dict=True, zero_division=0
    )
    return {
        "windows": len(truth),
        "macro_f1": report["macro avg"]["f1-score"],
        "per_state": {state: report[state] for state in CLASSES},
        "confusion_matrix": {
            "labels": CLASSES, "rows": "true", "columns": "predicted",
            "counts": confusion_matrix(truth, predicted, labels=labels).tolist(),
        },
    }


def evaluate_subsets(info, predicted):
    true = info.label.to_numpy()
    near = info.near_transition.to_numpy()
    summary = {}
    for name, mask in [("overall", np.ones(len(info), dtype=bool)), ("near_transition", near), ("steady", ~near)]:
        summary[name] = {"runs": info.loc[mask, "run_id"].nunique(), **evaluate(true[mask], predicted[mask])}
    return summary


def plot_run(info, target):
    run_id = "T054"
    example = info.query("run_id == @run_id")
    fig, (timeline, matrix) = plt.subplots(
        1, 2, figsize=(11, 4.2), layout="constrained", gridspec_kw={"width_ratios": [2.5, 1]}
    )
    timeline.step(example.timestamp_s, example.label, where="post", color="#176678", lw=2, label="Command at window end")
    timeline.step(example.timestamp_s, example.cnn, where="post", color="#a65f00", ls="--", lw=2, label="CNN prediction")
    timeline.set(yticks=range(len(CLASSES)), yticklabels=["Idle", "Heat load", "Forced cooling"],
                 xlabel="Window end (s)", title=f"{run_id} · Held-out state timeline")
    timeline.legend(loc="lower right", fontsize=8)
    timeline.grid(alpha=0.2)

    counts = confusion_matrix(info.label, info.cnn, labels=range(len(CLASSES)))
    matrix.imshow(np.log1p(counts), cmap="Blues")
    for row, column in np.ndindex(counts.shape):
        shade = "white" if np.log1p(counts[row, column]) > np.log1p(counts.max()) * 0.58 else "#182230"
        matrix.text(column, row, counts[row, column], color=shade, ha="center", va="center")
    matrix.set(xticks=range(3), xticklabels=["Idle", "Heat", "Cool"],
               yticks=range(3), yticklabels=["Idle", "Heat", "Cool"],
               xlabel="Predicted", ylabel="Commanded", title="CNN · All test windows")
    fig.suptitle("Equipment-bay thermal state classification · Synthetic data", fontsize=13)
    fig.savefig(target, dpi=135)
    plt.close(fig)


def plot_confusion(info, raw, target):
    counts = confusion_matrix(info.label, info.cnn, labels=range(len(CLASSES)))
    np.fill_diagonal(counts, 0)
    if not counts.any():
        return None
    true, predicted = np.unravel_index(counts.argmax(), counts.shape)
    matches = info[(info.label == true) & (info.cnn == predicted)]
    example = matches.sort_values("near_transition", ascending=False, kind="stable").iloc[0]
    run_id = example.run_id
    at = example.timestamp_s
    raw_run = raw.query("run_id == @run_id")
    view = raw_run[raw_run.timestamp_s.between(at - 27, at + 25)]
    windows = info[(info.run_id == run_id) & info.timestamp_s.between(at - 27, at + 25)]
    fig, (state_ax, flow_ax, temp_ax) = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout="constrained")
    state_ax.step(view.timestamp_s, view.commanded_state.map(STATE_NUMBERS), where="post", label="Command", lw=2)
    state_ax.step(windows.timestamp_s, windows.cnn, where="post", label="CNN", ls="--", color="#a65f00", lw=2)
    state_ax.set(yticks=range(3), yticklabels=["Idle", "Heat load", "Forced cooling"],
                 title=f"{run_id} · Commanded {CLASSES[true].replace('_', ' ')} predicted as {CLASSES[predicted].replace('_', ' ')}")
    state_ax.legend(loc="upper right", fontsize=8)
    flow_ax.plot(view.timestamp_s, view.airflow_m3_s, color="#176678")
    flow_ax.set_ylabel("Airflow (m³/s)", color="#176678")
    current_ax = flow_ax.twinx()
    current_ax.plot(view.timestamp_s, view.current_a, color="#a65f00", alpha=0.8)
    current_ax.set_ylabel("Current (A)", color="#a65f00")
    temp_ax.plot(view.timestamp_s, view.equipment_c, color="#394150", label="Equipment")
    temp_ax.plot(view.timestamp_s, view.ambient_c, color="#798d48", label="Ambient")
    temp_ax.legend(loc="best", fontsize=8)
    for axis in (state_ax, flow_ax, temp_ax):
        axis.axvspan(at - (SIZE - 1) / RATE, at, color="#a65f00", alpha=0.09)
        axis.axvline(at, ls=":", color="#bd2940")
        axis.grid(alpha=0.18)
    temp_ax.set(xlabel="Run time (s) · Synthetic data", ylabel="Temperature (°C)")
    fig.savefig(target, dpi=135)
    plt.close(fig)
    return {
        "true": CLASSES[true], "predicted": CLASSES[predicted], "windows": len(matches),
        "near_transition_windows": int(matches.near_transition.sum()),
        "example_run_id": run_id, "example_time_s": float(at),
        "example_seconds_since_change": (
            float(example.seconds_since_change) if pd.notna(example.seconds_since_change) else None
        ),
    }


def run_experiment(root, generate_first):
    start = perf_counter()
    if generate_first:
        generate(root)
    raw = read_records(root / "data/raw.csv", CHANNELS, RATE, SIZE)
    runs = read_split(root / "data/splits.json", raw)
    partitions = {name: make_windows(rows, labelled=True) for name, rows in runs.items()}
    names = [f"{channel}_{quantity}" for quantity in ("mean", "slope_per_s") for channel in CHANNELS]
    for name, (info, x) in partitions.items():
        summaries = pd.DataFrame(summary_features(x), columns=names)
        pd.concat([info, summaries], axis=1).to_csv(root / f"data/features_{name}.csv", index=False)
        np.savez_compressed(root / f"data/windows_{name}.npz", windows=x, channels=CHANNELS)
    train, train_x = partitions["train"]
    validation, val_x = partitions["validation"]
    baseline, cnn, scaling, selection = fit_models(
        train_x, train.label.to_numpy(), val_x, validation.label.to_numpy(), SEED
    )
    artifacts = root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    torch.save(cnn.state_dict(), artifacts / "thermal.pt")
    write_json(artifacts / "preprocessing.json", {
        **scaling, "classes": CLASSES, "channels": CHANNELS, "sample_rate_hz": RATE,
        "window_samples": SIZE, "hop_samples": HOP,
    })

    info, x = partitions["test"]
    baseline_prediction = baseline.predict(summary_features(x))
    cnn_prediction = predict(cnn, normalize(x, scaling))
    results = {
        "data": "synthetic", "python": platform.python_version(), "device": "CPU",
        "command": "python -m thermal.cli all" if generate_first else "python -m thermal.cli train-evaluate",
        "seed": SEED,
        "model": {"framework": "PyTorch", "version": str(torch.__version__),
                  "parameters": sum(p.numel() for p in cnn.parameters()), "training_data": "synthetic windows"},
        "split_manifest": json.loads((root / "data/splits.json").read_text(encoding="utf-8")),
        "splits": {name: {"runs": m.run_id.nunique(), "windows": len(m),
                          "class_counts": {state: int((m.label == index).sum()) for index, state in enumerate(CLASSES)}}
                   for name, (m, _) in partitions.items()},
        "cnn_validation": selection,
        "logistic_regression": evaluate_subsets(info, baseline_prediction),
        "cnn": evaluate_subsets(info, cnn_prediction),
    }
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    traced = info.assign(cnn=cnn_prediction, logistic=baseline_prediction)
    plot_run(traced, reports / "state_timeline.png")
    results["most_common_cnn_confusion"] = plot_confusion(traced, runs["test"], reports / "transition_confusion.png")
    for column in ("label", "cnn", "logistic"):
        traced[column] = np.array(CLASSES)[traced[column]]
    traced.rename(columns={"label": "commanded_state"}).to_csv(reports / "test_predictions.csv", index=False)
    results["runtime_s"] = round(perf_counter() - start, 2)
    write_json(reports / "results.json", results)
    print(reports / "results.json")


def score(root, source, target):
    records = read_records(source, CHANNELS, RATE, SIZE)
    info, x = make_windows(records)
    artifacts = root / "artifacts"
    if not (artifacts / "thermal.pt").is_file():
        raise ValueError("Missing thermal model; run python -m thermal.cli all from the repository root.")
    scaling = json.loads((artifacts / "preprocessing.json").read_text(encoding="utf-8"))
    expected = (scaling["channels"], scaling["classes"], scaling["sample_rate_hz"],
                scaling["window_samples"], scaling["hop_samples"])
    if expected != (CHANNELS, CLASSES, RATE, SIZE, HOP):
        raise ValueError("Saved preprocessing does not match this version of the thermal scorer.")
    configure_cpu()
    model = ThermalCNN(len(CHANNELS))
    model.load_state_dict(torch.load(artifacts / "thermal.pt", map_location="cpu", weights_only=True))
    info["predicted_state"] = np.array(CLASSES)[predict(model, normalize(x, scaling))]
    target.parent.mkdir(parents=True, exist_ok=True)
    info.to_csv(target, index=False)
    print(f"{len(info)} windows written to {target}")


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

