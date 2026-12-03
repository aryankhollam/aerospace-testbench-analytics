# Aerospace testbench analytics

Two CPU-runnable Python projects by Aryan Khollam. The objectives are to validate sensor CSVs, prepare run-level datasets, compare simple engineering baselines with small ML models, and produce outputs a test engineer can inspect. The experiments use independently generated synthetic data and illustrative test-bench parameters.

### Cooling-fan vibration

Can vibration flag an unusual fan run while avoiding nuisance alarms during normal speed changes?

![Synthetic cooling-fan example with vibration RMS, reconstruction score, threshold, injection onset and first alarm](fan/reports/fan_alarm.png)

### Equipment-bay thermal states

Can temperature, airflow and current reveal which phase of a thermal test is underway?

![Synthetic thermal state timeline for T054 and the CNN confusion matrix across all test windows](thermal/reports/state_timeline.png)

## Held-out results

| Experiment | Fixed test split | Engineering baseline | ML model |
|---|---|---|---|
| [Cooling-fan vibration](fan/README.md) | 20 runs, 900 windows | RMS detected **9/10** injections, missed 1 and falsely flagged **1/10** healthy runs | Keras autoencoder detected **8/10**, missed 2 and falsely flagged **1/10** healthy runs |
| [Thermal states](thermal/README.md) | 16 runs, 2,791 windows | Logistic regression macro-F1 **0.969** | PyTorch CNN macro-F1 **0.976** |

Both fan thresholds falsely flagged one of 12 healthy validation runs under the same 10% calibration objective. On detected test runs, median delay was 1.37 s for RMS and 1.33 s for the autoencoder. Those medians cover different sets of detected runs. The RMS baseline detected one additional injection at the same healthy-run false flag count. [Fan results JSON](fan/reports/results.json)

On the thermal test, near-transition macro-F1 was 0.875 for logistic regression and 0.920 for the CNN across 510 windows. In the other 2,281 windows, the scores were 0.990 and 0.988, respectively. [Thermal results JSON](thermal/reports/results.json) · [Transition error plot](thermal/reports/transition_confusion.png)

## Quick demo

Install dependencies in the relevant environment using the [fan setup](fan/README.md#setup-and-commands) or the [thermal setup](thermal/README.md#setup-and-commands). From the repository root, run the matching command with that environment’s Python. The saved model, preprocessing and unlabelled example CSV are included.

```text
python -m fan.cli score fan/examples/unlabelled.csv fan/predictions.csv
python -m thermal.cli score thermal/examples/unlabelled.csv thermal/predictions.csv
```

Open `fan/predictions.csv` and look for the first true `alarm_flag` at about 6.25 s. Open `thermal/predictions.csv` for the predicted state at each eligible window end. To reproduce results and run the checks, use the commands below in the corresponding environments.

```text
python -m fan.cli all
python -m unittest -v fan.test_cli
python -m thermal.cli all
python -m unittest -v thermal.test_cli
```

On Windows with CPython 3.12.4, the CPU runs took **16.58 s for the fan** and **4.51 s for thermal**. These times include generation, preprocessing, training, evaluation and plotting. Linux setup is documented for x86-64. Verification was performed on Windows.

## Software flow

**Raw CSV → validation → run partition → causal windows → preprocessing → model or baseline → report.** The same schema and window code is used at score time. The scorer validates the sensor CSV and loads compact local artifacts, then writes timestamped predictions. Seeds and split assignments are in the results JSON files and the generated split manifests. Raw and derived data are kept in separate files under each ignored `data/` directory.

[Interview preparation](INTERVIEW_PREP.md) · [CV bullets](CV_BULLETS.md) · [GitHub upload instructions](PUBLISH.md)

