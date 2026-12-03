# Equipment-bay thermal test state classification

**Objective.** Infer idle, heat-load test and forced cooling from time windows of simulated temperature, airflow and electrical current. The data, training and figures are synthetic and describe an independent portfolio experiment.

## Setup and commands

Run from the repository root. A CPU-only PyTorch wheel and a compact saved model make scoring available immediately after setup.

**Windows PowerShell**

```powershell
python -m venv .venv-thermal
.\.venv-thermal\Scripts\python.exe -m pip install --upgrade pip
.\.venv-thermal\Scripts\python.exe -m pip install -r thermal/requirements.txt
.\.venv-thermal\Scripts\python.exe -m thermal.cli score thermal/examples/unlabelled.csv thermal/predictions.csv
```

**Linux**

```bash
python3.12 -m venv .venv-thermal
source .venv-thermal/bin/activate
python -m pip install --upgrade pip
python -m pip install -r thermal/requirements.txt
python -m thermal.cli score thermal/examples/unlabelled.csv thermal/predictions.csv
```

**Reproduce and test.** On PowerShell use `.\.venv-thermal\Scripts\python.exe` in place of `python`.

```text
python -m thermal.cli all
python -m unittest -v thermal.test_cli
```

The two individual steps are `python -m thermal.cli generate` and `python -m thermal.cli train-evaluate`. The `all` command rebuilds the local artifacts and reports from the fixed split. Use `--root PATH` before the subcommand for a separate experiment directory. The score command accepts any CSV with the required sensor fields and writes `timestamp_s`, `run_id` and `predicted_state`. The bundled input is run T054 with the commanded state removed.

## Thermal model and labels

At each one-second step the bench adds the net heat input divided by thermal capacity to its equipment temperature. The discrete balance is `T_next = T + dt × (Q − G × (T − T_ambient)) / C`. Heat input `Q` is in watts, thermal capacity `C` is in joules per kelvin and effective conductance `G` is in watts per kelvin. Conductance rises with airflow. Airflow and measured current approach state-specific targets with first-order lag. This lumped balance uses a single equipment temperature and illustrative, run-varying parameters.

Each run includes all three states in varied order with two to four additional phases. Dwell, ambient, initial equipment temperature, actuator targets, lag and sensor noise vary. A label represents the command at the latest sample of a window, even when part of that window comes from the preceding phase. Command changes can precede visible changes in multiple sensor channels.

## Data dictionary

| CSV column | Type | Units or meaning | Missing |
|---|---|---|---|
| `run_id` | String | Independent test identifier | None |
| `timestamp_s` | Float | Seconds within the run, 1 Hz | None |
| `ambient_c` | Float | Ambient temperature, °C | None |
| `equipment_c` | Float | Equipment temperature, °C | None |
| `airflow_m3_s` | Float | Volumetric airflow, m³/s | None |
| `current_a` | Float | Electrical current, A | None |
| `commanded_state` | String | `idle`, `heat_load` or `forced_cooling` | Whole column omitted during scoring |

pandas validates fields, finite values, run-local order and uniqueness, cadence and a minimum of 12 samples per run. Correct malformed values or gaps in the source. Inference ignores extra columns.

## Features, models and reports

Raw records and the run-level split manifest go to `data/raw.csv` and `data/splits.json`. Splits are checked before window extraction. Derived summaries and arrays are saved separately to `data/features_*.csv` and `data/windows_*.npz`. At each endpoint the window includes the latest 12 readings from one run with a two-second stride. Both models receive only four sensor channels. The timestamp and run ID determine grouping and window boundaries and appear in output metadata.

Logistic regression uses the four means and four least-squares slopes. It fits its scaler on training windows. The CNN takes a batch of tensors with dimensions `(windows, 4 channels, 12 samples)`, normalized using training means and standard deviations. Two small convolutions feed summaries of the full window and its last position to a linear classifier. The model trains with class-weighted cross-entropy and selects the epoch with the best validation macro-F1. Prediction takes the largest of three class logits. Logistic regression also uses class weights computed from training labels.

The results file reports macro-F1, precision, recall, support and labelled confusion matrices for both methods. The near-transition subset contains endpoints in the first 12 seconds after any command change, including the change itself. Other windows are in the steady subset, including eligible initial-phase windows before the first change. Counts are for windows, which overlap within independent runs. [Saved results](reports/results.json) · [Per-window test predictions](reports/test_predictions.csv)

The inference command validates with `bench_common.py`, builds windows in `thermal/cli.py`, then loads `artifacts/preprocessing.json` and the PyTorch CPU weights in `artifacts/thermal.pt`. Its output is ordinary CSV and scoring requires no training or labelled inputs.

## What the fixed test split showed

| Commanded state | Test windows | Logistic precision | Logistic recall | CNN precision | CNN recall |
|---|---:|---:|---:|---:|---:|
| Idle | 912 | 0.954 | 0.970 | 0.964 | 0.976 |
| Heat load | 902 | 0.987 | 0.979 | 0.986 | 0.986 |
| Forced cooling | 977 | 0.966 | 0.957 | 0.977 | 0.966 |

The CNN most often mistook forced cooling for idle. Of 23 such errors, 14 occurred near a command change. In T054 at 37 s, 11 of the 12 readings in the highlighted window preceded the switch to forced cooling. Airflow was 0.162 m³/s at the change and 0.263 m³/s six seconds later. The CNN predicted cooling at the next scored time, 39 s. Slow sensor response is consistent with this example. The remaining nine cooling-as-idle errors occurred outside the near-transition subset. [Timeline and confusion matrix](reports/state_timeline.png) · [Sensor zoom](reports/transition_confusion.png)

