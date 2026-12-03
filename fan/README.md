# Cooling-fan vibration anomaly detection

**Objective.** Detect an unusual vibration run on a simulated equipment cooling fan while controlling nuisance alarms during normal speed changes. The data, training and figures are synthetic and describe an independent portfolio experiment.

## Setup and commands

Run from the repository root. The saved model and threshold support immediate scoring after setup.

**Windows PowerShell**

```powershell
python -m venv .venv-fan
.\.venv-fan\Scripts\python.exe -m pip install --upgrade pip
.\.venv-fan\Scripts\python.exe -m pip install -r fan/requirements.txt
.\.venv-fan\Scripts\python.exe -m fan.cli score fan/examples/unlabelled.csv fan/predictions.csv
```

**Linux**

```bash
python3.12 -m venv .venv-fan
source .venv-fan/bin/activate
python -m pip install --upgrade pip
python -m pip install -r fan/requirements.txt
python -m fan.cli score fan/examples/unlabelled.csv fan/predictions.csv
```

**Reproduce and test.** On PowerShell use `.\.venv-fan\Scripts\python.exe` in place of `python`.

```text
python -m fan.cli all
python -m unittest -v fan.test_cli
```

The two individual steps are `python -m fan.cli generate` and `python -m fan.cli train-evaluate`. The `all` command rebuilds the local artifacts and reports from the fixed split. Use `--root PATH` before the subcommand for a separate experiment directory. The score command takes any CSV with the required sensor fields. Each output row includes window-end time, run ID, dimensionless reconstruction MSE and a Boolean alarm flag. The bundled input contains held-out run F052 with its labels removed.

## Signal and features

Each run is 12 seconds long at 512 Hz. Instantaneous rotational frequency is rpm / 60. Integrating that frequency gives the phase used for the once-per-revolution sine and its second harmonic. The simulator bounds the speed below 6,000 rpm, so the second harmonic stays below 200 Hz and the 256 Hz Nyquist frequency. For a physical bench, check the sensor and anti-alias filtering against the full signal bandwidth.

Healthy runs vary nominal speed, speed sweep and measurement noise. F045 is a fast sweep with high noise. F051 receives the smallest injected increment in the test set. Injections add a ramped once-per-revolution amplitude component beginning at a recorded time. It is a simplified signal pattern with no validated physical fault diagnosis.

Windows are 512 samples (1 second) with a 128-sample hop (0.25 seconds). A one-second FFT would have 1 Hz bin spacing. This implementation uses a Hann-weighted projection at the tracked shaft phase instead of fixed FFT bins, so the rotational features follow a changing rpm. The fundamental resolution is still limited by the one-second observation and the taper broadens the response. RMS, peak-to-peak and the 1× and 2× amplitudes all use m/s². Windows use samples through their reported timestamp.

## Data dictionary

| CSV column | Type | Units or meaning | Missing |
|---|---|---|---|
| `run_id` | String | Independent run identifier | None |
| `timestamp_s` | Float | Seconds within the run, 512 Hz | None |
| `fan_speed_rpm` | Float | Shaft speed, rpm | None |
| `accel_m_s2` | Float | Single-axis acceleration, m/s² | None |
| `condition` | String | `healthy` or `injected`, generated ground truth | Whole column omitted during scoring |
| `injection_onset_s` | Float | Seconds at start of injection ramp | Blank for healthy, whole column omitted during scoring |

pandas validates required fields, finite values, run-local order and uniqueness, minimum window size and fixed cadence. Correct gaps or malformed values in the source. The scorer rejects rpm values that would put modeled orders outside its valid range. Extra columns are ignored by inference.

## Model and evaluation

Raw records go to `data/raw.csv`. The seed and whole-run assignments go to `data/splits.json` before window extraction. `data/features_*.csv` contains derived windows by partition. The RMS baseline uses acceleration RMS directly. The Keras model uses a 4–8–2–8–4 dense architecture, trained to reconstruct standardized features using mean squared error. Scaling and reconstruction training use healthy training windows only.

Each method uses the same healthy-validation objective of at most 10% of independent runs falsely flagged. Per healthy validation run, take the maximum of the rolling three-window minimum score. Choose the lowest observed threshold that meets the run-level budget under a strict greater-than comparison. With 12 healthy validation runs, the budget allows one. This small denominator gives limited precision. The saved threshold is frozen before test evaluation.

An alarm starts at the third consecutive window above threshold and stays active while that condition holds. It ends when the score falls to or below threshold. Detection delay starts at injection onset and ends at the first **new** alarm at or after onset. An episode that starts before onset and stays active across it does not count. The [alarm plot](reports/fan_alarm.png) shows F052, the first detected injection in test-run order. The [saved results](reports/results.json) include every run. After a flag, an engineer would inspect the acceleration trace, rpm and order amplitudes together, check sensor mounting and signal quality, then compare against a repeat at similar speed and load.

The inference command validates with `bench_common.py`, extracts features in `fan/cli.py`, then loads `artifacts/fan.keras`, `scaling.json` and `thresholds.json`.

## What the fixed test split showed

| Method | Healthy flagged | Injections detected | Missed | Median delay among detections |
|---|---:|---:|---:|---:|
| RMS threshold | 1/10 | 9/10 | 1 | 1.37 s |
| Keras autoencoder | 1/10 | 8/10 | 2 | 1.33 s |

Both methods missed the subtle F051 injection. The autoencoder also missed F050 and flagged the high-noise healthy sweep F045. RMS flagged healthy F040. Neither method produced a pre-onset alarm on the injected test runs. F052, the scoring example, shows a 1.59 s delay from injection to the start of the alarm episode.

