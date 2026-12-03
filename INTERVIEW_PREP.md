# Interview preparation

## Cooling-fan project in 60 seconds

“I simulated independent runs of an equipment cooling fan to see whether vibration could flag a change during a speed sweep. I used rpm to follow the first two shaft harmonics and measured RMS and peak-to-peak acceleration in one-second windows. I compared an RMS rule with a small TensorFlow/Keras autoencoder trained on healthy runs. I set both thresholds using healthy validation runs and required three windows above threshold before raising an alarm. In 20 held-out synthetic runs, RMS detected nine of ten injections and the autoencoder detected eight. Both flagged one healthy run. I would start with RMS on this evidence and check any alarm against speed, sensor mounting and repeat runs. The CLI can score a fresh CSV with the saved settings.”

## Thermal project in 60 seconds

“I simulated three phases of an equipment-bay thermal test. The commanded state provided the label, while the models used only temperature, airflow and measured current. The temperature balance and actuator lag made the start of a new phase harder to recognize. I compared logistic regression on means and slopes with a small PyTorch CNN on the same 12 samples. I split the data by whole run before building windows. On 16 held-out synthetic runs the CNN reached 0.976 macro-F1 versus 0.969 for logistic regression. Its larger gain was near transitions. I traced a forced-cooling error back to a window that still contained 11 seconds of idle readings, then demonstrated the saved model on an unlabelled CSV.”

## Five-minute live demo

Prepare the two environments from the project READMEs before the interview. Open two terminals at the repository root, each using its own environment.

| Time | Show | What to say |
|---|---|---|
| 0:00–0:40 | Root README and results table | Both experiments use independent synthetic runs. My earlier ground demonstrator is separate experience. |
| 0:40–1:45 | Fan plot and score command | The F052 injection starts at 4.66 s. The third consecutive above-threshold window ends at 6.25 s. Open the CSV at the first true flag. |
| 1:45–2:25 | Fan results JSON | Both methods had 1/12 false flags in validation and 1/10 on healthy test runs. RMS detected one extra injection. |
| 2:25–3:25 | Thermal score command and timeline | The CLI receives four sensor channels and outputs one state for each timestamp. The timeline and matrix compare those predictions with the saved test labels. |
| 3:25–4:30 | Thermal transition zoom | At 37 s in T054 the command changes to cooling, while the CNN predicts idle. It predicts cooling on the next scored endpoint at 39 s. |
| 4:30–5:00 | Split manifest and test files | Explain why whole runs are separated and what real bench evidence you would need before deployment. |

```text
python -m fan.cli score fan/examples/unlabelled.csv fan/predictions.csv
python -m thermal.cli score thermal/examples/unlabelled.csv thermal/predictions.csv
```

## Ten likely questions

1. **Why sample the fan at 512 Hz?** The simulator stays below 6,000 rpm. The shaft frequency stays below 100 Hz and the second harmonic below 200 Hz, leaving room below the 256 Hz Nyquist limit. For real hardware I would verify the full sensor bandwidth and anti-alias filter.
2. **What do the vibration features tell you?** RMS describes vibration level, peak-to-peak captures excursions, and the tracked order projections estimate amplitudes at once and twice shaft rotation. The simulated injection adds once-per-revolution vibration. Real measurements would need corroboration before assigning a cause.
3. **How did you avoid time-series leakage?** I assigned entire run IDs to train, validation and test before building windows, checked disjointness, and fitted normalization on training data. Within-run windows can overlap. The thermal feature arrays use sensor columns only, and each window ends at its prediction time.
4. **Why compare against RMS and logistic regression?** RMS is a practical first alarm rule. Logistic regression tests whether simple channel averages and slopes already explain the thermal states. Both start with the same window boundaries as their ML counterpart.
5. **What counts as a false alarm or confirmed detection?** Three consecutive above-threshold windows start an episode. Any episode on a healthy run is a false flag for that run. A new episode beginning at or after injection counts as detection. Each threshold used one allowed false flag in 12 healthy validation runs, so the estimate has limited precision.
6. **Why is forced cooling sometimes predicted as idle?** The command changes immediately while airflow, current and equipment temperature take time to respond. In T054, commanded cooling began at 37 s but the available window still covered 11 previous idle samples. The measured rise in airflow and current after that point is consistent with a lag explanation.
7. **How did you handle class imbalance?** I used training-derived class weights in both thermal models and reported macro-F1, which weights each class equally. Evaluation retained the actual test supports of 912 idle, 902 heat load and 977 forced cooling windows.
8. **When would you choose the simpler baseline?** I would choose RMS for the fan based on this evaluation. It detected 9/10 injections versus 8/10 with the same false-flag count, and it is straightforward to inspect. If thermal operation were mostly steady, I would also consider logistic regression, which scored 0.990 in the steady subset versus 0.988 for the CNN.
9. **What could change from synthetic signals to real bench data?** Real sensors can drift or clip, installation and load change, and unexpected modes may share the simulated signatures. I would collect labelled representative runs across equipment, operating conditions and test days, then hold out entire units or campaigns and measure event-level misses and nuisance alarms.
10. **What would be required on a shopfloor?** Establish sensor calibration, timestamp and unit checks, a real-data acceptance criterion and an alert owner. Start with parallel scoring while engineers review alarms against test logs. Version thresholds and models, measure latency and repeatability, and keep the existing safety interlocks independent of the portfolio tool.

