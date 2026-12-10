# Spacecraft Health Monitoring: LSTM anomaly detection with a Lean-verified safety layer

COE 379L final project · Mahati Kannedari and Gunnika Singh

An LSTM learns what normal spacecraft telemetry looks like and flags anything it cannot predict.
Every label then passes through a small safety layer written in Lean 4, whose rules are proven:

1. If battery voltage is below the minimum for the current operating mode, the final label is **anomalous**, whatever the ML said.
2. If the ML says anomalous, the final label is anomalous (Lean never makes the system less cautious).
3. Every state gets exactly one label.
4. `classify` says normal **exactly** when the state meets the safety specification (so it is not trivially over-cautious).

## Architecture

```
NASA SMAP / MSL telemetry ──► LSTM detector ──► precision / recall / F1 vs labeled anomalies
                                                (run_eval.py, compared with an Isolation Forest baseline)

Simulated CubeSat EPS ──► LSTM detector ──► Pydantic TelemetryRecord ──► one CSV line per step
   (eps_sim.py)            (emit_lines.py)      (schemas.py, handoff.py)          │
                                                                                  ▼
                                    results ◄── run_safety.py ◄── compiled Lean program (SafetyLayer.lean)
                                                 (subprocess, stdin / stdout, fail closed)
```

The NASA channels are anonymized and normalized, so none of them is a known battery voltage in
millivolts. The NASA data therefore trains and tests the LSTM, and the simulated power system
supplies the real voltage and operating mode the Lean rules need.

## Repository layout

| File | What it does |
| --- | --- |
| `data.py` | Loads SMAP / MSL channels and the labeled anomaly table |
| `detector.py` | LSTM next-step predictor (2 layers, 80 units, dropout 0.3, early stopping) |
| `thresholding.py` | Dynamic error threshold and pruning (simplified Hundman et al. 2018) |
| `baseline.py` | Isolation Forest baseline on rolling-window features |
| `metrics.py` | Event-level and point-level precision, recall, F1 |
| `run_eval.py` | Trains and scores LSTM and Isolation Forest per channel, writes `results/` |
| `eps_sim.py` | Simulated two-cell Li-ion CubeSat power system with injected voltage sags and current spikes |
| `schemas.py` | Pydantic models: `DetectorOutput`, `TelemetryRecord`, `FinalDecision` |
| `handoff.py` | Validates every record with Pydantic and writes the lines file |
| `emit_lines.py` | Runs the LSTM on simulated EPS data and writes one CSV line per time step |
| `SafetyLayer.lean` | Lean state model, classifier, theorems, CSV parser and stdin/stdout program |
| `run_safety.py` | Runs the compiled Lean program on the lines file; scores ML only vs ML + Lean |
| `results/` | Output CSV / JSON files |

## Setup

```bash
pip install -r requirements.txt
python -m zipfile -e archive.zip .                     # creates data/data/{train,test}/ and labeled_anomalies.csv
mv labeled_anomalies.csv data/
```

Lean 4 must be on the PATH (we use the TACC student VMs). Check the proofs with `lean SafetyLayer.lean`:
no errors means every theorem is accepted, and the `#eval` checks print normal, anomalous, normal, anomalous.

## How to run

**1. ML evaluation on NASA data (LSTM vs Isolation Forest)**

```bash
python run_eval.py --spacecraft SMAP --max-channels 5 --epochs 10 --plot
python run_eval.py --spacecraft MSL  --max-channels 5 --epochs 10 --plot --out results_msl
```

**2. Full pipeline with the Lean safety layer**

```bash
python emit_lines.py --source sim          # writes spacecraft_lines.csv and spacecraft_lines.csv.debug.csv
python run_safety.py                       # runs `lean --run SafetyLayer.lean`, writes results/safety_*.csv
```

Line format sent to Lean: `step,mode,voltage_mv,current_ma,temp_dc,ml_label`, for example
`412,payload,7385,905,251,normal` (temperature in tenths of a degree C).

## Results

### 1. Formal verification

`lean SafetyLayer.lean` completes with no errors, so Lean accepts all four theorems:

| Theorem | Property |
| --- | --- |
| `low_voltage_flagged` | Voltage below the floor for the current mode is always labeled anomalous |
| `keeps_ml_alarm` | An ML alarm is never dropped |
| `one_label` | Every state gets exactly one label |
| `classify_correct` | `classify` returns normal exactly when the state meets the specification `SafeState` |

The `#eval` checks print normal, anomalous, normal, anomalous for the four example lines, as expected.

### 2. Safety layer on simulated EPS data

Simulated run: seed 1, 5,700 steps (10 s each), 6 injected faults (3 voltage sags, 3 current spikes).
Lean answered all 5,700 lines and overrode the ML label on 50 steps.

| System | Level | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LSTM only | event | 1 | 6 | 5 | 0.143 | 0.167 | 0.154 |
| LSTM only | point | 35 | 25 | 173 | 0.583 | 0.168 | 0.261 |
| LSTM + Lean | event | 3 | 6 | 3 | 0.333 | 0.500 | 0.400 |
| LSTM + Lean | point | 85 | 25 | 123 | 0.773 | 0.409 | 0.535 |

Event level counts a fault as caught if any alarm overlaps it; point level scores every time step.

- All 50 overrides were true fault steps: false positives stayed at 25.
- Lean caught all 3 voltage sags. Event recall went from 1 of 6 faults to 3 of 6.
- Both layers missed the 3 current-spike faults; the Lean rules cover voltage only.
- All false alarms come from the LSTM. Lean never removes an alarm, by design.

![Battery voltage vs. mode floor, with the steps each layer flagged](results/safety_overview.png)

![Close-up of Lean overrides during a voltage sag](results/safety_zoom.png)

### 3. LSTM vs. Isolation Forest on NASA SMAP

5 SMAP channels and 3 MSL channels (P-1, S-1, E-1, E-2, E-3), 10 epochs, CPU on a TACC VM. 8 labeled anomalies in total.

| Model | Level | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LSTM | event | 4 | 2 | 4 | 0.667 | 0.500 | 0.571 |
| Isolation Forest | event | 7 | 19 | 1 | 0.269 | 0.875 | 0.412 |
| LSTM | point | 319 | 13 | 5999 | 0.961 | 0.050 | 0.096 |
| Isolation Forest | point | 1507 | 6737 | 4811 | 0.183 | 0.239 | 0.207 |

**MSL:** 3 channels (M-6, M-1, M-2), 3 labeled anomalies, 10 epochs.

| Model | Level | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LSTM | event | 1 | 0 | 2 | 1.000 | 0.333 | 0.500 |
| Isolation Forest | event | 1 | 3 | 2 | 0.250 | 0.333 | 0.286 |
| LSTM | point | 148 | 18 | 2315 | 0.892 | 0.060 | 0.113 |
| Isolation Forest | point | 739 | 63 | 1724 | 0.921 | 0.300 | 0.453 |

**Both spacecraft (8 channels, 11 anomalies), event level:** LSTM F1 0.556 (5 caught, 2 false alarms),
Isolation Forest F1 0.390 (8 caught, 22 false alarms).

- The LSTM has the higher event-level F1 (0.571 vs 0.412): 2 false alarms against Isolation Forest's 19.
- Isolation Forest catches more anomalies (7 of 8 vs 4 of 8), at the cost of many false alarms.
- The LSTM missed all 3 anomalies on P-1, which NASA labels as contextual anomalies.
- LSTM point-level recall is low because pruning keeps only the strongest part of each flagged stretch.
  Event level is the main comparison, as in Hundman et al. (2018).
- 5 channels and 10 epochs is a small run; the original paper trains on all channels for longer.

![E-2: telemetry, true anomaly, LSTM error and flags](results/E-2.png)

### 4. Summary

- The LSTM had the best event-level F1 (0.571 vs 0.412), mainly from far fewer false alarms
- The Lean layer added detections without adding false alarms, and its guarantees hold for every state.
- Limitations: simulated power data, assumed voltage floors, few NASA channels, and rules that cover voltage only.

## Assumptions and limitations

- Voltage floors per mode (safe 6400, eclipse 6800, nominal 7000, payload 7200 mV) and all EPS simulation
  parameters are stated assumptions for a generic two-cell Li-ion pack, not datasheet values.
- The Lean theorems are about the classifier in our model. They do not prove the LSTM is accurate, that the
  floors match real hardware, or that sensor readings are correct.
- Only safety properties are proven. Liveness (every line eventually gets a label) is not; `run_safety.py`
  uses a timeout and labels unanswered steps anomalous.

## Team roles

- Mahati Kannedari: ML pipeline (data loading, LSTM, thresholding, metrics, evaluation), EPS simulator.
- Gunnika Singh: Lean safety layer (state model, classifier, theorems, parser), Pydantic schemas, report.
- Both: pipeline integration, presentation. 

## Use of AI

We used AI (Claude) to help us with a few debugging errors. For example, we were originally feeding the Lean parser JSON-formatted data, even though it should be in a CSV format. Additionally, it caught a missing threshold in baseline.py, and it changed the sag depths in the simulator in order to properly exhibit the voltage sag behavior we are trying to get the AI to catch. 
Other than that, we also used AI to help us prepare for our presentation and Q&A by asking us questions directly related to our code. Furthermore, AI used our results to make MATLAB figures for the report/README. 

The final report was written by the team without AI, as required.

## References

- Hundman, K. et al. Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding. KDD 2018.
- Telemanom code and SMAP / MSL data: https://github.com/khundman/telemanom
- Hochreiter, S. and Schmidhuber, J. Long Short-Term Memory. Neural Computation, 1997.
- Liu, F. T., Ting, K. M. and Zhou, Z.-H. Isolation Forest. ICDM 2008.
- de Moura, L. and Ullrich, S. The Lean 4 Theorem Prover and Programming Language. CADE 2021.
