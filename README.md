# Spacecraft Health Monitoring: LSTM Anomaly Detection with a Lean-Verified Safety Layer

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
| `lakefile.lean`, `lean-toolchain` | Build the Lean program with `lake build` |
| `run_safety.py` | Runs the compiled Lean program on the lines file; scores ML only vs ML + Lean |
| `results/` | Output CSV / JSON files |

## Setup

```bash
pip install -r requirements.txt
unzip archive.zip                         # creates data/data/{train,test}/ and labeled_anomalies.csv
mv labeled_anomalies.csv data/data/
```

Lean: install [elan](https://github.com/leanprover/elan), then `lake build` in the repo root.
The executable is `.lake/build/bin/safety`.

## How to run

**1. ML evaluation on NASA data (LSTM vs Isolation Forest)**

```bash
python run_eval.py --data-dir data/data --spacecraft SMAP --max-channels 5 --epochs 10 --plot
python run_eval.py --data-dir data/data --spacecraft MSL  --max-channels 5 --epochs 10 --plot --out results_msl
```

**2. Full pipeline with the Lean safety layer**

```bash
python emit_lines.py --source sim          # writes spacecraft_lines.csv and spacecraft_lines.csv.debug.csv
lake build                                 # compiles SafetyLayer.lean and checks every proof
python run_safety.py                       # writes results/safety_summary.csv and results/safety_steps.csv
```

Line format sent to Lean: `step,mode,voltage_mv,current_ma,temp_dc,ml_label`, for example
`412,payload,7385,905,251,normal` (temperature in tenths of a degree C).

## Results

[Fill in after the final runs. Copy the numbers from `results/summary.csv` and `results/safety_summary.csv`, and state how many channels and epochs were used.]

## Assumptions and limitations

- Voltage floors per mode (safe 6400, eclipse 6800, nominal 7000, payload 7200 mV) and all EPS simulation
  parameters are stated assumptions for a generic two-cell Li-ion pack, not datasheet values.
- The Lean theorems are about the classifier in our model. They do not prove the LSTM is accurate, that the
  floors match real hardware, or that sensor readings are correct.
- Only safety properties are proven. Liveness (every line eventually gets a label) is not; `run_safety.py`
  uses a timeout and labels unanswered steps anomalous.
- [Add: number of channels evaluated, CPU vs GPU, epochs.]

## Team roles

- Mahati Kannedari: ML pipeline (data loading, LSTM, thresholding, metrics, evaluation), EPS simulator.
- Gunnika Singh: Lean safety layer (state model, classifier, theorems, parser), Pydantic schemas.
- Both: pipeline integration, presentation. [Edit to match what each of you actually did.]

## Use of AI

[Complete this section; the course requires it.] Claude (Anthropic) was used as follows:

- Drafted `SafetyLayer.lean`, `schemas.py`, `run_safety.py`, `lakefile.lean` and this README.
- Fixed `baseline.py` (missing threshold, stray character, warm-up windows).
- Changed `eps_sim.py` (deeper voltage sags) and `emit_lines.py` (CSV default to match the Lean parser).
- Helped make the presentation slides and a study guide.
- [List any other AI-generated or AI-assisted code here, by file.]

The final report was written by the team without AI, as required.

## References

- Hundman, K. et al. Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding. KDD 2018.
- Telemanom code and SMAP / MSL data: https://github.com/khundman/telemanom
- Hochreiter, S. and Schmidhuber, J. Long Short-Term Memory. Neural Computation, 1997.
- Liu, F. T., Ting, K. M. and Zhou, Z.-H. Isolation Forest. ICDM 2008.
- de Moura, L. and Ullrich, S. The Lean 4 Theorem Prover and Programming Language. CADE 2021.
