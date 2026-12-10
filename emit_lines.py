"""Writes the one line per time step file that the compiled Lean program reads (see handoff.py).

Default format is JSON Lines, one object per line:
    {"step":412,"mode":"payload","voltage_mv":7385,"current_ma":905,"temp_dc":251,"ml_label":"normal"}
Use --format csv for the older form:  412,payload,7385,905,251,normal

mode      one of safe, nominal, payload, eclipse
temp_dc   temperature in tenths of a degree C (keeps Lean parsing to integers)
ml_label  normal or anomalous (the LSTM's decision BEFORE the safety layer)

--source sim   LSTM is trained on a fault free simulated EPS run and scores a faulty run. The ML label
               is about the same state it is paired with. (recommended)
--source nasa  LSTM scores a SMAP/MSL channel and its label is paired time step by time step with the
               simulated EPS state. The two series are unrelated physically, so say that out loud.
"""
import argparse

import numpy as np
import pandas as pd

from detector import LSTMDetector
from eps_sim import feature_matrix, simulate_eps
from handoff import write_records
from metrics import event_counts, point_counts, prf
from thresholding import flags_to_sequences


def sim_labels(train_df, test_df, epochs):
    Xtr, Xte = feature_matrix(train_df), feature_matrix(test_df)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    det = LSTMDetector(l_s=60, hidden=64, epochs=epochs, patience=5, smooth_window=10,
                       verbose=True).fit((Xtr - mu) / sd)
    flags, _ = det.detect(det.score((Xte - mu) / sd))
    return flags


def nasa_labels(data_dir, chan_id, epochs):
    from data import load_channel, load_label_table
    train, test, _, _ = load_channel(data_dir, chan_id, load_label_table(data_dir))
    det = LSTMDetector(epochs=epochs, verbose=True).fit(train)
    flags, _ = det.detect(det.score(test))
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["sim", "nasa"], default="sim")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--chan-id", default="P-1")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--format", choices=["jsonl", "csv"], default="jsonl")
    ap.add_argument("--out", default="spacecraft_lines.jsonl")
    args = ap.parse_args()

    train_df = simulate_eps(11400, seed=0, faults=False)   # about 20 orbits, no faults
    test_df = simulate_eps(5700, seed=1, faults=True)      # about 10 orbits with injected faults

    if args.source == "sim":
        flags = sim_labels(train_df, test_df, args.epochs)
    else:
        flags = nasa_labels(args.data_dir, args.chan_id, args.epochs)
        n = min(len(flags), len(test_df))
        flags, test_df = flags[:n], test_df.iloc[:n]

    test_df = test_df.assign(ml_label=np.where(flags, "anomalous", "normal"))
    write_records(test_df, args.out, args.format)
    test_df.to_csv(args.out + ".debug.csv", index=False)   # includes ground truth fault column

    # sanity check of the ML component alone against the injected faults
    truth = test_df["fault"].values
    ev = event_counts(flags_to_sequences(truth), flags_to_sequences(flags))
    pt = point_counts(truth, flags)
    print(f"\nwrote {len(test_df)} lines to {args.out}")
    print(f"event level (tp,fp,fn)={ev} P/R/F1={tuple(round(x, 3) for x in prf(*ev))}")
    print(f"point level (tp,fp,fn)={pt} P/R/F1={tuple(round(x, 3) for x in prf(*pt))}")


if __name__ == "__main__":
    main()
