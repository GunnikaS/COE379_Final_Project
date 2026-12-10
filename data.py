"""Loading helpers for the NASA SMAP / MSL telemetry data (Hundman et al., Telemanom).

Expected layout (download data.zip from the telemanom repo README, then copy
labeled_anomalies.csv from the repo root next to the folders):

    data/
      train/   P-1.npy, S-1.npy, ...   (anomaly free)
      test/    P-1.npy, S-1.npy, ...   (contains the labeled anomalies)
      labeled_anomalies.csv
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd


def load_label_table(data_dir):
    df = pd.read_csv(Path(data_dir) / "labeled_anomalies.csv")
    df["anomaly_sequences"] = df["anomaly_sequences"].apply(ast.literal_eval)
    return df


def load_channel(data_dir, chan_id, label_table):
    """Returns train (T, F), test (T, F), point labels y (T,), and true anomaly sequences.

    Column 0 of every array is the telemetry value itself. The remaining
    columns are one hot encoded commands sent to the spacecraft.
    Sequences are inclusive [start, end] indices into the test array.
    """
    d = Path(data_dir)
    train = np.load(d / "train" / f"{chan_id}.npy")
    test = np.load(d / "test" / f"{chan_id}.npy")
    row = label_table[label_table.chan_id == chan_id].iloc[0]
    seqs = [(int(s), int(e)) for s, e in row.anomaly_sequences]
    y = np.zeros(len(test), dtype=int)
    for s, e in seqs:
        y[s:e + 1] = 1
    return train, test, y, seqs
