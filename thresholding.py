"""Helpers for turning per-step anomaly flags into anomaly intervals."""
import numpy as np


def flags_to_sequences(flags):
    """Return [start, end] index pairs (inclusive) for each run of True flags."""
    flags = np.asarray(flags, dtype=bool)
    seqs, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            seqs.append([start, i - 1])
            start = None
    if start is not None:
        seqs.append([start, len(flags) - 1])
    return seqs
