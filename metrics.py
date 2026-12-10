"""Precision / recall / F1, both event wise (as in the Telemanom paper) and point wise."""
import numpy as np


def _overlap(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


def event_counts(true_seqs, pred_seqs):
    """A true sequence counts as detected (TP) if any predicted sequence overlaps it.
    A true sequence nobody overlaps is a FN. A predicted sequence that overlaps no true one is a FP."""
    tp = sum(any(_overlap(t, p) for p in pred_seqs) for t in true_seqs)
    fn = len(true_seqs) - tp
    fp = sum(not any(_overlap(p, t) for t in true_seqs) for p in pred_seqs)
    return tp, fp, fn


def point_counts(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    return tp, fp, fn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f
