"""Dynamic (non parametric) error thresholding, a simplified version of Hundman et al. 2018.

The smoothed prediction error is cut into windows. In every window we try a
range of thresholds epsilon = mean + z * std and keep the one that removes the
most error mean/std relative to how many points and separate groups it flags.
Then low scoring flagged groups are pruned. Because the threshold is recomputed
for every window it adapts to the local error level instead of being one fixed number.
"""
import numpy as np


def flags_to_sequences(flags):
    flags = np.asarray(flags).astype(int)
    if not flags.any():
        return []
    d = np.diff(np.concatenate([[0], flags, [0]]))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def _best_epsilon(e, z_range):
    mu, sigma = e.mean(), e.std()
    if sigma < 1e-12 or mu < 1e-12:
        return None
    best_score, best_eps = -np.inf, None
    for z in z_range:
        eps = mu + z * sigma
        above = e > eps
        if not above.any():
            continue
        below = e[~above]
        n_groups = len(flags_to_sequences(above))
        d_mu = (mu - below.mean()) / mu
        d_sigma = (sigma - below.std()) / sigma
        score = (d_mu + d_sigma) / (above.sum() + n_groups ** 2)
        if score > best_score:
            best_score, best_eps = score, eps
    return best_eps


def _prune(e, seqs, eps, min_pct_decrease):
    """Drop flagged groups whose peak is not clearly above the next highest peak."""
    below = e[e <= eps]
    floor = below.max() if len(below) else 0.0
    ranked = sorted(((e[s:t + 1].max(), (s, t)) for s, t in seqs), reverse=True)
    peaks = [p for p, _ in ranked] + [floor]
    last_keep = -1
    for i in range(len(ranked)):
        if peaks[i] > 0 and (peaks[i] - peaks[i + 1]) / peaks[i] >= min_pct_decrease:
            last_keep = i
    return [seq for _, seq in ranked[:last_keep + 1]]


def dynamic_threshold(scores, window=2000, z_range=np.arange(2.5, 12.0, 0.5),
                      min_pct_decrease=0.13):
    """Returns (point flags, list of (start, end) anomaly sequences)."""
    scores = np.asarray(scores, dtype=float)
    T = len(scores)
    bounds = list(range(0, T, window))
    if len(bounds) > 1 and T - bounds[-1] < window // 2:
        bounds.pop()
    bounds.append(T)
    flags = np.zeros(T, dtype=bool)
    for a, b in zip(bounds[:-1], bounds[1:]):
        e = scores[a:b]
        eps = _best_epsilon(e, z_range)
        if eps is None:
            continue
        seqs = flags_to_sequences(e > eps)
        for s, t in _prune(e, seqs, eps, min_pct_decrease):
            flags[a + s:a + t + 1] = True
    return flags, flags_to_sequences(flags)
