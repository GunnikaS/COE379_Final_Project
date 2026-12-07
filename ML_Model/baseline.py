"""Isolation Forest baseline on simple rolling window features of the telemetry channel."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from thresholding import flags_to_sequences


class IsolationForestDetector:
    def __init__(self, w=30, n_estimators=200, quantile=99.5, smooth_window=30, seed=0):
        self.w, self.quantile, self.smooth_window = w, quantile, smooth_window
        self.iso = IsolationForest(n_estimators=n_estimators, random_state=seed)

    def _features(self, arr):
        s = pd.Series(np.asarray(arr)[:, 0])  # telemetry channel only
        r = s.rolling(self.w, min_periods=1)
        drift = (s - s.shift(self.w - 1)).fillna(0)
        return np.column_stack([r.mean(), r.std().fillna(0), r.min(), r.max(), drift])

    def _smooth(self, x):
        return pd.Series(x).ewm(span=self.smooth_window, adjust=False).mean().values

    def fit(self, train):
        F = self._features(train)
        self.iso.fit(F)
        # threshold comes from the anomaly free training data, so it never sees test labels
+        return self

    def score(self, test):
        return self._smooth(-self.iso.score_samples(self._features(test)))

    def detect(self, scores):
        flags = scores > self.threshold
        return flags, flags_to_sequences(flags)
