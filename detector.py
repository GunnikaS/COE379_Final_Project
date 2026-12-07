"""LSTM next step predictor for telemetry anomaly detection.

Idea: train on anomaly free telemetry so the model learns what "normal" looks
like. At test time predict the next value of the telemetry channel from a
sliding window of past values (plus command features). A large, sustained
prediction error means the spacecraft is behaving differently than the model
expects, so the error is smoothed and compared against a dynamic threshold.
"""
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from thresholding import dynamic_threshold


class LSTMNet(nn.Module):
    def __init__(self, n_features, hidden=80, layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                      # x: (batch, l_s, n_features)
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def make_windows(arr, l_s):
    """X[i] = arr[i : i + l_s] (all features), y[i] = arr[i + l_s, 0] (next telemetry value)."""
    arr = np.asarray(arr, dtype=np.float32)
    n = len(arr) - l_s
    if n <= 0:
        raise ValueError(f"series of length {len(arr)} is too short for window {l_s}")
    idx = np.arange(l_s)[None, :] + np.arange(n)[:, None]
    return arr[idx], arr[l_s:, 0]


class LSTMDetector:
    def __init__(self, l_s=250, hidden=80, layers=2, dropout=0.3, lr=1e-3, batch_size=70,
                 epochs=35, patience=10, min_delta=3e-4, smooth_window=30,
                 threshold_window=2000, seed=0, device=None, verbose=False):
        self.l_s, self.hidden, self.layers, self.dropout = l_s, hidden, layers, dropout
        self.lr, self.batch_size, self.epochs = lr, batch_size, epochs
        self.patience, self.min_delta = patience, min_delta
        self.smooth_window, self.threshold_window = smooth_window, threshold_window
        self.seed, self.verbose = seed, verbose
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ---------- training ----------
    def fit(self, train):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X, y = make_windows(train, self.l_s)
        n_val = max(1, int(0.2 * len(X)))             # chronological split, last 20% for validation
        Xtr, ytr, Xva, yva = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]

        self.model = LSTMNet(X.shape[2], self.hidden, self.layers, self.dropout).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        best, best_state, wait = np.inf, None, 0
        self.history = []

        for ep in range(self.epochs):
            self.model.train()
            order = rng.permutation(len(Xtr))
            for i in range(0, len(order), self.batch_size):
                b = order[i:i + self.batch_size]
                xb = torch.from_numpy(Xtr[b]).to(self.device)
                yb = torch.from_numpy(ytr[b]).to(self.device)
                opt.zero_grad()
                loss_fn(self.model(xb), yb).backward()
                opt.step()
            val = float(np.mean((self._predict(Xva) - yva) ** 2))
            self.history.append(val)
            if self.verbose:
                print(f"epoch {ep + 1:02d} val mse {val:.6f}")
            if val < best - self.min_delta:           # early stopping
                best, best_state, wait = val, deepcopy(self.model.state_dict()), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    # ---------- inference ----------
    @torch.no_grad()
    def _predict(self, X, batch=512):
        self.model.eval()
        out = []
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).to(self.device)
            out.append(self.model(xb).cpu().numpy())
        return np.concatenate(out)

    def score(self, test):
        """Smoothed absolute prediction error, one value per test time step.
        The first l_s steps have no full window, so they get the median score (never flagged)."""
        X, y = make_windows(test, self.l_s)
        pred = self._predict(X)
        err = np.abs(pred - y)
        smooth = pd.Series(err).ewm(span=self.smooth_window, adjust=False).mean().values
        self.last_pred = np.concatenate([np.full(self.l_s, np.nan), pred])
        return np.concatenate([np.full(self.l_s, np.median(smooth)), smooth])

    def detect(self, scores):
        """Returns (point flags, anomaly sequences). Flag = 1 means the ML label is 'anomalous'."""
        return dynamic_threshold(scores, window=self.threshold_window)
