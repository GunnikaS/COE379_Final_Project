"""Figures for the safety layer results, from results/safety_steps.csv (written by run_safety.py).

    python plot_safety.py                 -> results/safety_overview.png, results/safety_zoom.png

Overview: battery voltage against the minimum for the current mode, with injected faults shaded,
and three strips underneath: injected faults, steps the LSTM flagged, and steps Lean added.
Zoom: the same view around the first voltage sag Lean caught.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thresholding import flags_to_sequences

# floors must match minVoltage in SafetyLayer.lean
FLOOR_MV = {"safe": 6400, "eclipse": 6800, "nominal": 7000, "payload": 7200}

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
VOLT = "#257de0"        # blue: voltage line
LSTM = "#257de0"        # blue: LSTM flags
LEAN = "#f47230"        # orange: steps Lean added
SAG, SPIKE = "#f2a600", "#6a4ce2"   # fault types


def fault_events(df):
    """Split injected faults into voltage sags and current spikes."""
    sags, spikes = [], []
    v = df.voltage_mv.values
    for s, e in flags_to_sequences(df.fault.values):
        before = np.median(v[max(0, s - 20):s]) if s > 0 else v[s]
        (sags if before - v[s:e + 1].min() > 500 else spikes).append((s, e))
    return sags, spikes


def strip(ax, y, seqs, color, label):
    ax.broken_barh([(s, e - s + 1) for s, e in seqs], (y - 0.3, 0.6), facecolors=color, linewidth=0)
    ax.text(-0.01, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=9, color=INK2)


def draw(df, path, title, x0=None, x1=None):
    x0 = 0 if x0 is None else x0
    x1 = len(df) - 1 if x1 is None else x1
    d = df.iloc[x0:x1 + 1]
    t = d.t.values
    ml = (d.ml_label == "anomalous").values
    fin = (d.final_label == "anomalous").values
    added = fin & ~ml
    sags, spikes = fault_events(d.reset_index(drop=True))
    shift = lambda seqs: [(s + t[0], e + t[0]) for s, e in seqs]

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.08})
    for a in (ax, ax2):
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.spines["left"].set_color(INK2); a.spines["bottom"].set_color(INK2)
        a.tick_params(colors=INK2, labelsize=9)

    for s, e in shift(sags):
        ax.axvspan(s, e, color=SAG, alpha=0.18, linewidth=0)
    for s, e in shift(spikes):
        ax.axvspan(s, e, color=SPIKE, alpha=0.12, linewidth=0)
    ax.plot(t, d.voltage_mv, color=VOLT, lw=1.2, label="battery voltage")
    ax.step(t, d["mode"].map(FLOOR_MV), where="post", color=INK, lw=1.2, ls="--",
            label="minimum for current mode (Lean)")
    ax.scatter(t[added], d.voltage_mv.values[added], s=10, color=LEAN, zorder=3,
               label="Lean override (below floor)")
    ax.set_ylabel("voltage (mV)", color=INK2, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    handles += [plt.Rectangle((0, 0), 1, 1, color=SAG, alpha=0.35),
                plt.Rectangle((0, 0), 1, 1, color=SPIKE, alpha=0.25)]
    labels += ["injected voltage sag", "injected current spike"]
    ax.legend(handles, labels, fontsize=8, frameon=False, ncol=3, loc="lower left",
              bbox_to_anchor=(0, 1.0))
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=52)

    strip(ax2, 2, shift(sags + spikes), INK2, "injected fault")
    strip(ax2, 1, [(s + t[0], e + t[0]) for s, e in flags_to_sequences(ml)], LSTM, "LSTM flagged")
    strip(ax2, 0, [(s + t[0], e + t[0]) for s, e in flags_to_sequences(added)], LEAN, "Lean added")
    ax2.set_yticks([]); ax2.set_ylim(-0.6, 2.6); ax2.spines["left"].set_visible(False)
    ax2.set_xlabel("time step (10 s each)", color=INK2, fontsize=9)
    ax2.set_xlim(t[0], t[-1])
    fig.text(0.01, 0.005, "Simulated EPS data (emit_lines.py, seed 1). Floors are stated assumptions "
             "for a two-cell Li-ion pack.", fontsize=7.5, color=INK2)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="results/safety_steps.csv")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    df = pd.read_csv(args.steps)
    out = Path(args.out)
    draw(df, out / "safety_overview.png",
         "Battery voltage vs. mode floor, with the steps each layer flagged")

    added = ((df.final_label == "anomalous") & (df.ml_label != "anomalous")).values
    seqs = flags_to_sequences(added)
    if seqs:
        s, e = max(seqs, key=lambda q: q[1] - q[0])      # the longest run of Lean overrides
        draw(df, out / "safety_zoom.png", f"Close-up: Lean overrides during a voltage sag (steps {s} to {e})",
             max(0, s - 150), min(len(df) - 1, e + 150))


if __name__ == "__main__":
    main()
