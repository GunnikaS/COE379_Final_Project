"""Train one LSTM per channel on SMAP / MSL, evaluate against labeled anomalies,
compare with the Isolation Forest baseline.

Example (quick test on 5 channels):
    python run_eval.py --data-dir data --spacecraft SMAP --max-channels 5 --epochs 10
Full run (use a GPU, e.g. Colab):
    python run_eval.py --data-dir data --spacecraft both
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from baseline import IsolationForestDetector
from data import load_channel, load_label_table
from detector import LSTMDetector
from metrics import event_counts, point_counts, prf


def plot_channel(chan, test, y, scores, flags, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax[0].plot(test[:, 0], lw=0.7)
    ax[0].fill_between(range(len(y)), *ax[0].get_ylim(), where=y == 1, alpha=0.25, color="red", label="true anomaly")
    ax[0].set_title(f"{chan} telemetry"); ax[0].legend(loc="upper right")
    ax[1].plot(scores, lw=0.7, label="smoothed prediction error")
    ax[1].fill_between(range(len(flags)), 0, scores.max(), where=flags, alpha=0.25, color="orange", label="flagged")
    ax[1].legend(loc="upper right"); ax[1].set_xlabel("time step")
    fig.tight_layout(); fig.savefig(Path(out_dir) / f"{chan}.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--spacecraft", default="both", choices=["SMAP", "MSL", "both"])
    ap.add_argument("--channels", nargs="*", help="specific chan_ids, e.g. P-1 S-1")
    ap.add_argument("--max-channels", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--l-s", type=int, default=250)
    ap.add_argument("--out", default="results")
    ap.add_argument("--plot", action="store_true", help="save a figure for every evaluated channel")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(exist_ok=True)
    table = load_label_table(args.data_dir)
    if args.spacecraft != "both":
        table = table[table.spacecraft == args.spacecraft]
    ids = args.channels or table.chan_id.tolist()
    if args.max_channels:
        ids = ids[:args.max_channels]

    rows = []
    for n, chan in enumerate(ids, 1):
        train, test, y, true_seqs = load_channel(args.data_dir, chan, table)
        sc = table[table.chan_id == chan].spacecraft.iloc[0]

        lstm = LSTMDetector(l_s=args.l_s, epochs=args.epochs).fit(train)
        scores = lstm.score(test)
        flags, seqs = lstm.detect(scores)

        iso = IsolationForestDetector().fit(train)
        iflags, iseqs = iso.detect(iso.score(test))

        row = {"chan_id": chan, "spacecraft": sc, "n_true_events": len(true_seqs)}
        for name, f, s in [("lstm", flags, seqs), ("iforest", iflags, iseqs)]:
            row[f"{name}_ev"] = event_counts(true_seqs, s)
            row[f"{name}_pt"] = point_counts(y, f)
        rows.append(row)
        if args.plot:
            plot_channel(chan, test, y, scores, flags, out)
        print(f"[{n}/{len(ids)}] {chan}: true events {len(true_seqs)}, "
              f"LSTM (tp,fp,fn)={row['lstm_ev']}, IF (tp,fp,fn)={row['iforest_ev']}")

    # aggregate counts over channels, then compute precision / recall / F1
    summary = []
    groups = {"all": rows}
    for sc in sorted({r["spacecraft"] for r in rows}):
        groups[sc] = [r for r in rows if r["spacecraft"] == sc]
    for g, rs in groups.items():
        for name in ["lstm", "iforest"]:
            for level in ["ev", "pt"]:
                tp, fp, fn = (sum(r[f"{name}_{level}"][i] for r in rs) for i in range(3))
                p, r_, f = prf(tp, fp, fn)
                summary.append({"group": g, "model": name, "level": "event" if level == "ev" else "point",
                                "tp": tp, "fp": fp, "fn": fn,
                                "precision": round(p, 3), "recall": round(r_, 3), "f1": round(f, 3)})
    df = pd.DataFrame(summary)
    print("\n", df.to_string(index=False))
    df.to_csv(out / "summary.csv", index=False)
    (out / "per_channel.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
