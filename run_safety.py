"""Runs the compiled Lean safety layer on the lines file and scores ML only vs ML + Lean.

Steps:
  1. python emit_lines.py --source sim            -> spacecraft_lines.csv (+ .debug.csv with ground truth)
  2. lake build                                    -> .lake/build/bin/safety
  3. python run_safety.py                          -> results/safety_summary.csv, results/safety_steps.csv

Python starts the Lean program as a subprocess, sends every line on stdin and reads one label per
line from stdout. If Lean crashes, times out, or returns the wrong number of lines, every step it
did not answer is labeled anomalous (fail closed). Each answer is read back as a FinalDecision.
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import event_counts, point_counts, prf
from schemas import FinalDecision
from thresholding import flags_to_sequences


def run_lean(lean_bin, lines, timeout_s):
    """Returns one label per input line. Anything Lean did not answer cleanly is 'anomalous'."""
    labels = ["anomalous"] * len(lines)
    try:
        proc = subprocess.run([lean_bin], input="\n".join(lines) + "\n", capture_output=True,
                              text=True, timeout=timeout_s)
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
        print(f"Lean did not run ({type(e).__name__}): every step is labeled anomalous")
        return labels, 0
    out = [l.strip() for l in proc.stdout.splitlines() if l.strip()]
    if proc.returncode != 0 or len(out) != len(lines):
        print(f"Lean exit code {proc.returncode}, {len(out)} labels for {len(lines)} lines: "
              "unanswered steps are labeled anomalous")
    n_ok = 0
    for i, lab in enumerate(out[:len(lines)]):
        if lab in ("normal", "anomalous"):
            labels[i] = lab
            n_ok += 1
    return labels, n_ok


def score(truth, flags):
    ev = event_counts(flags_to_sequences(truth), flags_to_sequences(flags))
    pt = point_counts(truth, flags)
    return ev, pt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", default="spacecraft_lines.csv")
    ap.add_argument("--lean-bin", default=".lake/build/bin/safety")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    lines = [l.rstrip("\n") for l in open(args.lines) if l.strip()]
    if lines and lines[0].lstrip().startswith("{"):
        raise SystemExit("The Lean parser reads CSV lines. Re-run: python emit_lines.py --format csv")
    debug = pd.read_csv(args.lines + ".debug.csv")          # ground truth fault column
    assert len(debug) == len(lines), "lines file and debug file have different lengths"

    final, n_ok = run_lean(args.lean_bin, lines, args.timeout)
    decisions = [FinalDecision(step=int(s), ml_label=m, final_label=f)
                 for s, m, f in zip(debug["t"], debug["ml_label"], final)]

    truth = debug["fault"].values.astype(int)
    ml = np.array([d.ml_label == "anomalous" for d in decisions])
    fin = np.array([d.final_label == "anomalous" for d in decisions])
    overrides = sum(d.overridden for d in decisions)
    # the proven property: Lean never turns an ML alarm into normal
    assert not np.any(ml & ~fin), "a step the ML flagged came back normal"

    rows = []
    for name, flags in [("ml_only", ml), ("ml_plus_lean", fin)]:
        ev, pt = score(truth, flags)
        for level, (tp, fp, fn) in [("event", ev), ("point", pt)]:
            p, r, f = prf(tp, fp, fn)
            rows.append({"system": name, "level": level, "tp": tp, "fp": fp, "fn": fn,
                         "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3)})
    summary = pd.DataFrame(rows)

    out = Path(args.out); out.mkdir(exist_ok=True)
    summary.to_csv(out / "safety_summary.csv", index=False)
    debug.assign(final_label=final).to_csv(out / "safety_steps.csv", index=False)

    print(f"Lean answered {n_ok} of {len(lines)} lines; overrides (normal -> anomalous): {overrides}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
