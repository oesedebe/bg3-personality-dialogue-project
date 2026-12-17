"""
this generates two things for the personality evaluator in terms of the presentation 
- histograms for Astarion and Other classes, displaying distributions and separation of the traits from the calibration

    python -m src.data.figures.calibration_results \
        --calibration results/personality_k96_dev/calibration_dev_aleph_big5.json

Writes:
    personality_calibration.png   histograms of the window scores, one panel per usable trait
    personality_calibration.pdf   the same, vector (sharper on slides)
    personality_gap_table.csv     one row per trait: means, raw gap, window AUC, direction, usable?

What the numbers are (already discussed in presentation)
  mean_other, mean_astarion  average score of the 96-line windows of real Other / Astarion lines
  gap                        mean_astarion - mean_other, on the 0-1 scale. This is the honest effect size.
  window_auc                 chance that a random Astarion window scores HIGHER than a random Other window.
                             0.5 = no separation; near 1 = Astarion higher; near 0 = Astarion lower.
  separation                 max(window_auc, 1 - window_auc): 0.5 = none, 1.0 = perfect, direction ignored.

  ** windows are resampled from the same real lines, so separation looks stronger than it
would for independent windows. so it's important we discuss the gap(shift) rather than just the raw numbers
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ASTARION, OTHER = "#f1beb3", "#a6d6ae"


def window_auc(a, o):
    """P(a random Astarion window > a random Other window), ties count half."""
    a, o = np.asarray(a)[:, None], np.asarray(o)[None, :]
    return float(((a > o) + 0.5 * (a == o)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--usable", nargs="*", default=["neuroticism", "conscientiousness"],
                    help="traits you consider usable; these get a histogram panel and a 'yes' in the table")
    ap.add_argument("--out-dir", default="results/figures")
    args = ap.parse_args()

    cal = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    traits = [t["trait"] for t in cal["table"]]
    w_a = np.asarray(cal["windows"]["astarion"], dtype=float)
    w_o = np.asarray(cal["windows"]["other"], dtype=float)
    assert w_a.shape[1] == len(traits), "windows and table disagree on the number of traits"
    unknown = [t for t in args.usable if t not in traits]
    assert not unknown, f"unknown traits {unknown}; the calibration has {traits}"

    rows = []
    for j, tr in enumerate(traits):
        mo, ma = w_o[:, j].mean(), w_a[:, j].mean()
        t = cal["table"][j]
        if abs(mo - t["mean_other"]) > 0.002 or abs(ma - t["mean_astarion"]) > 0.002:
            print(f"WARNING: {tr}: means from the windows differ from the calibration table's means")
        auc = window_auc(w_a[:, j], w_o[:, j])
        rows.append(dict(trait=tr, mean_other=mo, mean_astarion=ma, gap=ma - mo, window_auc=auc,
                         separation=max(auc, 1 - auc),
                         direction="Astarion higher" if ma > mo else "Astarion lower",
                         usable="yes" if tr in args.usable else "no"))
    table = pd.DataFrame(rows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(out / "personality_gap_table.csv", index=False)
    print(f"{w_a.shape[0]} Astarion and {w_o.shape[0]} Other windows of k={cal['k']} lines each\n")
    print(table.round(3).to_string(index=False))

    # ---- figure: one panel per usable trait --------------------------------------------------
    plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False})
    n = len(args.usable)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.4), squeeze=False)
    for ax, tr in zip(axes[0], args.usable):
        j = traits.index(tr)
        lo = min(w_a[:, j].min(), w_o[:, j].min())
        hi = max(w_a[:, j].max(), w_o[:, j].max())
        bins = np.linspace(lo, hi, 22)
        ax.hist(w_o[:, j], bins=bins, color=OTHER, alpha=0.65, label="Other companions")
        ax.hist(w_a[:, j], bins=bins, color=ASTARION, alpha=0.65, label="Astarion")
        for arr, c in ((w_o[:, j], OTHER), (w_a[:, j], ASTARION)):
            ax.axvline(arr.mean(), color=c, linestyle="--", linewidth=2)
        r = table.iloc[j]
        ax.set_title(f"{tr.capitalize()}: Astarion {'higher' if r['gap'] > 0 else 'lower'} by {abs(r['gap']):.2f}",
                     fontsize=16)
        ax.set_xlabel(f"score of a {cal['k']}-line window (0-1)")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=14)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "personality_calibration.png", dpi=200, transparent=True)
    fig.savefig(out / "personality_calibration.pdf")
    print(f"\nwrote {out / 'personality_calibration.png'}, .pdf and personality_gap_table.csv")


if __name__ == "__main__":
    main()