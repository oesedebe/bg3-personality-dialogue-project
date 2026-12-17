"""
this file calibrates the personality scorer on REAL dev lines. (dev so we avoid circulation by using training data, since that was used to create sources a and c)

    python -m src.personality-classifier.calibrate --scorer <name> --k 12

we take this approach because a single Big Five score generated from Astarion's lines is too strict.
Instead, we want to take the average of each trait and, in the process, decide if any trait is not 
particularly different between the two classes.

Samples N windows of K lines from the dev Astarion lines (label 1) and from the dev Other
lines (label 0), scores every window, and saves per-trait means, spreads, and separation,
plus the raw window scores (used later to place a generated set inside each distribution).

Use K equal to the number of lines in a generated set (12 scenarios -> k=12).

"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .scorer import TRAITS, get_scorer

def sample_windows(texts, k, n, rng):
    return [" ".join(texts[i] for i in rng.choice(len(texts), size=k, replace=False)) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--dev", default="data/final/clf_dev.csv")
    ap.add_argument("--k", type=int, default=12, help="lines per window")
    ap.add_argument("--n-windows", type=int, default=300)
    ap.add_argument("--min-d", type=float, default=0.5, help="|Cohen's d| needed to call a trait diagnostic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/personality")
    args = ap.parse_args()

    dev = pd.read_csv(args.dev, keep_default_na=False)
    rng = np.random.default_rng(args.seed)
    score = get_scorer(args.scorer)

    raw = {}
    for label in (0, 1):
        texts = dev.loc[dev["label"] == label, "text"].tolist()
        raw[label] = np.asarray(score(sample_windows(texts, args.k, args.n_windows, rng)), dtype=float)

    y = np.r_[np.zeros(args.n_windows), np.ones(args.n_windows)]
    rows = []
    for j, trait in enumerate(TRAITS):
        m0, m1 = raw[0][:, j].mean(), raw[1][:, j].mean()
        s0, s1 = raw[0][:, j].std(ddof=1), raw[1][:, j].std(ddof=1)
        pooled = float(np.sqrt((s0 ** 2 + s1 ** 2) / 2))
        d = float((m1 - m0) / pooled) if pooled > 0 else 0.0
        auc = float(roc_auc_score(y, np.r_[raw[0][:, j], raw[1][:, j]]))
        rows.append(dict(trait=trait, mean_other=float(m0), mean_astarion=float(m1),
                         sd_other=float(s0), sd_astarion=float(s1),
                         cohens_d=d, window_auc=auc, diagnostic=bool(abs(d) >= args.min_d)))

    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"calibration_dev_{args.scorer}.json"
    path.write_text(json.dumps(dict(
        scorer=args.scorer, k=args.k, n_windows=args.n_windows, seed=args.seed, min_d=args.min_d,
        dev_file=args.dev, dev_sha256=hashlib.sha256(Path(args.dev).read_bytes()).hexdigest(),
        table=rows, windows={"other": raw[0].tolist(), "astarion": raw[1].tolist()},
    ), indent=2), encoding="utf-8")
    table.to_csv(out_dir / f"calibration_dev_{args.scorer}.csv", index=False)
    print("wrote", path)


if __name__ == "__main__":
    main()