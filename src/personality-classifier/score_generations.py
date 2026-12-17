"""
scores one full generation run with the personality scorer and places it between real Other and
real Astarion, using the dev calibration(calibrate.py).

    python -m src.personality-classifier.score_generations \
        --run results/generations/<run_id>.jsonl \
        --calibration results/personality/calibration_dev_<scorer>.json \
        --scorer <scorer>

The generated lines (the `output` field) go through the same preprocess() as the real lines,
are pooled into one text, and scored. For each trait:

    position = (score - mean_other) / (mean_astarion - mean_other)
        0 = reads like the other companions, 1 = reads like real Astarion
        above 1 overshoots; below 0 reads further from Astarion than Other does

the printed summary averages position over the diagnostic traits only (traits where real Astarion
and real Other windows separated during calibration). these were conscientiousness and neuroticism
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .scorer import get_scorer
from src.preprocess import preprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/generations/<run_id>.jsonl")
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--out-dir", default="results/personality")
    args = ap.parse_args()

    cal = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    assert cal["scorer"] == args.scorer, "calibration was made with a different scorer"

    recs = [json.loads(l) for l in Path(args.run).read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = [preprocess(r["output"]) for r in recs]
    if len(texts) != cal["k"]:
        print(f"warning - scoring {len(texts)} lines, but calibration windows have k={cal['k']}")

    score = get_scorer(args.scorer)
    pooled = np.asarray(score([" ".join(texts)]), dtype=float)[0]    # one 5-vector for the whole set
    per_line = np.asarray(score(texts), dtype=float)                 

    w_ast = np.asarray(cal["windows"]["astarion"])
    w_oth = np.asarray(cal["windows"]["other"])
    rows = []
    for j, t in enumerate(cal["table"]):
        x = float(pooled[j])
        denom = t["mean_astarion"] - t["mean_other"]
        rows.append(dict(
            trait=t["trait"], diagnostic=t["diagnostic"], score=x,
            position=(x - t["mean_other"]) / denom if denom != 0 else None,
            z_from_astarion=(x - t["mean_astarion"]) / t["sd_astarion"] if t["sd_astarion"] > 0 else None,
            share_of_astarion_windows_below=float((w_ast[:, j] < x).mean()),
            share_of_other_windows_below=float((w_oth[:, j] < x).mean()),
        ))

    table = pd.DataFrame(rows)
    diag = table[table["diagnostic"] & table["position"].notna()]
    summary = float(diag["position"].mean()) if len(diag) else None
    print(table.round(3).to_string(index=False))
    print("mean position over diagnostic traits:", None if summary is None else round(summary, 3))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{Path(args.run).stem}.personality.json"
    path.write_text(json.dumps(dict(
        run=args.run, scorer=args.scorer, calibration=args.calibration, k_scored=len(texts),
        traits=rows, mean_position_diagnostic=summary, per_line_scores=per_line.tolist(),
    ), indent=2), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()