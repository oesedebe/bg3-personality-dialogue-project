"""
Post-rating check for Source A; checks that any lines that appeared in both sheets were rated consistently

Run from the repo root:

    python -m src.data.source-a.check_ratings

Reads   data/source_a/rating_one.csv, data/source_a/rating_two.csv
Writes  data/source_a/consistency_disagreements.csv   every shared line where the two ratings or themes differ

The shared lines are the ids that appear in both sheets.
"""
from pathlib import Path

import pandas as pd

DIR = Path("data/source_a")
FILES = {"a": DIR / "rating_one.csv", "b": DIR / "rating_two.csv"}
VALID = {0, 1, 2}


def load(path):
    d = pd.read_csv(path, keep_default_na=False)
    assert d["id"].is_unique, f"{path.name}: duplicate ids"
    d["rating"] = pd.to_numeric(d["rating"].replace("", pd.NA), errors="coerce")
    bad = d[d["rating"].notna() & ~d["rating"].isin(VALID)]
    if len(bad):
        raise SystemExit(f"{path.name}: ratings other than 0/1/2 on ids {bad['id'].tolist()[:10]}")
    d["theme"] = d["theme"].astype(str).str.strip().str.lower()
    return d


def main():
    a, b = load(FILES["a"]), load(FILES["b"])
    print(f"sheet a: {len(a)} lines, {int(a['rating'].isna().sum())} unrated")
    print(f"sheet b: {len(b)} lines, {int(b['rating'].isna().sum())} unrated")

    both = a.merge(b, on="id", suffixes=("_a", "_b"))
    print(f"\nshared lines (same id in both sheets): {len(both)}")
    unrated = both["rating_a"].isna() | both["rating_b"].isna()
    if unrated.any():
        print(f"  {int(unrated.sum())} shared lines are unrated in at least one sheet and are skipped")
    both = both[~unrated].copy()
    if both.empty:
        raise SystemExit("no shared lines with ratings in both sheets yet")

    both["diff"] = (both["rating_a"] - both["rating_b"]).abs()
    both["rating_clash"] = both["diff"] > 0
    both["hard_clash"] = both["diff"] == 2                      # one 0 and one 2
    # theme clash: this is the most important conflict - both rated >=1, both gave a theme, and the themes differ
    both["theme_clash"] = ((both["rating_a"] >= 1) & (both["rating_b"] >= 1)
                           & (both["theme_a"] != "") & (both["theme_b"] != "")
                           & (both["theme_a"] != both["theme_b"]))

    n = len(both)
    print(f"\nexact same rating:        {n - int(both['rating_clash'].sum())}/{n} "
          f"({1 - both['rating_clash'].mean():.0%})")
    print(f"differ by 1 (e.g. 1 vs 2): {int((both['diff'] == 1).sum())}")
    print(f"HARD clashes (0 vs 2):     {int(both['hard_clash'].sum())}")
    print(f"different theme, both >=1: {int(both['theme_clash'].sum())}")
    try:
        from sklearn.metrics import cohen_kappa_score
        k = cohen_kappa_score(both["rating_a"].astype(int), both["rating_b"].astype(int), weights="quadratic")
        print(f"weighted kappa (self-consistency, not inter-rater): {k:.2f}")
    except ImportError:
        print("(scikit-learn not properly imported)")
    print("\nconfusion (rows = first rating, columns = second):")
    print(pd.crosstab(both["rating_a"].astype(int), both["rating_b"].astype(int)))

    out = both[both["rating_clash"] | both["theme_clash"]].sort_values(["hard_clash", "diff"], ascending=False)
    cols = ["id", "line_a", "rating_a", "theme_a", "notes_a", "rating_b", "theme_b", "notes_b",
            "hard_clash", "theme_clash"]
    out[[c for c in cols if c in out.columns]].to_csv(DIR / "consistency_disagreements.csv",
                                                       index=False, encoding="utf-8")
    print(f"\nwrote {len(out)} lines to {DIR / 'consistency_disagreements.csv'} (hard clashes first)")


if __name__ == "__main__":
    main()