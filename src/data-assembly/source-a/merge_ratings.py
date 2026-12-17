"""
Post-rating step for Source A; merges the two rating sheets into one row per line

Run from the repo root:

    python -m src.data.source-a.merge_ratings

Reads   data/source_a/rating_one.csv, data/source_a/rating_two.csv
Writes  data/source_a/final_ratings.csv     columns: id, line, rating, theme, notes   (overwritten on each run)

the only warning this script provides is for lines rated 2 with no theme, since the profile needs a theme for every included line.
"""
import re
import sys
from pathlib import Path

import pandas as pd

DIR = Path("data/source_a")
SHEETS = [DIR / "rating_one.csv", DIR / "rating_two.csv"]
OUT = DIR / "final_ratings.csv"

THEMES = ["self_description", "motivations_values", "fears_vulnerabilities", "self_explanation"]
THEME_ALIASES = {
    "self_desc": "self_description", 
    "m_v": "motivations_values", 
    "f_v": "fears_vulnerabilities", 
    "self_exp": "self_explanation",
}


def norm_theme(t):
    t = re.sub(r"[^a-z]+", "_", str(t).strip().lower()).strip("_")
    return THEME_ALIASES.get(t, t) if t else ""


def load(path):
    d = pd.read_csv(path, keep_default_na=False)
    assert d["id"].is_unique, f"{path.name}: duplicate ids"
    d["rating"] = pd.to_numeric(d["rating"].replace("", pd.NA), errors="coerce")
    d["theme"] = d["theme"].map(norm_theme)
    d["sheet"] = path.name
    return d


def main():
    sheets = [load(p) for p in SHEETS]
    problems = []
    for d in sheets:
        missing = d[d["rating"].isna()]
        if len(missing):
            problems.append(f"{d['sheet'].iat[0]}: {len(missing)} unrated lines (first ids: {missing['id'].tolist()[:10]})")
        bad = d[d["rating"].notna() & ~d["rating"].isin([0, 1, 2])]
        if len(bad):
            problems.append(f"{d['sheet'].iat[0]}: ratings other than 0/1/2 on ids {bad['id'].tolist()[:10]}")
        unk = d[(d["theme"] != "") & ~d["theme"].isin(THEMES)]
        if len(unk):
            problems.append(f"{d['sheet'].iat[0]}: unknown themes {sorted(set(unk['theme']))} "
                            f"(add them to THEME_ALIASES or fix the sheet)")
    a, b = sheets
    both = a.merge(b, on="id", suffixes=("_a", "_b"))
    if len(both):
        r = both[both["rating_a"] != both["rating_b"]]
        t = both[(both["rating_a"] == both["rating_b"]) & (both["rating_a"] >= 1)
                 & (both["theme_a"] != both["theme_b"])]
        if len(r):
            problems.append(f"{len(r)} shared lines have different ratings (ids {r['id'].tolist()[:10]})")
        if len(t):
            problems.append(f"{len(t)} shared lines have different themes (ids {t['id'].tolist()[:10]})")
    if problems:
        print("NOT MERGED. Fix these first:\n  - " + "\n  - ".join(problems))
        sys.exit(1)

    final = pd.concat([a, b]).drop_duplicates("id", keep="first")
    final["rating"] = final["rating"].astype(int)
    final.loc[final["rating"] == 0, "theme"] = ""        # a theme on an excluded line means nothing
    keep = [c for c in ("id", "line", "rating", "theme", "notes") if c in final.columns]
    final[keep].sort_values("id").to_csv(OUT, index=False, encoding="utf-8")

    print(f"wrote {OUT}: {len(final)} lines ({len(both)} were shared and agree)")
    print("\nratings:", final["rating"].value_counts().sort_index().to_dict())
    inc = final[final["rating"] >= 1]
    print("\nlines per theme (rating >= 1 | rating == 2):")
    for th in THEMES:
        print(f"  {th:24s}{int((inc['theme'] == th).sum()):>4d} | {int(((final['theme'] == th) & (final['rating'] == 2)).sum()):>3d}")
    no_theme = final[(final["rating"] >= 1) & (final["theme"] == "")]
    if len(no_theme):
        print(f"\nWARNING: {len(no_theme)} lines rated 1 or 2 have no theme "
              f"({int((no_theme['rating'] == 2).sum())} of them rated 2). ids: {no_theme['id'].tolist()[:15]}")


if __name__ == "__main__":
    main()