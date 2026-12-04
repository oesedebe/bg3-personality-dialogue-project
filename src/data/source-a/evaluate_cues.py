"""
Second post-rating step for Source A; evaluates how well did the cue lists find the lines we rated as useful

Run from the repo root after merge_ratings.py:

    python -m src.data.source-a.evaluate_cues

Reads   data/source_a/final_ratings.csv, data/source_a/selection_key.csv
Writes  data/source_a/cue_precision.csv     one row per individual cue (theme, tier, matched text)

Prints
  1. MISS RATE: among the random lines that matched no cue, the share you rated 2 (and 1 or 2).
  2. PRECISION by theme and tier: among selected lines that matched, the share rated 2.
  3. Does the cue theme agree with the theme YOU assigned? (rated-2 lines only)
  4. Does a higher automatic score mean a better line? (rate of 2s by score, plus an AUC)
  5. Per-cue precision, with suggested promote/demote/drop flags.
  6. Rated-2 lines per theme: the number that decides which themes the profile can support.

the following are caveats:
  - The selected lines are the TOP of each cue's ranking, not a random sample of all matches, so
    precision describes the selected lines. It is not the precision over all ~2,000 train lines.
  - Only the random no-cue lines are a proper random sample. Therefore, the miss rate is the clean estimate.
"""
import math
from pathlib import Path

import pandas as pd

DIR = Path("data/source_a")
THEMES = ["self_description", "motivations_values", "fears_vulnerabilities", "self_explanation"]
CUE_THEMES = THEMES + ["emotion"]
MIN_CUE_N = 5          # a cue needs at least this many rated lines to get a promote/demote flag
THIN_THEME = 10        # fewer rated-2 lines than this: the theme is too thin to write from


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def pct(k, n):
    return "n/a" if n == 0 else f"{k}/{n} = {k / n:.0%}"


def auc(score, positive):
    """Probability a random rated-2 line outscores a random non-2 line (ties count half)."""
    s = pd.Series(score).reset_index(drop=True)
    pos = pd.Series(positive).reset_index(drop=True).astype(bool)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = s.rank()
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main():
    fin = pd.read_csv(DIR / "final_ratings.csv", keep_default_na=False)
    key = pd.read_csv(DIR / "selection_key.csv", keep_default_na=False)
    df = key.merge(fin[["id", "rating", "theme"]], on="id", how="left", validate="one_to_one")
    unrated = int(df["rating"].isna().sum())
    if unrated:
        raise SystemExit(f"{unrated} selected lines have no final rating. Run merge_ratings first.")
    df["rating"] = df["rating"].astype(int)
    df["is2"] = df["rating"] == 2
    random_pool = df["picked_for"].str.contains("random_no_cue")
    cued = df[~random_pool]
    print(f"{len(df)} rated lines: {len(cued)} cue-matched, {int(random_pool.sum())} random no-cue\n")

    # 1. miss rate
    r = df[random_pool]
    k2, k12 = int(r["is2"].sum()), int((r["rating"] >= 1).sum())
    lo, hi = wilson(k2, len(r))
    print("1. MISS RATE (random lines that matched no cue)")
    print(f"   rated 2:      {pct(k2, len(r))}   (95% CI {lo:.0%} to {hi:.0%})")
    print(f"   rated 1 or 2: {pct(k12, len(r))}")
    print("   Each rated-2 line here is something the cues cannot find. Read them: they show which")
    print("   cues to add.\n")
    missed = r[r["is2"]][["id", "line_clean", "theme"]]
    if len(missed):
        print(missed.to_string(index=False, max_colwidth=90), "\n")

    # 2. precision by theme and tier
    print("2. PRECISION BY THEME (selected lines that matched; strong = 2 points, weak = 1)")
    print(f"   {'theme':24s}{'strong rated 2':>20s}{'weak rated 2':>20s}")
    for th in CUE_THEMES:
        s, w = cued[cued[th] == 2], cued[cued[th] == 1]
        print(f"   {th:24s}{pct(int(s['is2'].sum()), len(s)):>20s}{pct(int(w['is2'].sum()), len(w)):>20s}")
    print()

    # 3. cue theme vs your theme
    inc = df[df["is2"] & (df["theme"] != "")]
    print("3. CUE THEME vs YOUR THEME (rated-2 lines; cells = lines where that cue theme fired)")
    tab = pd.DataFrame({ct: [int(((inc["theme"] == at) & (inc[ct] > 0)).sum()) for at in THEMES]
                        for ct in CUE_THEMES}, index=pd.Index(THEMES, name="your theme"))
    tab["no cue"] = [int(((inc["theme"] == at) & (inc[CUE_THEMES].sum(axis=1) == 0)).sum()) for at in THEMES]
    tab["total"] = inc["theme"].value_counts().reindex(THEMES).fillna(0).astype(int).values
    print(tab.to_string(), "\n   Large numbers on the diagonal mean the cues find that theme's lines.\n")

    # 4. does the score order lines sensibly
    print("4. DOES A HIGHER SCORE MEAN A BETTER LINE? (cue-matched lines only)")
    by = cued.groupby("total")["is2"].agg(["size", "sum"]).rename(columns={"size": "lines", "sum": "rated_2"})
    by["share_2"] = (by["rated_2"] / by["lines"]).round(2)
    print(by.sort_index(ascending=False).to_string())
    print(f"   AUC (rated 2 vs not): {auc(cued['total'], cued['is2']):.2f}   (0.5 = no better than chance)")
    print("   The selected lines are already the top-ranked, so the score range is narrow.\n")

    # 5. per-cue precision
    rows = []
    for _, line in cued.iterrows():
        for item in filter(None, str(line["cues"]).split("; ")):
            th, tier, text = item.split(":", 2)
            rows.append(dict(theme=th, tier=tier, cue=text.lower(), is2=line["is2"], rated=line["rating"] >= 1))
    cue = pd.DataFrame(rows)
    if cue.empty:
        print("5. no cue matches recorded")
    else:
        g = cue.groupby(["theme", "tier", "cue"]).agg(lines=("is2", "size"), rated_2=("is2", "sum"),
                                                      rated_1_or_2=("rated", "sum")).reset_index()
        g["precision"] = (g["rated_2"] / g["lines"]).round(2)
        def flag(r):
            if r["lines"] < MIN_CUE_N:
                return ""
            if r["tier"] == "weak" and r["precision"] == 0:
                return "drop?"
            if r["tier"] == "strong" and r["precision"] < 0.5:
                return "demote?"
            if r["tier"] == "weak" and r["precision"] >= 0.5:
                return "promote?"
            return ""
        g["flag"] = g.apply(flag, axis=1)
        g = g.sort_values(["theme", "tier", "lines"], ascending=[True, True, False])
        g.to_csv(DIR / "cue_precision.csv", index=False, encoding="utf-8")
        print(f"5. PER-CUE PRECISION (cues with >= {MIN_CUE_N} rated lines; all cues in cue_precision.csv)")
        shown = g[g["lines"] >= MIN_CUE_N]
        print(shown.to_string(index=False) if len(shown) else "   (no cue has enough lines yet)")
        print("   Flags are prompts, not rules: read the lines before changing a cue.\n")

    # 6. theme support
    print("6. RATED-2 LINES PER THEME (what the profile can be written from)")
    for th in THEMES:
        n2 = int(((df["theme"] == th) & df["is2"]).sum())
        n1 = int(((df["theme"] == th) & (df["rating"] == 1)).sum())
        note = "   <-- THIN: merge or drop?" if n2 < THIN_THEME else ""
        print(f"   {th:24s}{n2:>4d} rated 2, {n1:>3d} rated 1{note}")
    print(f"\nwrote {DIR / 'cue_precision.csv'}")


if __name__ == "__main__":
    main()