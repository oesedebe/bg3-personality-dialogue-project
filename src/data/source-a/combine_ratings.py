"""
Final step for Source A; this combines the main and backstory ratings into one table, and lists the lines the profile
will be written from.

Run from the repo root:

    python -m src.data.source-a.combine_ratings

Reads   data/source_a/final_ratings.csv, data/source_a/final_ratings_backstory.csv
Writes  data/source_a/all_ratings.csv      every rated line from both passes
        data/source_a/profile_lines.csv    rated-2 lines only, sorted by theme

"""
import sys
from pathlib import Path

import pandas as pd

DIR = Path("data/source_a")
MAIN, BACK = DIR / "final_ratings.csv", DIR / "final_ratings_backstory.csv"
B_PROMPT = Path("src/generation/prompts/source_b_namefree.txt")      # printed as the length target, since this is our only other source with a paragraph 
THEMES = ["self_description", "motivations_values", "fears_vulnerabilities", "self_explanation"]


def main():
    main_df = pd.read_csv(MAIN, keep_default_na=False)
    back = pd.read_csv(BACK, keep_default_na=False)
    main_df["pass"] = "main"
    back["pass"] = "backstory"
    allr = pd.concat([main_df, back.drop(columns=[c for c in ["picked_for"] if c in back.columns])],
                     ignore_index=True)

    problems = []
    dup = allr[allr["id"].duplicated(keep=False)]
    if len(dup):
        problems.append(f"{dup['id'].nunique()} ids appear in both passes (e.g. {dup['id'].unique()[:8].tolist()})")
    allr["rating"] = pd.to_numeric(allr["rating"], errors="coerce")
    if allr["rating"].isna().any() or not allr["rating"].isin([0, 1, 2]).all():
        problems.append("some ratings are missing or not 0/1/2")
    allr["theme"] = allr["theme"].astype(str).str.strip()
    no_theme = allr[(allr["rating"] == 2) & (allr["theme"] == "")]
    if len(no_theme):
        problems.append(f"{len(no_theme)} lines rated 2 have no theme (ids {no_theme['id'].tolist()[:10]})")
    bad_theme = allr[(allr["theme"] != "") & ~allr["theme"].isin(THEMES)]
    if len(bad_theme):
        problems.append(f"unknown themes {sorted(set(bad_theme['theme']))}")
    if problems:
        sys.exit("NOT COMBINED. Fix these first:\n  - " + "\n  - ".join(problems))

    allr["rating"] = allr["rating"].astype(int)
    keep = [c for c in ("id", "line", "rating", "theme", "notes", "pass") if c in allr.columns]
    allr[keep].sort_values("id").to_csv(DIR / "all_ratings.csv", index=False, encoding="utf-8")

    prof = allr[allr["rating"] == 2].copy()
    prof["words"] = prof["line"].str.split().str.len()
    prof["theme"] = pd.Categorical(prof["theme"], THEMES, ordered=True)
    prof = prof.sort_values(["theme", "id"])
    prof[[c for c in ("theme", "id", "line", "notes", "pass") if c in prof.columns]].to_csv(
        DIR / "profile_lines.csv", index=False, encoding="utf-8")

    print(f"{len(allr)} rated lines: main {int((allr['pass'] == 'main').sum())}, "
          f"backstory {int((allr['pass'] == 'backstory').sum())}")
    print("ratings:", allr["rating"].value_counts().sort_index().to_dict())
    ones = int((allr["rating"] == 1).sum())
    if ones:
        print(f"WARNING: {ones} lines are still rated 1. They are NOT in profile_lines.csv.")

    print(f"\nrated-2 lines per theme (the profile's evidence):")
    print(f"  {'theme':24s}{'total':>6s}{'main':>6s}{'backstory':>10s}{'words':>7s}")
    for th in THEMES:
        s = prof[prof["theme"] == th]
        print(f"  {th:24s}{len(s):>6d}{int((s['pass'] == 'main').sum()):>6d}"
              f"{int((s['pass'] == 'backstory').sum()):>10d}{int(s['words'].sum()):>7d}")
    print(f"  {'all':24s}{len(prof):>6d}")

    if B_PROMPT.exists():
        print(f"\nlength target: {B_PROMPT.name} is {len(B_PROMPT.read_text(encoding='utf-8').split())} words")
    else:
        print(f"\n({B_PROMPT} not found: put Source B's word count here when you size the profile)")
    print(f"\nwrote {DIR / 'all_ratings.csv'} and {DIR / 'profile_lines.csv'}")


if __name__ == "__main__":
    main()