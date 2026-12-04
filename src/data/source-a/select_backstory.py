"""
Extra check for Source A: find lines about what was done to him, or what he planned, since a lot of the randomly sampled lines were rated a 1/2, indicating we may have missed valuable info

select (once):
    python -m src.data.source-a.select_backstory
  Reads   data/final/classifier_meta.csv (train-split Astarion lines), data/source_a/final_ratings.csv
  Writes  data/source_a/rating_backstory.csv     fill in rating (0/1/2) and theme, same rubric as before
          data/source_a/backstory_key.csv        which cue matched; open only after rating
          data/source_a/backstory_params.json    cues, parameters, input hash (copy into DECISIONS.md)

after rating:
    python -m src.data.source-a.select_backstory --finish
  Validates the ratings and writes data/source_a/final_ratings_backstory.csv (same columns as
  final_ratings.csv plus the cue group). doesn't touch final_ratings.csv. 

Lines already rated in the main pass are excluded. This is a targeted sample towards Astarion's backstory.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .merge_ratings import THEMES, norm_theme

META = Path("data/final/classifier_meta.csv")
DIR = Path("data/source_a")
MAIN = DIR / "final_ratings.csv"
SHEET = DIR / "rating_backstory.csv"
KEY = DIR / "backstory_key.csv"
PARAMS = DIR / "backstory_params.json"
FINAL = DIR / "final_ratings_backstory.csv"
SEED = 0
PER_GROUP = 25        
FORCE = "--force" in sys.argv
FINISH = "--finish" in sys.argv

# Regexes, case-insensitive, matched on line_clean (unmasked, so the former master's name is visible).
CUES = {
    "done_to_me": [r"\b(?:did|made|had|forced|left|took|gave|taught|told|kept|put|sent|turned) me\b",
                   r"\bdid (?:it|that|this|things) to me\b", r"\bto me\b.*\bhe\b", r"\bhe\b.*\bto me\b"],
    "past_plan": [r"\bI had (?:a|my) plan\b", r"\bmy plan was\b", r"\bI planned\b"],
    "former_master": [r"\bCazador\b", r"\bmy master\b", r"\bmy former master\b"],
}
# ------------------------------------------------------------------------------
COMPILED = {g: [re.compile(p, re.I) for p in pats] for g, pats in CUES.items()}


def groups_for(text):
    hits = {}
    for g, rxs in COMPILED.items():
        m = [rx.search(text).group(0) for rx in rxs if rx.search(text)]
        if m:
            hits[g] = m
    return hits


def select():
    if SHEET.exists() and not FORCE:
        sys.exit(f"{SHEET} exists. Re-running would change which lines get rated; pass --force only if "
                 "nothing has been rated yet.")
    meta = pd.read_csv(META, keep_default_na=False)
    df = meta[(meta["split"] == "train") & (meta["label"] == 1)].copy().reset_index(drop=True)
    done = set(pd.read_csv(MAIN, keep_default_na=False)["id"])
    df = df[~df["id"].isin(done)]
    print(f"train-split Astarion lines not yet rated: {len(df)}")

    hits = [groups_for(t) for t in df["line_clean"]]
    for g in CUES:
        df[g] = [g in h for h in hits]
    df["cues"] = ["; ".join(f"{g}:{m.lower()}" for g, ms in h.items() for m in ms) for h in hits]

    picked = {}
    print(f"\n{'group':16s}{'available':>10s}{'sampled':>9s}")
    for k, g in enumerate(CUES):
        pool = df[df[g]]
        take = pool.sample(n=min(PER_GROUP, len(pool)), random_state=SEED + k)
        print(f"{g:16s}{len(pool):>10d}{len(take):>9d}")
        for i in take["id"]:
            picked.setdefault(int(i), []).append(g)
    print(f"{len(picked)} distinct lines to rate")
    if len(picked) < 20:
        print("WARNING: very few lines found; check the cue regexes against your data.")

    ctx = [c for c in ("synopsis", "context_note") if c in df.columns]
    chosen = df[df["id"].isin(picked)]
    sheet = chosen[["id", "line_clean", *ctx]].rename(columns={"line_clean": "line"})
    sheet = sheet.sample(frac=1, random_state=SEED)
    sheet["rating"], sheet["theme"], sheet["notes"] = "", "", ""
    DIR.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(SHEET, index=False, encoding="utf-8")
    chosen[["id", "line_clean", "cues"]].assign(
        picked_for=chosen["id"].map(lambda i: "; ".join(picked[int(i)]))
    ).to_csv(KEY, index=False, encoding="utf-8")
    PARAMS.write_text(json.dumps(dict(seed=SEED, per_group=PER_GROUP, cues=CUES, n_selected=len(picked),
                                      input=str(META), input_sha256=hashlib.sha256(META.read_bytes()).hexdigest()),
                                 indent=2), encoding="utf-8")
    print(f"\nwrote {SHEET} ({len(sheet)} lines), {KEY}, {PARAMS}")


def finish():
    d = pd.read_csv(SHEET, keep_default_na=False)
    d["rating"] = pd.to_numeric(d["rating"].replace("", pd.NA), errors="coerce")
    d["theme"] = d["theme"].map(norm_theme)
    problems = []
    if d["rating"].isna().any():
        problems.append(f"{int(d['rating'].isna().sum())} unrated lines (ids {d[d['rating'].isna()]['id'].tolist()[:10]})")
    if (d["rating"].notna() & ~d["rating"].isin([0, 1, 2])).any():
        problems.append("ratings other than 0/1/2")
    unk = d[(d["theme"] != "") & ~d["theme"].isin(THEMES)]
    if len(unk):
        problems.append(f"unknown themes {sorted(set(unk['theme']))} (see THEME_ALIASES in merge_ratings.py)")
    if problems:
        sys.exit("NOT FINISHED. Fix these first:\n  - " + "\n  - ".join(problems))
    d["rating"] = d["rating"].astype(int)
    d.loc[d["rating"] == 0, "theme"] = ""
    key = pd.read_csv(KEY, keep_default_na=False)[["id", "picked_for"]]
    out = d.merge(key, on="id", validate="one_to_one")
    keep = [c for c in ("id", "line", "rating", "theme", "notes", "picked_for") if c in out.columns]
    out[keep].sort_values("id").to_csv(FINAL, index=False, encoding="utf-8")

    print(f"wrote {FINAL}: {len(out)} lines")
    print("ratings:", out["rating"].value_counts().sort_index().to_dict())
    print("\nprecision of each backstory cue group (share rated 2; a line can be in more than one):")
    for g in CUES:
        s = out[out["picked_for"].str.contains(g)]
        print(f"  {g:16s}{int((s['rating'] == 2).sum())}/{len(s)}")
    print("\nlines per theme (rated 1 | rated 2):")
    for th in THEMES:
        print(f"  {th:24s}{int(((out['theme'] == th) & (out['rating'] == 1)).sum()):>4d} | "
              f"{int(((out['theme'] == th) & (out['rating'] == 2)).sum()):>3d}")
    nt = out[(out["rating"] >= 1) & (out["theme"] == "")]
    if len(nt):
        print(f"WARNING: {len(nt)} lines rated 1 or 2 have no theme (ids {nt['id'].tolist()[:15]})")


if __name__ == "__main__":
    finish() if FINISH else select()