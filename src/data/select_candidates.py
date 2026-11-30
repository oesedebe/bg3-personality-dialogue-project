"""
Script for picking the lines for source A to rate by hand.

Run once from the repo root:

    python -m src.source_a.select_candidates

Reads   data/final/classifier_meta.csv              (train-split Astarion rows only from line_clean)
Writes  data/source_a/
            rating_one.csv, rating_two.csv          split into two files for each of us to score
            selection_key.csv                       why each line was picked; don't open before rating
            selection_params.json                   cue lists, parameters, input hash (for DECISIONS.md)

selection process in order:
  1. Score every train-split Astarion line against the cue lists below (strong cue = 2, weak = 1,
     once per theme, highest tier wins) and print how many lines match each theme.
  2. Flag any theme with fewer than MIN_CANDIDATES matches. then have to decide whether to merge or drop it
  3. Select stratified by theme (top PER_THEME lines per theme), plus the best lines that match
     several themes, so the sample is not dominated by self-description.
  4. Add RANDOM_NO_CUE lines that match no cue at all, to estimate what the cues miss.
  5. Split the lines between the two raters, with OVERLAP_N lines rated by both.
  The rating sheets are shuffled and show no scores or themes, so raters are not anchored by the ranking.

The script refuses to overwrite earlier output unless you pass --force (re-running after ratings
exist would silently change which lines you rated).
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---- configure ---------------------------------------------------------------
META = Path("data/final/classifier_meta.csv")
OUT_DIR = Path("data/source_a")
RATERS = ("one", "two")
SEED = 0
PER_THEME = 60         # top lines taken from each core theme
EMOTION_N = 30         # top lines taken from the emotion cues
MULTI_N = 30           # best lines matching 2+ core themes
RANDOM_NO_CUE = 50     # lines with no cue match, for estimating misses
OVERLAP_N = 50         # lines both raters rate
MIN_CANDIDATES = 30    # below this a theme is "thin" (merge or drop it; don't pad)
SHORT_WORDS = 5        # lines with fewer words than this lose a point
POINTS = {"strong": 2, "weak": 1}
FORCE = "--force" in sys.argv

# Cue lists matching our google doc; Regexes are matched case-insensitively against line_clean.
# Within a theme a line scores its HIGHEST matching tier once. Edit these BEFORE rating,
CUES = {
    "self_description": {
        "strong": [r"\bI(?:'m| am) (?:a|an|the|not|just|only|no)\b", r"\bI(?:'ve| have) always been\b",
                   r"\bI was never\b", r"\bI used to be\b",
                   r"\b(?:people|someone|men|creatures|those) like me\b", r"\bmy kind\b"],
        "weak":   [r"\bI(?:'m| am)\b", r"\bmyself\b"],
    },
    "motivations_values": {
        "strong": [r"\bI want\b", r"\bI need\b", r"\bI wish\b", r"\bI'd like\b", r"\bI deserve\b",
                   r"\bI choose\b", r"\bI won't\b", r"\bI will not\b", r"\bI refuse\b",
                   r"\bI'll never\b", r"\bnever again\b", r"\bI intend\b", r"\bI mean to\b"],
        "weak":   [r"\bmy own\b", r"\bfree\b", r"\bfreedom\b", r"\bworth\b"],
    },
    "fears_vulnerabilities": {
        "strong": [r"\bI(?:'m| am) (?:afraid|scared|terrified|frightened|ashamed)\b",
                   r"\bI (?:fear|dread)\b"],
        "weak":   [r"\bafraid\b", r"\bscared\b", r"\bterrified\b", r"\bfear\b", r"\bfrightened\b",
                   r"\bdread\b", r"\bashamed\b", r"\bshame\b", r"\bhelpless\b", r"\bpowerless\b",
                   r"\balone\b", r"\bnightmares?\b", r"\bwhat if\b", r"\bI can't\b", r"\bI couldn't\b",
                   r"\bgo(?:ing)? back\b", r"\bfind me\b", r"\bhurt\b"],
    },
    "self_explanation": {
        "strong": [r"\bthat's why\b", r"\bthe reason\b", r"\bI had to\b", r"\bI only\b",
                   r"\bI did (?:it|that|this)\b", r"\bI always\b", r"\bI never\b", r"\bI learned\b"],
        "weak":   [r"\bbecause\b", r"\bso that\b"],
    },
    # Emotion cues are worth +1 and are routed to Fears or Motivations by the raters.
    "emotion": {
        "strong": [],
        "weak":   [r"\bI feel\b", r"\bI felt\b", r"\bI hate\b", r"\bI love\b", r"\bI miss\b",
                   r"\bglad\b", r"\brelieved\b"],
    },
}
CORE = [t for t in CUES if t != "emotion"]
# ------------------------------------------------------------------------------

COMPILED = {t: {tier: [re.compile(p, re.I) for p in pats] for tier, pats in tiers.items()}
            for t, tiers in CUES.items()}


def score_line(text):
    """Return ({theme: points}, [cue strings that fired]) for one line."""
    pts, hits = {}, []
    for theme, tiers in COMPILED.items():
        best = 0
        for tier, rxs in tiers.items():
            for rx in rxs:
                m = rx.search(text)
                if m:
                    hits.append(f"{theme}:{tier}:{m.group(0)}")
                    best = max(best, POINTS[tier])
        pts[theme] = best
    return pts, hits


def main():
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()) and not FORCE:
        sys.exit(f"{OUT_DIR} already has files. Re-running would change which lines get rated. "
                 "Pass --force only if no ratings exist yet.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(META, keep_default_na=False)
    df = meta[(meta["split"] == "train") & (meta["label"] == 1)].copy()
    assert len(df), "no train-split Astarion rows found"
    text_col = "line_clean"            # unmasked, cleaned text: raters read this; cues match on it
    df = df.reset_index(drop=True)
    print(f"train-split Astarion lines: {len(df)}")

    # ---- step 1: score ----------------------------------------------------------
    scored = [score_line(t) for t in df[text_col]]
    for theme in CUES:
        df[theme] = [s[0][theme] for s in scored]
    df["cues"] = ["; ".join(s[1]) for s in scored]
    df["n_words"] = df[text_col].str.split().str.len()
    df["n_core"] = (df[CORE] > 0).sum(axis=1)
    df["total"] = df[list(CUES)].sum(axis=1) - (df["n_words"] < SHORT_WORDS).astype(int)
    rng = np.random.default_rng(SEED)
    df["tiebreak"] = rng.random(len(df))

    # ---- step 2: how many candidates per theme ----------------------------------
    print(f"\n{'theme':24s}{'any match':>10s}{'strong':>8s}{'weak only':>11s}")
    rows = {}
    for theme in CUES:
        anym, strong = int((df[theme] > 0).sum()), int((df[theme] == POINTS['strong']).sum())
        rows[theme] = dict(any_match=anym, strong=strong)
        flag = "   <-- THIN: merge or drop?" if theme in CORE and anym < MIN_CANDIDATES else ""
        print(f"{theme:24s}{anym:>10d}{strong:>8d}{anym - strong:>11d}{flag}")
    none = int((df[list(CUES)].sum(axis=1) == 0).sum())
    print(f"{'no cue at all':24s}{none:>10d}")
    print(f"lines matching 2+ core themes: {int((df['n_core'] >= 2).sum())}")

    # ---- step 3: stratified selection -------------------------------------------
    order = lambda d, col: d.sort_values([col, "total", "tiebreak"], ascending=False)
    pool = {}                                   # id -> list of reasons it was picked
    def take(d, tag):
        for i in d["id"]:
            pool.setdefault(i, []).append(tag)
    for theme in CORE:
        take(order(df[df[theme] > 0], theme).head(PER_THEME), f"theme:{theme}")
    take(order(df[df["emotion"] > 0], "emotion").head(EMOTION_N), "theme:emotion")
    take(df[df["n_core"] >= 2].sort_values(["total", "tiebreak"], ascending=False).head(MULTI_N), "multi")
    n_cued = len(pool)

    # ---- step 4: random lines with no cue, to estimate misses ---------------------
    nocue = df[df[list(CUES)].sum(axis=1) == 0]
    take(nocue.sample(n=min(RANDOM_NO_CUE, len(nocue)), random_state=SEED), "random_no_cue")
    print(f"\nselected {n_cued} cue-matched lines + {len(pool) - n_cued} random no-cue lines "
          f"= {len(pool)} to rate")

    # ---- step 5: split between raters -------------------------------------------
    ids = rng.permutation(list(pool))
    overlap, rest = ids[:OVERLAP_N], ids[OVERLAP_N:]
    assign = {int(i): list(RATERS) for i in overlap}
    for k, i in enumerate(rest):
        assign[int(i)] = [RATERS[k % 2]]
    ctx = [c for c in ("synopsis", "context_note") if c in df.columns]
    by_id = df.set_index("id")
    for r in RATERS:
        mine = [i for i, who in assign.items() if r in who]
        sheet = by_id.loc[mine, [text_col] + ctx].rename(columns={text_col: "line"}).reset_index()
        sheet = sheet.sample(frac=1, random_state=SEED + RATERS.index(r) + 1)   # shuffle
        sheet["rating"] = ""      # 0 exclude, 1 review, 2 include
        sheet["theme"] = ""       # which theme the line supports (if rated 1 or 2)
        sheet["notes"] = ""
        sheet.to_csv(OUT_DIR / f"rating_{r}.csv", index=False, encoding="utf-8")
        print(f"rating_{r}.csv: {len(sheet)} lines")

    # ---- step 6: audit trail -----------------------------------------------------
    key = df[df["id"].isin(pool)][["id", text_col, *CUES, "n_core", "total", "cues"]].copy()
    key["picked_for"] = key["id"].map(lambda i: "; ".join(pool[i]))
    key["rated_by"] = key["id"].map(lambda i: "+".join(assign[i]))
    key.to_csv(OUT_DIR / "selection_key.csv", index=False, encoding="utf-8")
    params = dict(seed=SEED, per_theme=PER_THEME, emotion_n=EMOTION_N, multi_n=MULTI_N,
                  random_no_cue=RANDOM_NO_CUE, overlap_n=OVERLAP_N, min_candidates=MIN_CANDIDATES,
                  short_words=SHORT_WORDS, points=POINTS, cues=CUES, theme_counts=rows,
                  n_train_astarion=len(df), n_selected=len(pool),
                  input=str(META), input_sha256=hashlib.sha256(META.read_bytes()).hexdigest())
    (OUT_DIR / "selection_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    print("\nwrote selection_params.json: should track its input_sha256 and the cue lists into DECISIONS.md"
          ".\nDo not open selection_key.csv until both have finished rating.")


if __name__ == "__main__":
    main()