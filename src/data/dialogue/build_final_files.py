"""
Build the frozen classifier files from 
    classifier_dev.csv
    classifier_test.csv
    classifier_train.csv

Run once from the repo root:

    python -m src.data.build_final_files

Produces (in OUT_DIR):
    clf_train.csv, clf_dev.csv, clf_test.csv   columns: id, text, label   <- the ONLY files the model reads
    classifier_meta.csv                        id + metadata + unmasked text, for error analysis; never a model input
    checksums.txt                              sha256 of every output file

Also writes data/processed/dropped_after_masking.csv so every removed row is auditable.

The outputs are made read-only. The script refuses to overwrite them unless you
pass --force; if you rebuild, point OUT_DIR at a new versioned folder instead.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

from src.preprocess import preprocess

# ---- configure ---------------------------------------------------------------
INPUTS = {  
    "train": Path("data/processed/classifier_train.csv"),
    "dev":   Path("data/processed/classifier_dev.csv"),
    "test":  Path("data/processed/classifier_test.csv"),
}
OUT_DIR = Path("data/final")
AUDIT_DIR = Path("data/processed")
EXPECTED = {"train": 4488, "dev": 970, "test": 943}
META_COLS = ["id", "split", "label", "speaker", "filepath", "act_or_folder",
             "synopsis", "context_note", "line", "line_clean", "text"]
FORCE = "--force" in sys.argv
# ------------------------------------------------------------------------------


def write_csv(df, path):
    path.unlink(missing_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    path.chmod(0o444)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = [OUT_DIR / n for n in
               ("classifier_meta.csv", "clf_train.csv", "clf_dev.csv", "clf_test.csv", "checksums.txt")]
    if any(p.exists() for p in outputs) and not FORCE:
        sys.exit("Frozen files already exist in OUT_DIR. Use a new versioned OUT_DIR, "
                 "or pass --force if you really intend to overwrite.")

    # 1. load and combine (ids assigned once, here, from the concatenation order)
    parts = []
    for name, path in INPUTS.items():
        d = pd.read_csv(path, keep_default_na=False)
        assert set(d["split"]) == {name}, f"{path}: unexpected split values {set(d['split'])}"
        assert len(d) == EXPECTED[name], f"{path}: {len(d)} rows, expected {EXPECTED[name]}"
        parts.append(d)
    full = pd.concat(parts, ignore_index=True)
    full["label"] = full["label"].astype(int)
    full["id"] = range(len(full))

    # 2. integrity checks
    assert set(full["label"].unique()) == {0, 1}, "labels must be 0/1"
    assert (full["line_clean"].str.len() > 0).all(), "empty line_clean found"

     # no (file, class) group may cross splits; files themselves may, with opposite classes
    groups = full.groupby(["filepath", "label"])["split"].nunique()
    assert (groups == 1).all(), f"{(groups > 1).sum()} (file, label) groups cross splits"
    print("files appearing in more than one split:",
          (full.groupby("filepath")["split"].nunique() > 1).sum())
    
    # 3. preprocess: clean + mask. Masking can create NEW duplicates and new label
    #    conflicts (e.g. "Gale, wait." and "Astarion, wait." both become "[NAME], wait."),
    #    so the checks below are repeated on the final text.
    full["text"] = full["line_clean"].map(preprocess)
    assert (full["text"].str.len() > 0).all(), "empty text after preprocessing"

    dropped = []

    conflict = full.groupby("text")["label"].transform("nunique") > 1
    dropped.append(full[conflict].assign(reason="conflicting_label"))
    full = full[~conflict]

    seen = set(full.loc[full["split"] == "train", "text"])
    leak_dev = (full["split"] == "dev") & full["text"].isin(seen)
    dropped.append(full[leak_dev].assign(reason="text_also_in_train"))
    full = full[~leak_dev]

    seen |= set(full.loc[full["split"] == "dev", "text"])
    leak_test = (full["split"] == "test") & full["text"].isin(seen)
    dropped.append(full[leak_test].assign(reason="text_also_in_train_or_dev"))
    full = full[~leak_test]

    audit = pd.concat(dropped)
    audit[["id", "split", "label", "speaker", "line_clean", "text", "reason"]].to_csv(
        AUDIT_DIR / "dropped_after_masking.csv", index=False)
    print("dropped after masking:", audit["reason"].value_counts().to_dict())

    for s in EXPECTED:
        d = full[full["split"] == s]
        print(f"{s}: {len(d)} rows, within-split duplicate texts: {d['text'].duplicated().sum()}")

    # 4. summary
    print(full.groupby("split")["label"].agg(["size", "mean"]).round(3))
    other = full[full["label"] == 0]
    print(pd.crosstab(other["split"], other["speaker"], normalize="index").round(2))
    for tok in ("[NAME]", "[LORE]"):
        share = full["text"].str.contains(tok, regex=False).groupby(full["label"]).mean().round(3)
        print(f"share of lines containing {tok}  (0 = Other, 1 = Astarion):", share.to_dict())

    # 5. write
    meta_cols = [c for c in META_COLS if c in full.columns]
    write_csv(full[meta_cols], OUT_DIR / "classifier_meta.csv")
    for s in EXPECTED:
        write_csv(full.loc[full["split"] == s, ["id", "text", "label"]], OUT_DIR / f"clf_{s}.csv")

    # 6. round-trip check, then checksums
    for s in EXPECTED:
        back = pd.read_csv(OUT_DIR / f"clf_{s}.csv", keep_default_na=False)
        assert len(back) == (full["split"] == s).sum()
        assert (back["text"].str.len() > 0).all()

    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
             for p in sorted(OUT_DIR.glob("*.csv"))]
    checksums = OUT_DIR / "checksums.txt"
    checksums.unlink(missing_ok=True)
    checksums.write_text("\n".join(lines) + "\n")
    checksums.chmod(0o444)
    print("\n".join(lines))


if __name__ == "__main__":
    main()