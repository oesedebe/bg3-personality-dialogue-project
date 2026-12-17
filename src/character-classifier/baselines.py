"""
This file tests the following baselines: 

  majority class         always predicts the more common training class (the "no model" floor, ~0.50)
  word count only        logistic regression on the number of words in the line
  TF-IDF + LR (official) word 1-2-grams, min_df=2, logistic regression, on the masked text
  ... [LORE] removed     same, with the [LORE] placeholder deleted from the text first
  ... no placeholders    same, with both [NAME] and [LORE] deleted
metrics: accuracy, macro-F1, AUC (needs a score, so n/a for the majority row), and precision / recall / F1
for the Astarion class, to match RoBERTa metrics

"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

D = Path("data/final")
SPLITS = ("dev", "test")


def accuracy_by_length(df, preds, bins=(0, 5, 8, 12, 16, 20, 100)):
    """Accuracy by line length in words. Reusable: pass RoBERTa's predictions in place of the baseline's."""
    t = df.assign(n=df["text"].str.split().str.len(),
                  correct=(np.asarray(preds) == df["label"].to_numpy()))
    t["bin"] = pd.cut(t["n"], list(bins))
    return (t.groupby("bin", observed=True)
             .agg(rows=("label", "size"), share_astarion=("label", "mean"), acc=("correct", "mean"))
             .round(3))


def metrics(y, pred, prob=None):
    return dict(
        acc=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"),
        auc=roc_auc_score(y, prob) if prob is not None else np.nan,
        precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred),
        f1=f1_score(y, pred),
    )


def main():
    tr = pd.read_csv(D / "clf_train.csv", keep_default_na=False)
    ev = {s: pd.read_csv(D / f"clf_{s}.csv", keep_default_na=False) for s in SPLITS}
    meta = pd.read_csv(D / "classifier_meta.csv", keep_default_na=False).set_index("id")
    for s, d in ev.items():
        print(f"{s}: {len(d)} lines, {d['label'].mean():.1%} Astarion")
    print(f"train: {len(tr)} lines, {tr['label'].mean():.1%} Astarion\n")

    rows, preds = [], {}

    def add(name, fit_predict):
        for s, d in ev.items():
            pred, prob = fit_predict(d)
            preds[(name, s)] = pred
            rows.append(dict(model=name, split=s, **metrics(d["label"], pred, prob)))

    # majority class
    dummy = DummyClassifier(strategy="most_frequent").fit(tr[["text"]], tr["label"])
    add("majority class", lambda d: (dummy.predict(d[["text"]]), None))

    # word count only
    nw = lambda d: d["text"].str.split().str.len().to_frame("n")
    wc = LogisticRegression().fit(nw(tr), tr["label"])
    add("word count only", lambda d: (wc.predict(nw(d)), wc.predict_proba(nw(d))[:, 1]))

    # TF-IDF variants
    def tfidf(f):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
        lr = LogisticRegression(max_iter=2000).fit(vec.fit_transform(tr["text"].map(f)), tr["label"])
        def fp(d):
            X = vec.transform(d["text"].map(f))
            return lr.predict(X), lr.predict_proba(X)[:, 1]
        return fp
    add("TF-IDF + LR (official)", tfidf(lambda s: s))
    add("TF-IDF + LR, [LORE] removed", tfidf(lambda s: s.replace("[LORE]", "")))
    add("TF-IDF + LR, no placeholders", tfidf(lambda s: re.sub(r"\[(NAME|LORE)\]", "", s)))

    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    for s in SPLITS:
        print(f"=== {s} ===")
        print(out[out["split"] == s].drop(columns="split").round(3).to_string(index=False), "\n")

    # sanity check: rows whose scene file also appears in train (a benign overlap, see DECISIONS.md)
    train_files = set(meta.loc[meta["split"] == "train", "filepath"])
    for s, d in ev.items():
        m = d["id"].map(meta["filepath"]).isin(train_files).to_numpy()
        p, y = preds[("TF-IDF + LR (official)", s)], d["label"].to_numpy()
        if m.any():
            print(f"{s}: shared-file rows ({m.sum()}): acc {(p[m] == y[m]).mean():.3f} | "
                  f"other rows: acc {(p[~m] == y[~m]).mean():.3f}")

    # accuracy by line length, for the official TF-IDF baseline (reuse accuracy_by_length with RoBERTa's predictions)
    for s, d in ev.items():
        print(f"\n{s}: accuracy by line length (words), TF-IDF + LR (official)")
        print(accuracy_by_length(d, preds[("TF-IDF + LR (official)", s)]).to_string())

    Path("results").mkdir(exist_ok=True)
    out.round(4).to_csv("results/baselines.csv", index=False)


if __name__ == "__main__":
    main()