"""
**this was not used in the final presentation.. 

generates the table for top words per class for the TF-IDF + logistic regression baseline.

    python -m src.classifier.top_words            # 10 words per class
    python -m src.classifier.top_words --top 8    # top 8 for the slide

Two versions are printed:
  official         the text as the model sees it, placeholders included
  no placeholders  [NAME] and [LORE] deleted first (what the "no placeholders" baseline row uses)

Writes results/figures/top_words.csv.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

D = Path("data/final")
PLACEHOLDER = re.compile(r"\[(NAME|LORE)\]")


def top_words(train, prep, top):
    texts = train["text"].map(prep)
    y = train["label"].to_numpy()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    lr = LogisticRegression(max_iter=2000).fit(vec.fit_transform(texts), y)
    vocab = np.array(vec.get_feature_names_out())
    w = lr.coef_[0]

    # first, we want to show how many train lines contain each word, per class (same vocabulary, presence not count)
    present = CountVectorizer(ngram_range=(1, 2), vocabulary=vec.vocabulary_, binary=True).fit_transform(texts)
    n_ast = np.asarray(present[y == 1].sum(axis=0)).ravel()
    n_oth = np.asarray(present[y == 0].sum(axis=0)).ravel()

    order = np.argsort(w)
    pick = {"Astarion": order[::-1][:top], "Other": order[:top]}
    rows = []
    for cls, idx in pick.items():
        for rank, i in enumerate(idx, 1):
            rows.append(dict(class_=cls, rank=rank, word=vocab[i], weight=round(float(w[i]), 3),
                             lines_astarion=int(n_ast[i]), lines_other=int(n_oth[i])))
    return pd.DataFrame(rows).rename(columns={"class_": "class"}), len(vocab)


def show(df, title, n_train_ast, n_train_oth):
    print(f"\n=== {title} ===")
    for cls in ("Astarion", "Other"):
        sub = df[df["class"] == cls]
        print(f"\n{cls}-side words (lines containing the word: Astarion / Other; train has "
              f"{n_train_ast} / {n_train_oth} lines)")
        print(sub[["rank", "word", "weight", "lines_astarion", "lines_other"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()

    tr = pd.read_csv(D / "clf_train.csv", keep_default_na=False)
    n_ast, n_oth = int((tr["label"] == 1).sum()), int((tr["label"] == 0).sum())
    print(f"train: {len(tr)} lines ({n_ast} Astarion, {n_oth} Other). Weights: positive = Astarion.")

    out = []
    for name, prep in (("official", lambda s: s),
                       ("no placeholders", lambda s: PLACEHOLDER.sub("", s))):
        df, n_vocab = top_words(tr, prep, a.top)
        print(f"\n[{name}] vocabulary size {n_vocab}")
        show(df, f"TF-IDF + LR, {name}", n_ast, n_oth)
        out.append(df.assign(version=name))

    Path("results/figures").mkdir(exist_ok=True)
    pd.concat(out).to_csv("results/figures/top_words.csv", index=False)


if __name__ == "__main__":
    main()