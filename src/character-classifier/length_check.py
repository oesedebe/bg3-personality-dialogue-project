import pandas as pd
from sklearn.linear_model import LogisticRegression

tr = pd.read_csv("data/final/clf_train.csv", keep_default_na=False)
n = tr["text"].str.split().str.len().to_frame("n")
lr = LogisticRegression().fit(n, tr["label"])
b, a = lr.coef_[0][0], lr.intercept_[0]
print(f"coef per word: {b:.3f}, cutoff: {-a/b:.1f} words")