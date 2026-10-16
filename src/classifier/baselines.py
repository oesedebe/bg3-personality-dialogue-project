import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

tr   = pd.read_csv('data/final/clf_train.csv', keep_default_na=False)
dv   = pd.read_csv('data/final/clf_dev.csv',   keep_default_na=False)
meta = pd.read_csv('data/final/classifier_meta.csv', keep_default_na=False)

def score(y, p):
    return round(accuracy_score(y, p), 3), round(f1_score(y, p, average='macro'), 3)

def tfidf_run(f=lambda s: s):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    lr = LogisticRegression(max_iter=2000).fit(vec.fit_transform(tr['text'].map(f)), tr['label'])
    proba = lr.predict_proba(vec.transform(dv['text']))[:, 1]
    print('AUC:', round(roc_auc_score(y, proba), 3))
    print('mean P(Astarion) | real Astarion:', proba[y == 1].mean().round(3),
      '| real Other:', proba[y == 0].mean().round(3))
    return lr.predict(vec.transform(dv['text'].map(f)))

y = dv['label'].to_numpy()

# 1. official TF-IDF baseline, plus the placeholder-skew check
p = tfidf_run()
print('TF-IDF (official):', score(y, p))
print('  without [LORE]: ', score(y, tfidf_run(lambda s: s.replace('[LORE]', ''))))
print('  no placeholders:', score(y, tfidf_run(lambda s: re.sub(r'\[(NAME|LORE)\]', '', s))))

# 2. optional sanity check: dev rows whose file also appears in train
dv['filepath'] = dv['id'].map(meta.set_index('id')['filepath'])
train_files = set(meta.loc[meta['split'] == 'train', 'filepath'])
m = dv['filepath'].isin(train_files).to_numpy()
print(f'shared-file rows ({m.sum()}):', round((p[m] == y[m]).mean(), 3),
      '| other rows:', round((p[~m] == y[~m]).mean(), 3))

# 3. word-count baseline
nw = lambda d: d['text'].str.split().str.len().to_frame('n')
clf = LogisticRegression().fit(nw(tr), tr['label'])
print('word-count:', score(y, clf.predict(nw(dv))))

# 4. accuracy by line length (to be reused with RoBERTa predictions later)
def accuracy_by_length(df, preds, bins=(0, 5, 8, 12, 16, 20, 100)):
    t = df.assign(n=df['text'].str.split().str.len(),
                  correct=(preds == df['label'].to_numpy()))
    t['bin'] = pd.cut(t['n'], list(bins))
    return (t.groupby('bin', observed=True)
             .agg(rows=('label', 'size'), share_astarion=('label', 'mean'), acc=('correct', 'mean'))
             .round(3))

print(accuracy_by_length(dv, p))