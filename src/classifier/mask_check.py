import re
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from pathlib import Path

current_dir = Path(__file__).resolve().parent
csv_path_train = current_dir.parent / "data" / "processed" / "classifier_train.csv"
csv_path_dev = current_dir.parent / "data" / "processed" / "classifier_dev.csv"
csv_path_test = current_dir.parent / "data" / "processed" / "classifier_test.csv"

tr = pd.read_csv(csv_path_train, keep_default_na=False)
dv = pd.read_csv(csv_path_dev,   keep_default_na=False)
te = pd.read_csv(csv_path_test,  keep_default_na=False)
full = pd.concat([tr, dv, te], ignore_index=True)

trn = full[full['split'] == 'train']
dvl = full[full['split'] == 'dev']

# candidate names: capitalized words that never appear lowercase in the training text
# words = Counter(w for t in trn['line_clean'] for w in re.findall(r"[A-Za-z']+", t))
# cands = {w: c for w, c in words.items() if w[0].isupper() and w.lower() not in words}
# print(sorted(cands.items(), key=lambda x: -x[1])[:80])

# masking names in training file to test if this could be a possible shortcut
# also separating out names from titles
PEOPLE = ['Astarion', 'Gale', 'Shadowheart', 'Karlach', "Lae'zel", 'Wyll', 'Cazador', 'Raphael', 'Halsin', 'Orpheus', 'Gortash', 'Tara', 'Zariel', 'Dammon', 'Mizora', 'Minthara', 'Elminster', 'Jaheira', 'Ketheric Thorm', 'Voss', 'Aylin', 'Minsc', 'Boo', 'Lorroakan', 'Orin']
LORE   = ["Baldur's Gate", 'Avernus', 'Githyanki', 'Shar', 'ghaik', 'crèche', 'Mystra', 'Vlaakith', 'Absolute', 'Sel', 'Gur', 'Weave', "K'liir", 'Faer', 'Waterdeep', 'Bhaal', 'Underdark', 'Ravengard', 'Nightsinger', 'Sharran', 'Frontiers', 'Karsus', 'Moonrise', 'Shadowfell', 'Netherese', 'Bhaalspawn', 'Sorcerous Sundries']    

def make_masker(words, token, ignore_case=False):
    pat = re.compile(r"\b(" + "|".join(map(re.escape, sorted(words, key=len, reverse=True))) + r")\b",
                     re.I if ignore_case else 0)
    return lambda s: pat.sub(token, s)

mask_people = make_masker(PEOPLE, "[NAME]")
mask_lore   = make_masker(LORE, "[LORE]", ignore_case=True)
mask_both   = lambda s: mask_lore(mask_people(s))

def run(tr_x, dv_x, label):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    lr = LogisticRegression(max_iter=2000).fit(vec.fit_transform(tr_x), trn['label'])
    p = lr.predict(vec.transform(dv_x))
    print(label,
          'accuracy:', round(accuracy_score(dvl['label'], p), 3),
          'macro-F1:', round(f1_score(dvl['label'], p, average='macro'), 3))
    return vec, lr

vec_b, lr_b = run(trn['line_clean'].map(mask_both), dvl['line_clean'].map(mask_both), 'people+lore')
terms = np.array(vec_b.get_feature_names_out()); order = np.argsort(lr_b.coef_[0])
print("Other:   ", terms[order[:40]])
print("Astarion:", terms[order[-40:]])

# top-weighted terms for the unmasked model
# terms = np.array(vec_u.get_feature_names_out())
# order = np.argsort(lr_u.coef_[0])
# print("Other:   ", terms[order[:30]])
# print("Astarion:", terms[order[-30:]])