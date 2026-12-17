"""
Python script for turning text into Big Five scores. originally used the Lily-Trinh/PersonalityTraitsFromText model
but now it's the 'hub' for running the other scorers

Everything else calls  get_scorer(name)(texts)  and gets back a numpy array of shape
(len(texts), 5), columns in TRAITS order, higher = more of the trait.

Names:
    dummy                pipeline test only. NOT a personality model: the scores are cheap
                         text statistics, so you can check that files flow end to end.
    essays_tfidf         Lily-Trinh/PersonalityTraitsFromText, used exactly as released.
    essays_tfidf_clean   the same model, but the text is lowercased and stripped of
                         punctuation first. The released code splits on whitespace and
                         leaves punctuation attached to words ("darling," "know."), so
                         many words in normal sentences miss its vocabulary.

Setup for the two essays_* scorers if you want to try it out:
    pip install huggingface_hub nltk==3.8.1
    hf download Lily-Trinh/PersonalityTraitsFromText --local-dir vendor/PersonalityTraitsFromText
    python -m nltk.downloader wordnet omw-1.4

The scorer strips the [NAME] and [LORE] placeholders before scoring. They appear a lot more
often in Other lines than in Astarion lines, so leaving them in might give the scorer a shortcut.
Since this models is a TF-IDF bag-of-words, sentence structure doesn't matter, so stripping placeholders doesn't affect our results negatively
"""
import hashlib
import re
import sys
from pathlib import Path
import importlib

import numpy as np

TRAITS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
MODEL_KEYS = ["O", "C", "E", "A", "N"]
MODEL_DIR = Path("vendor/PersonalityTraitsFromText")
PLACEHOLDER = re.compile(r"\[(?:NAME|LORE)\]")
# needed to include the constant below for some weird error with serializing objects
ALLOWED_PICKLE_GLOBALS = [
    "numpy.core.multiarray._reconstruct",
    "numpy.ndarray",
    "numpy.dtype",
    "numpy.dtypes.Float32DType",
    "numpy.dtypes.Float64DType",
    "numpy.dtypes.Int64DType",
]


def _load_reviewed(deployment, bundle_path):
    import torch
    objs = []
    for dotted in ALLOWED_PICKLE_GLOBALS:
        assert dotted.startswith("numpy."), dotted          # only numpy names accepted here
        module, name = dotted.rsplit(".", 1)
        objs.append(getattr(importlib.import_module(module), name))
    last = None
    for items in (objs, list(zip(objs, ALLOWED_PICKLE_GLOBALS))):   # plain list, then (object, name) pairs
        try:
            with torch.serialization.safe_globals(items):
                return deployment.load_bundle(bundle_path)
        except Exception as e:
            last = e
    raise last


def _dummy(texts):
    rows = []
    for t in texts:
        words = t.split()
        n = max(len(words), 1)
        rows.append([
            len(set(words)) / n,                              
            sum(c.isupper() for c in t) / max(len(t), 1),     
            t.count("!") / n,
            t.count(",") / n,
            t.count("?") / n,
        ])
    return np.array(rows, dtype=float)


def _essays_tfidf(clean):
    bundle_path = MODEL_DIR / "pytorch_model.bin"
    if not bundle_path.is_file():
        raise SystemExit(f"Missing {bundle_path}.")
    sys.path.insert(0, str(MODEL_DIR.resolve()))
    import deployment      # the model repo's helper module

    digest = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    print(f"loading {bundle_path} (sha256 {digest})")
    try:
        bundle = _load_reviewed(deployment, bundle_path)
    except Exception as e:
        raise SystemExit(
            f"Loading the model bundle failed: {e}\n"
            "Recent PyTorch versions refuse to unpickle numpy arrays by default. Do not just set "
            "weights_only=False: this file is a pickle from a stranger, so first check the "
            "pickle-imports list and security scan on its Hugging Face file page, and ideally "
            "load it in a throwaway virtual environment."
        )
    assert bundle.get("dataset") == "essays", f"unexpected bundle dataset: {bundle.get('dataset')}"
    assert set(bundle["dimensions"]) == set(MODEL_KEYS), bundle["dimensions"]
    networks = deployment.load_networks(bundle)

    def score(texts):
        rows = []
        for t in texts:
            t = PLACEHOLDER.sub(" ", t)
            if clean:
                t = deployment.clean_text(t)
            preds = deployment.predict_text(t, bundle, networks=networks)
            rows.append([preds[k]["probability"] for k in MODEL_KEYS])
        return np.array(rows, dtype=float)

    return score


def get_scorer(name):
    if name == "dummy":
        return _dummy
    if name == "essays_tfidf":
        return _essays_tfidf(clean=False)
    if name == "essays_tfidf_clean":
        return _essays_tfidf(clean=True)
    if name in ("kevsun_softmax", "kevsun_logits"):
        from .scorer_v2 import load_kevsun
        return load_kevsun(logits=(name == "kevsun_logits"))
    if name == "aleph_big5": # only one used
        from .scorer_v3 import load_aleph
        return load_aleph()
    raise ValueError(f"unknown scorer: {name}")