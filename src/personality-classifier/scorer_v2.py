"""
scorer.py for KevSun/Personality_LM (RoBERTa-based Big Five regression, Apache-2.0).

Run:
    python -m src.personality-classifier.calibrate --scorer kevsun_softmax --k 12
    python -m src.personality-classifier.calibrate --scorer kevsun_logits  --k 12
        to compare the two diagnostics

Notes:
  * The card truncates every input to 64 tokens and a 12-line window is a lot longer, so we try to split
    the text into chunks of at most 62 tokens, each chunk is scored, and the chunk results are averaged.
  * The card applies softmax across the five outputs, so the "softmax" variant's five scores sum
    to 1 and move against each other. The "logits" variant averages the raw outputs instead, which
    keeps more resolution. Calibrate both and compare.
  * The card's trait order is agreeableness, openness, conscientiousness, extraversion,
    neuroticism, so we had to reorder from the original scorer.py.
  * [NAME] and [LORE] placeholders are removed before scoring.

Pin REVISION to the commit hash on the model page and write it in DECISIONS.md.
"""
import re

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .scorer import TRAITS

MODEL_ID = "KevSun/Personality_LM"
REVISION = "0ea330575cc401b55933e5f7ac6a9871e72dbeb3"
MAX_LEN = 64
BATCH = 64
MODEL_ORDER = ["agreeableness", "openness", "conscientiousness", "extraversion", "neuroticism"]
COLS = [MODEL_ORDER.index(t) for t in TRAITS]
PLACEHOLDER = re.compile(r"\[(?:NAME|LORE)\]")


def load_kevsun(logits=False):
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    kwargs = dict(revision=REVISION, output_loading_info=True)
    try:
        model, info = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, **kwargs)
    except RuntimeError:     # the checkpoint's shapes do not fit the stock classification head
        model, info = AutoModelForSequenceClassification.from_pretrained(
            MODEL_ID, ignore_mismatched_sizes=True, **kwargs)

    bad = [k for k in info.get("missing_keys", []) if "classifier" in k]
    bad += [m[0] for m in info.get("mismatched_keys", []) if "classifier" in m[0]]
    if bad:
        raise SystemExit(
            f"The classifier head was NOT loaded from the checkpoint ({bad}), so it would be randomly "
            "initialized and every score would be meaningless. Do not use ignore_mismatched_sizes to get "
            "past this. Look at the authors' code (github.com/fivehills/detecting_personality) to see "
            "which head the checkpoint expects."
        )
    assert model.config.num_labels == 5, f"expected 5 outputs, got {model.config.num_labels}"
    model.eval()
    print(f"loaded {MODEL_ID} @ {getattr(model.config, '_commit_hash', None)} "
          f"(output: {'logits' if logits else 'softmax'}, chunks of {MAX_LEN - 2} tokens)")

    body = MAX_LEN - 2

    def chunks(text):
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if not ids:
            return [tok.build_inputs_with_special_tokens([])]
        n = -(-len(ids) // body)          # number of chunks (ceiling)
        size = -(-len(ids) // n)          # balanced chunk size, never above `body`
        return [tok.build_inputs_with_special_tokens(ids[i:i + size]) for i in range(0, len(ids), size)]

    @torch.no_grad()
    def score(texts):
        rows = []
        for t in texts:
            t = " ".join(PLACEHOLDER.sub(" ", t).split())
            feats = [{"input_ids": c} for c in chunks(t)]
            out = []
            for i in range(0, len(feats), BATCH):
                batch = tok.pad(feats[i:i + BATCH], return_tensors="pt")
                out.append(model(**batch).logits)
            lg = torch.cat(out)
            vals = lg.mean(0) if logits else torch.softmax(lg, dim=-1).mean(0)
            rows.append(vals.numpy()[COLS])
        return np.array(rows, dtype=float)

    return score