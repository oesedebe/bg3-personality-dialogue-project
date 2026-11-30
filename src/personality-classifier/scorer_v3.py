"""
scorer.py for Ritsuk0/aleph-big5-fullp (ModernBERT-large, five-output Big Five regression head).

What the model card says, and what this adapter does about it:
  * Outputs are five scores between 0 and 1, in the order openness, conscientiousness,
    extraversion, agreeableness, neuroticism. That is the same order as TRAITS, so no reordering.
    The raw outputs are used as they come (no softmax, no clipping).
  * The model takes up to 4096 tokens. A 12-line window is a few hundred tokens, so it goes in whole.
    Anything longer is split into word-boundary chunks and the chunk scores are averaged.
  * The loader refuses to continue if ANY weights were randomly initialized because they were missing
    from the checkpoint (the problem that stopped the Personality_LM attempt).
  * [NAME] and [LORE] placeholders are removed before scoring, as in the other scorers.

Notes:
  * The card reports weak validation (mean Pearson r about 0.14 on a Reddit test set and 0.40 on PAN 2015),
    lists Essays among its training sources (as Source C's model does), and shows no license.
  * It is ModernBERT-large (about 0.4B parameters), so scoring is slower than the earlier models.
    It runs on CPU by default. Set PERSONALITY_DEVICE=mps to try the Apple GPU.

"""
import os
import re

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .scorer import TRAITS

MODEL_ID = "Ritsuk0/aleph-big5-fullp"
REVISION = None          # TODO: set to the commit hash from the model page
MAX_LEN = 4096
BATCH = 8
DEVICE = os.environ.get("PERSONALITY_DEVICE", "cpu")
CARD_ORDER = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
PLACEHOLDER = re.compile(r"\[(?:NAME|LORE)\]")

assert CARD_ORDER == TRAITS, "the model card's trait order no longer matches TRAITS; add a reordering step"


def load_aleph():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    kwargs = dict(revision=REVISION, output_loading_info=True)
    try:
        model, info = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, **kwargs)
    except RuntimeError:     # a shape mismatch in the checkpoint
        model, info = AutoModelForSequenceClassification.from_pretrained(
            MODEL_ID, ignore_mismatched_sizes=True, **kwargs)

    bad = [k for k in info.get("missing_keys", []) if "pooler" not in k]
    bad += [m[0] for m in info.get("mismatched_keys", [])]
    if bad:
        raise SystemExit(
            f"{len(bad)} weights were NOT loaded from the checkpoint (for example {bad[:6]}), so they would be "
            "randomly initialized and the scores would be meaningless. Do not use ignore_mismatched_sizes to "
            "get past this."
        )
    assert model.config.num_labels == 5, f"expected 5 outputs, got {model.config.num_labels}"
    model.to(DEVICE).eval()
    print(f"loaded {MODEL_ID} @ {getattr(model.config, '_commit_hash', None)} on {DEVICE}")

    def encode(text):
        ids = tok(text)["input_ids"]
        if len(ids) <= MAX_LEN:
            return [ids]
        words = text.split()
        n = -(-len(ids) // (MAX_LEN - 64))        # leave headroom for special tokens
        size = -(-len(words) // n)
        return [tok(" ".join(words[i:i + size]), truncation=True, max_length=MAX_LEN)["input_ids"]
                for i in range(0, len(words), size)]

    @torch.no_grad()
    def score(texts):
        flat, owner = [], []
        for i, t in enumerate(texts):
            t = " ".join(PLACEHOLDER.sub(" ", t).split())
            for ids in encode(t):
                flat.append(ids)
                owner.append(i)
        if not flat:
            return np.zeros((0, 5))
        out = np.zeros((len(flat), 5), dtype=float)
        order = sorted(range(len(flat)), key=lambda j: len(flat[j]))      # similar lengths batch together
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            batch = tok.pad([{"input_ids": flat[j]} for j in idx], return_tensors="pt").to(DEVICE)
            out[idx] = model(**batch).logits.float().cpu().numpy()
        owner = np.array(owner)
        return np.stack([out[owner == i].mean(0) for i in range(len(texts))])

    return score