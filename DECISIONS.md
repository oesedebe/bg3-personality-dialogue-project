# Decisions Log

Last updated: 2026-10-15. This records how the classifier data was built and why, in pipeline order. The source of truth for cleaning and masking is `src/preprocess.py`; the lists below are copied from it for the record.

## 1. Source data and parsing

- Raw data: fan-datamined BG3 dialogue archive, one HTML file per scene (`BG3 Dialogue (1.6)`), organized by act or folder.
- Parser: BeautifulSoup. One row per dialogue line with act/folder, filepath, synopsis, speaker, line, and context note.
- Bug fixed: nested `<li>` structure caused speaker misattribution (e.g. Player lines labeled as Astarion). The walk now stops at nested `<ul>` and `<li>` boundaries.
- Bug fixed: italicized spans were glued to neighboring words, because `get_text(strip=True)` drops the spaces between text nodes (e.g. "Thetir'suare"). Fixed by re-parsing with `' '.join(get_text().split())` and merging the corrected text back on (filepath, speaker, original line). Lines changed: 110 (Astarion), 418 (Other).
- Artifacts that are in the source HTML itself (not parser errors): literal `<br>` tags (496 lines in the full re-parse), `|...|` wrappers (6 Astarion, 7 Other lines), `*...*` emphasis, and unfilled player-name placeholders such as `[GEN_PlayerName2_<uuid>]` and `[GLO_CompanionSwap_AvatarName1_<uuid>]`.

## 2. Exclusions

- **Act 3 excluded for every character.** Each companion has a late-game personality fork, and the project uses baseline Act 1-2 characterization only.
- **Bark repository files excluded** (near-content-free reactive lines), all in `BG3 Dialogue (1.6)/Dialogs/Global/BG_PointAndClick/`:
  - `GLO_BG_PointNClick_Astarion_NarrativeArc_Start.html` (859 lines)
  - the same pattern for Gale, Shadowheart, Karlach, and Laezel
- **Synopsis review.** Companions and Camp files were reviewed by hand, one row per file with an `exclude` flag, to remove post-fork content that is not in the Act 3 folder (for Astarion, content after the Pale Elf quest). For the Other class the review sheet had one row per file, and an exclusion applied to every companion in that file. 1,848 lines were removed from the Other pools.

## 3. The "Other" class

- Companions: Gale, Shadowheart, Karlach, Lae'zel (four).
- Pools after exclusions: Gale 3,161; Karlach 3,446; Lae'zel 3,623; Shadowheart 3,835.
- Sampled about 851 lines per companion, matching Astarion's act/folder mix. Total 3,408 against Astarion's 3,401; the small gap is rounding in the per-folder quotas.
- Line length differs slightly (mean 12.4 words for Astarion, 13.9 for Other). The sampling was left as drawn. A word-count-only baseline is the check for whether length alone is exploitable.

## 4. Text cleaning

Applied identically to both classes (see `clean_line`):

- `<br>` tags replaced with a space; `|` and `*` removed.
- Player-name placeholders replaced with `[NAME]`.
- Unicode normalized (NFKC), curly quotes straightened, whitespace collapsed.
- Case and punctuation are kept. No stopword removal, stemming, or lowercasing: the models are transformers, and punctuation and contractions are style signal.
- The raw `line` and `line_fixed` columns are never used for training; `line_clean` is the cleaned text.

## 5. Deduplication and splits

- Split by (file, class), not by file alone. 93 files appear in more than one split (42 train/dev, 36 train/test, 15 dev/test), always with opposite classes, e.g. a scene's Astarion lines in train and its companion lines in dev. No (file, class) group crosses splits.
- After masking, the build script re-checks for new conflicting labels and for identical text across splits (masking can create both), and records every dropped row in `data/interim/dropped_after_masking.csv`.
- After preprocessing, the build script dropped 2 rows with conflicting labels (1 dev, 1 test). Final sizes: train 4,488, dev 969, test 942.
- Only `id`, `text`, and `label` are model inputs. `speaker`, `filepath`, `act_or_folder`, `synopsis`, and `context_note` live in `classifier_meta.csv` and are used only for error analysis.

## 6. Name and lore masking

Names become `[NAME]`, BG3-specific lore becomes `[LORE]`. Both lists were built from train-split top terms only.

```python
PEOPLE = ['Astarion', 'Gale', 'Shadowheart', 'Karlach', "Lae'zel", 'Wyll', 'Cazador', 'Raphael', 'Halsin', 'Orpheus', 'Gortash', 'Tara', 'Zariel', 'Dammon', 'Mizora', 'Minthara', 'Elminster', 'Jaheira', 'Ketheric Thorm', 'Voss', 'Aylin', 'Minsc', 'Boo', 'Lorroakan', 'Orin']
LORE   = ["Baldur's Gate", 'Avernus', 'Githyanki', 'Shar', 'ghaik', 'crèche', 'Mystra', 'Vlaakith', 'Absolute', 'Selûne', 'Gur', 'Weave', "K'liir", 'Faerûn', 'Waterdeep', 'Bhaal', 'Underdark', 'Ravengard', 'Nightsinger', 'Sharran', 'Frontiers', 'Karsus', 'Moonrise', 'Shadowfell', 'Netherese', 'Bhaalspawn', 'Sorcerous Sundries']
```

Matching rule: whole words only; capitalized entries match case-sensitively, all-lowercase entries match any case.

**Why mask.** The classifier will score generated lines. Left unmasked, names and lore terms reward lines for mentioning storyline words (and push lines that say "Astarion" toward Other), which would measure vocabulary instead of voice.

**Evidence (TF-IDF + logistic regression, trained on train, scored on dev, about 970 lines, standard error about 1.5 points):**

| Condition | Accuracy | Macro-F1 |
|---|---|---|
| Unmasked | 0.666 | 0.666 |
| People masked | 0.648 | 0.648 |
| People and lore masked | 0.656 | 0.656 |

The differences are within noise, so masking costs little. The unmasked top terms included lore and names (githyanki, shar, vlaakith, cazador, bhaal, and "astarion" as a strong Other term, since companions say his name). After masking, the top terms are mostly everyday words and voice markers: "darling", "dear", "oh", "of course" and contractions for Astarion; "must", "perhaps", "cannot", "do not", "it is" for the others.

**Deliberately not masked.** Ordinary English topic words such as "spawn", "monster", "drinking", "killing", "soldier", and "magic". They are part of each character's content and not leakage.

**Deliberately masked.** Cazador stays masked, because cazador had the largest Astarion weight before masking. It is also masked as LORE, rather than NAME, which helps balance out the character-specific lore that would skew towards the Other class.

**Known residual shortcut.** A placeholder still signals that a lore term or name occurred. build_final_files script results are as follows: `[NAME]` 10.2% vs. 9.0%, `[LORE]` 13.5% vs. 4.1%.

## 6b. Final files and baselines

**Final files (built 2026-10-15)**

- Sizes: train 4,488 / dev 969 / test 942. Astarion share 49.4% / 48.8% / 50.3%. Companions are 23-27% of the Other class in every split.
- The split is by (file, class), not by file alone: 93 files appear in more than one split, always with opposite classes (e.g. a scene's Astarion lines in train and its companion lines in dev). No (file, class) group crosses splits.
- After masking, 2 rows were dropped for conflicting labels (dev 1, test 1). Within-split duplicate texts: train 23, dev 3, test 0 (left in).
- Placeholder shares (Other vs. Astarion): [NAME] 10.2% vs. 9.0%; [LORE] 13.5% vs. 4.1%. The [LORE] skew is a known residual shortcut.

**Baselines (tbu with RoBERTa-base)**
TF-IDF dev AUC 0.710 (0.699 without [LORE], 0.700 without placeholders). Mean P(Astarion): 0.540 on real Astarion dev lines vs. 0.424 on real Other lines.

Accuracy by line length (TF-IDF, dev):
| words | rows | share Astarion | accuracy |
|---|---|---|---|
| 1-5 | 99 | 0.374 | 0.596 |
| 6-8 | 155 | 0.594 | 0.677 |
| 9-12 | 231 | 0.606 | 0.649 |
| 13-16 | 204 | 0.500 | 0.681 |
| 17-20 | 130 | 0.400 | 0.646 |
| 21+ | 150 | 0.333 | 0.667 |

Length is a mild shortcut: Astarion lines concentrate at 6-12 words (a per-bin majority rule would score about 0.59 on dev). TF-IDF still reaches 0.681 in the 13-16 bin, where the classes are balanced, so it is using more than length.

## 6c. RoBERTa-base results

RoBERTa-base was fine-tuned to classify dialogue as Astarion (label 1) or Other companions (label 0), using the final masked dataset.

**Development results**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| RoBERTa v1 (epoch 3) | 0.6997 | 0.6580 | 0.8013 | 0.7226 |
| RoBERTa v2 (epoch 2) | 0.6502 | 0.5933 | 0.9006 | 0.7154 |

**Final test results (RoBERTa v1)**

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.7102 | 0.6701 | 0.8354 | 0.7437 |

**Model selection:** RoBERTa v1 (epoch 3) was selected because it achieved the highest development F1. The test set was evaluated after model selection.

All precision, recall, and F1 values above use Astarion as the positive class (binary averaging).

## 7. Evaluation rules

- The test split is used once, for the final evaluation. Dev is for model and checkpoint selection.
- Generated lines go through `preprocess()` before scoring, with the same tokenizer and max length as training.
- Source A lines are selected from the train split only. Source C's profile is computed from train-split Astarion lines (planned; check the standard error first).
- The personality evaluator must not be the same model that produces the Source C conditioning (avoids circularity).
- Character classification and personality classification are two separate evaluation methods, not competing ones. Baseline and advanced generation systems are compared under each, on the identical test split.

## 8. Planned, not final

- Character classifier: RoBERTa-base (cased tokenizer, solid small-data fine-tuning). DistilBERT optional as a cheap baseline.
- Similarity evaluation: `intfloat/e5-large-v2` with the `query: ` prefix on both sides, plus a control against held-out Other-class lines.
- Personality classifier: prefer a pretrained Big Five model; BG3 characters need Big Five labels in that model's scheme.

## 9. Open items

- [ ] Re-run the TF-IDF baseline from the exported files and record the number here (the lore matching rule in `preprocess.py` is slightly stricter than the version used for the table above).
- [ ] Player placeholder `[NAME]` vs. character placeholder `[NAME]`?
- [ ] Recount companion shares per split.
- [ ] Record the word-count-only baseline.
- [ ] Freeze `data/final/`.
- [ ] Accuracy-by-length table for TF-IDF, then the same for RoBERTa.
- [ ] Finetune RoBERTa-base, compare against TF-IDF scores.
