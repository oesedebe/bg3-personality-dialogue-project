"""
Shared text preprocessing for the BG3 character and personality classifiers.

Use this module for BOTH the training data and any generated line scored at
evaluation time, so the classifier never sees text that was cleaned or masked
differently from what it trained on.

    from src.preprocess import preprocess
    text = preprocess(raw_or_already_cleaned_line)

preprocess() = mask(clean_line(s)). It is idempotent, so it is safe to run on
the already-cleaned `line_clean` column.

Masking rule: PEOPLE become [NAME], LORE becomes [LORE]. Entries that are
capitalized match case-sensitively (so ordinary words like "weave" are left
alone); entries written all-lowercase match in any case.

These lists were built from train-split top terms only, so dev and test never
influenced them. Update DECISIONS.md if you need to update the lists
"""
import re
import unicodedata

# Unfilled engine placeholders for the player's name, e.g.
# [GEN_PlayerName2_85df4a15-4d9b-4f68-0512-d104305d8dac]
PLACEHOLDER = re.compile(
    r"\[[A-Za-z0-9_]+_[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\]"
)

PEOPLE = [
    'Astarion', 'Gale', 'Shadowheart', 'Karlach', "Lae'zel", 'Wyll', 'Cazador',
    'Raphael', 'Halsin', 'Orpheus', 'Gortash', 'Tara', 'Zariel', 'Dammon',
    'Mizora', 'Minthara', 'Elminster', 'Jaheira', 'Ketheric Thorm', 'Voss',
    'Aylin', 'Minsc', 'Boo', 'Lorroakan', 'Orin',
]

LORE = [
    "Baldur's Gate", 'Avernus', 'Githyanki', 'Shar', 'ghaik', 'crèche',
    'Mystra', 'Vlaakith', 'Absolute', 'Selûne', 'Gur', 'Weave', "K'liir", 'Faerûn',
    'Waterdeep', 'Bhaal', 'Underdark', 'Ravengard', 'Nightsinger', 'Sharran',
    'Frontiers', 'Karsus', 'Moonrise', 'Shadowfell', 'Netherese', 'Bhaalspawn',
    'Sorcerous Sundries',
]


def _compile(words):
    """Capitalized entries match case-sensitively; all-lowercase entries match any case.
    Longest entries first, so multi-word names win over their parts."""
    groups = (
        ([w for w in words if w != w.lower()], 0),
        ([w for w in words if w == w.lower()], re.IGNORECASE),
    )
    compiled = []
    for group, flags in groups:
        if group:
            alt = "|".join(map(re.escape, sorted(group, key=len, reverse=True)))
            compiled.append(re.compile(rf"\b({alt})\b", flags))
    return compiled


_PEOPLE_RX = _compile(PEOPLE)
_LORE_RX = _compile(LORE)


def clean_line(s: str) -> str:
    """Strip source-file artifacts and normalize characters. Keeps case and punctuation."""
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.I)
    s = PLACEHOLDER.sub("[NAME]", s)
    s = s.replace("|", " ").replace("*", "")
    s = unicodedata.normalize("NFKC", s)
    s = (s.replace("\u201c", '"').replace("\u201d", '"')
          .replace("\u2018", "'").replace("\u2019", "'"))
    return " ".join(s.split())


def mask(s: str) -> str:
    """Replace character names with [NAME] and BG3-specific lore terms with [LORE]."""
    for rx in _PEOPLE_RX:
        s = rx.sub("[NAME]", s)
    for rx in _LORE_RX:
        s = rx.sub("[LORE]", s)
    return s


def preprocess(s: str) -> str:
    return mask(clean_line(s))


if __name__ == "__main__":
    cases = {
        "Gale's plan, said Astarion.": "[NAME]'s plan, said [NAME].",
        "Hello<br>there": "Hello there",
        "Approach [GEN_PlayerName2_85df4a15-4d9b-4f68-0512-d104305d8dac].": "Approach [NAME].",
        "|*Tadpole connection moment*|": "Tadpole connection moment",
        "Lae'zel's blade.": "[NAME]'s blade.",
        "The Githyanki crèche is near Baldur's Gate.": "The [LORE] [LORE] is near [LORE].",
        "They weave a tale.": "They weave a tale.",          # ordinary word, not the Weave
        "Absolutely not.": "Absolutely not.",                  # whole-word match only
    }
    for given, expected in cases.items():
        got = preprocess(given)
        assert got == expected, f"{given!r}\n  got      {got!r}\n  expected {expected!r}"
        assert preprocess(got) == got, f"not idempotent on {given!r}"
    print("preprocess self-tests passed")