"""Conservative text normalisation that undoes common filter-evasion tricks.

The SAME function is applied to training, validation, test and live input. Every normalised word
remembers its character span in the original text, so highlighting still points at what was typed.

Handles:  "f u c k"  -> "fuck"      "id10t" -> "idiot"     "a$$hole" -> "asshole"
          "sooooooo" -> "sooo"      full-width letters and zero-width characters
Does not guess censored letters ("st*pid"); the model learns those from augmentation.
"""
import re
import unicodedata

_ZERO_WIDTH = re.compile("[­​-‏⁠﻿]")
_REPEAT = re.compile(r"(\D)\1{3,}")
_LEET_INSIDE = re.compile(r"(?<=[A-Za-z])[01345@$]+(?=[A-Za-z])")
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "@": "a", "$": "s"})
_URL_OR_MAIL = re.compile(r"://|^www\.|@[\w-]+\.\w", re.I)


def normalize_word(w: str) -> str:
    w = _ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", w))
    if _URL_OR_MAIL.search(w):
        return w
    w = _REPEAT.sub(r"\1\1\1", w)
    return _LEET_INSIDE.sub(lambda m: m.group(0).translate(_LEET_MAP), w)


def units(text: str) -> list:
    """[(start, end, normalised_word)]. Runs of 3+ single letters split by one space become one word."""
    toks = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]

    def single(i):
        s, e = toks[i]
        return e - s == 1 and text[s].isalpha()

    out, i = [], 0
    while i < len(toks):
        j = i
        if single(i):
            while j + 1 < len(toks) and single(j + 1) and text[toks[j][1]:toks[j + 1][0]] == " ":
                j += 1
        if j - i >= 2:
            s, e = toks[i][0], toks[j][1]
            out.append((s, e, normalize_word(text[s:e].replace(" ", ""))))
            i = j + 1
        else:
            s, e = toks[i]
            out.append((s, e, normalize_word(text[s:e])))
            i += 1
    return out


def normalize_text(text) -> str:
    return " ".join(w for _, _, w in units(str(text)) if w)
