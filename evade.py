"""Filter-evasion perturbations. Each takes (text, rng) and returns perturbed text."""
import random
import re
import unicodedata

LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "$"}
HOMO = {"a": "а", "o": "о", "e": "е", "c": "с", "p": "р", "x": "х"}  # Cyrillic lookalikes
SYMS = "*.-_!@#"
ZWSP = "​"


def _words(text, rng, p=0.6):
    """Apply per-word fn to a random subset of words (at least one, if any are long enough)."""
    parts = re.split(r"(\s+)", text)
    idx = [i for i, w in enumerate(parts) if w.strip() and len(w) >= 3]
    if not idx:
        return parts, []
    chosen = [i for i in idx if rng.random() < p] or [rng.choice(idx)]
    return parts, chosen


def _apply(text, rng, fn):
    parts, chosen = _words(text, rng)
    for i in chosen:
        parts[i] = fn(parts[i], rng)
    return "".join(parts)


def leetspeak(t, rng):
    return _apply(t, rng, lambda w, r: "".join(LEET.get(c.lower(), c) if r.random() < 0.8 else c for c in w))


def spaced(t, rng):
    return _apply(t, rng, lambda w, r: " ".join(w))


def repeated(t, rng):
    return _apply(t, rng, lambda w, r: "".join(c * r.randint(2, 4) if c.isalpha() and r.random() < 0.4 else c for c in w))


def symbols(t, rng):
    return _apply(t, rng, lambda w, r: "".join(c + r.choice(SYMS) if c.isalpha() and r.random() < 0.3 else c for c in w))


def homoglyph(t, rng):
    return _apply(t, rng, lambda w, r: "".join(HOMO.get(c, c) if r.random() < 0.8 else c for c in w))


def zero_width(t, rng):
    return _apply(t, rng, lambda w, r: ZWSP.join(w))


# OCR-style confusions, used in Phase 2 (not in the Phase 1 test set).
def ocr_noise(t, rng):
    subs = [("o", "0"), ("O", "0"), ("l", "1"), ("I", "l"), ("m", "rn"), ("w", "vv")]
    out = t
    for a, b in subs:
        if rng.random() < 0.4:
            out = out.replace(a, b)
    return out


PERTURBATIONS = [leetspeak, spaced, repeated, symbols, homoglyph, zero_width]


def evade(text, rng=None, k=None):
    """Apply 1-2 random perturbations."""
    rng = rng or random
    k = k or rng.choice([1, 2])
    for fn in rng.sample(PERTURBATIONS, k):
        text = fn(text, rng)
    return text


def weird_spacing(text, rng):
    """Benign-text hard negative: odd spacing/punctuation without evasion intent."""
    return rng.choice([spaced, repeated, symbols])(text, rng)


def normalize_v1(text):
    """Old behaviour (NFKC + strip Cf chars); reproduces pre-v3 '+ normalize' rows."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(c for c in text if unicodedata.category(c) != "Cf")


# Cyrillic/Greek lookalikes -> Latin (covers HOMO plus common extras). Applied after NFKC, so fullwidth etc. are already Latin.
_CONF = {}
for _lat, _chars in {
    "a": "аα", "b": "ьβ", "c": "сϲ", "e": "еε", "h": "н", "i": "ііιı", "j": "ј", "k": "кκ", "m": "м", "n": "пη", "o": "оοσ",
    "p": "рρ", "s": "ѕ", "t": "тτ", "u": "υц", "v": "νѵ", "x": "хχ", "y": "уγ", "w": "ԝ", "d": "ԁ", "g": "ɡ", "l": "ӏ",
    "A": "АΑ", "B": "ВΒ", "C": "СϹ", "E": "ЕΕ", "H": "НΗ", "I": "ІΙ", "J": "Ј", "K": "КΚ", "M": "МΜ", "N": "Ν", "O": "ОΟ",
    "P": "РΡ", "S": "Ѕ", "T": "ТΤ", "X": "ХΧ", "Y": "УΥ", "Z": "Ζ",
}.items():
    _CONF.update({c: _lat for c in _chars})
_CONF_TBL = str.maketrans(_CONF)


def normalize(text):
    """v2: NFKC, drop format chars (zero-width), accent-fold (NFKD, drop combining marks), map Cyrillic/Greek lookalikes to Latin."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = text.translate(_CONF_TBL)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return unicodedata.normalize("NFC", text.translate(_CONF_TBL))  # 2nd pass: NFKD can expose new lookalikes


if __name__ == "__main__":
    rng = random.Random(0)
    for _ in range(6):
        print(evade("you are such an idiot and a loser", rng))
    assert normalize("i\u200bd\u200bi\u200bo\u200bt") == "idiot"
    assert normalize("\u0456d\u0456\u043et") == "idiot"  # Cyrillic i,i,o
    assert normalize("\u00efd\u00ed\u00f4t \u00e9\u00e8 \u00f1") == "idiot ee n"  # accents
    assert normalize("s\u0442\u03c5p\u0456d") == "stupid"  # Cyrillic/Greek mix
    assert normalize("\uff49\uff44\uff49\uff4f\uff54") == "idiot"  # fullwidth
    assert normalize("caf\u00e9 \u2019ok\u2019") == "cafe \u2019ok\u2019" and normalize("hello world") == "hello world"
    assert normalize_v1("\u00ef") == "\u00ef"
    print("normalize asserts ok")
