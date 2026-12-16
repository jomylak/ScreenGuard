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


def normalize(text):
    """NFKC + strip zero-width/format chars. Note: NFKC does NOT map Cyrillic homoglyphs to Latin."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(c for c in text if unicodedata.category(c) != "Cf")


if __name__ == "__main__":
    rng = random.Random(0)
    for _ in range(6):
        print(evade("you are such an idiot and a loser", rng))
    assert normalize("i​d​i​o​t") == "idiot"
