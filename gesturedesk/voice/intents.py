"""French commands -> intents, with plain rules (no AI).

parse("mets le volume à trente", ...) -> Intent("volume_set", {"value": 30})
Anything not understood becomes Intent("unknown", {"text": ...}): a later version
can hand those to an LLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .text import normalize

UNITS = {"zero": 0, "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6,
         "sept": 7, "huit": 8, "neuf": 9, "dix": 10, "onze": 11, "douze": 12, "treize": 13,
         "quatorze": 14, "quinze": 15, "seize": 16}
TENS = {"vingt": 20, "vingts": 20, "trente": 30, "quarante": 40, "cinquante": 50, "soixante": 60}

DEFAULT_DEVICE_WORDS = {
    "none": ["haut parleurs", "haut parleur", "enceintes", "enceinte", "hp", "baffles"],
    "headset": ["casque", "kraken"],
    "airpods": ["airpods", "air pods", "airpod", "ecouteurs"],
}


@dataclass
class Intent:
    name: str
    args: dict = field(default_factory=dict)


def number_fr(text: str):
    """First number in the text, digits or French words (0-100): "trente cinq" -> 35."""
    m = re.search(r"\b(\d{1,3})\b", text)
    if m:
        return int(m.group(1))
    words = text.replace("et ", "").split()
    for i, w in enumerate(words):
        if w == "cent":
            return 100
        if w in TENS or w in UNITS:
            n, j = 0, i
            if words[j] in TENS:
                n = TENS[words[j]]
                j += 1
                if n == 60 and j < len(words) and words[j] in ("dix", "onze", "douze", "treize",
                                                                "quatorze", "quinze", "seize"):
                    return 60 + UNITS[words[j]]                    # soixante dix -> 70
            elif words[j] == "quatre" and j + 1 < len(words) and words[j + 1] in ("vingt", "vingts"):
                n, j = 80, j + 2                                   # quatre vingt (dix) -> 80 / 90
                if j < len(words) and words[j] in UNITS and UNITS[words[j]] >= 10:
                    return 80 + UNITS[words[j]]
            else:
                return UNITS[words[j]]
            if j < len(words) and words[j] in UNITS and UNITS[words[j]] < 10 and n:
                n += UNITS[words[j]]                               # trente cinq -> 35
            return n
    return None


def _has(t, *words):
    return any(re.search(rf"\b{w}\b", t) for w in words)


def parse(command: str, device_words: dict | None = None, apps: dict | None = None) -> Intent:
    t = normalize(command)
    if not t:
        return Intent("wake_only")
    device_words = device_words or DEFAULT_DEVICE_WORDS
    apps = apps or {}

    # --- open an app (first: "ouvre spotify" must not be read as media) ---
    m = re.match(r"^(?:ouvre|ouvrir|lance|lancer|demarre|demarrer)\s+(?:(?:le|la|les|l)\s+)?(.+)$", t)
    if m:
        name = m.group(1)
        best = max(apps, key=lambda a: SequenceMatcher(None, normalize(a), name).ratio(), default=None)
        if best and SequenceMatcher(None, normalize(best), name).ratio() >= 0.7:
            return Intent("open_app", {"app": best})
        return Intent("unknown_app", {"app": name})

    # --- volume / mute ---
    if _has(t, "coupe", "mute", "silence") and not _has(t, "musique"):
        return Intent("mute", {"on": True})
    if _has(t, "remets le son", "unmute", "rallume le son"):
        return Intent("mute", {"on": False})
    up = _has(t, "monte", "augmente", "plus fort", "plus de son")
    down = _has(t, "baisse", "diminue", "moins fort")
    n = number_fr(t)
    if up or down:
        return Intent("volume_change", {"delta": (n or 10) * (1 if up else -1)})
    if _has(t, "volume", "son") and n is not None:
        return Intent("volume_set", {"value": max(0, min(100, n))})

    # --- audio device ---
    for label, words in device_words.items():
        if any(_has(t, normalize(w)) for w in words):
            return Intent("audio_device", {"label": label})

    # --- media ---
    if _has(t, "suivant", "suivante", "next", "skip", "zappe"):
        return Intent("media_next")
    if _has(t, "precedent", "precedente", "previous", "d avant"):
        return Intent("media_previous")
    if _has(t, "pause", "stop", "arrete la musique", "coupe la musique"):
        return Intent("media_pause")
    if _has(t, "reprends", "reprend", "lecture", "play", "relance", "remets la musique", "joue"):
        return Intent("media_play")

    # --- system ---
    if _has(t, "verrouille", "verrouiller", "lock", "bloque l ordi"):
        return Intent("lock")
    if _has(t, "quelle heure", "l heure"):
        return Intent("time")
    if _has(t, "capture d ecran", "screenshot", "capture ecran"):
        return Intent("screenshot")
    if _has(t, "geste", "gestes"):
        return Intent("gestures", {"on": not _has(t, "desactive", "coupe", "arrete", "enleve")})

    return Intent("unknown", {"text": command.strip()})
