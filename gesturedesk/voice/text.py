"""Text helpers: normalization and wake word spotting in a transcript."""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher


def normalize(text: str) -> str:
    """lowercase, no accents, no punctuation, single spaces: "Jarvis, mets l'écran !" -> "jarvis mets l ecran" """
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^a-z0-9%]+", " ", t)
    return " ".join(t.split())


def find_wake(text: str, wake: str = "jarvis", threshold: float = 0.75, max_pos: int = 3):
    """Finds the wake word among the first `max_pos` words (fuzzy, Whisper misspells names).

    Returns the command that follows it (possibly ""), or None if the wake word isn't there.
    Only the start of the sentence is searched: "j'ai parlé à Jarvis hier" in the middle of a
    conversation must not trigger anything.
    """
    words = normalize(text).split()
    w = normalize(wake)
    for i, word in enumerate(words[:max_pos]):
        # "j arvis" (from "J'arvis") -> try the word glued to the next one too
        candidates = [word] + (["".join(words[i:i + 2])] if i + 1 < len(words) else [])
        for j, cand in enumerate(candidates):
            if SequenceMatcher(None, cand, w).ratio() >= threshold:
                return " ".join(words[i + 1 + j:])
    return None
