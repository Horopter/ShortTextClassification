"""Deterministic Python preprocessing and Probase conceptualization."""

import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from math import fsum, log2
from typing import Iterable, Protocol

from .model import Vector

WORD = re.compile(r"[^\W_]+(?:['-][^\W_]+)*", re.UNICODE)
BREAK = re.compile(r"[.!?;,:\n]+")
PUNCTUATION = str.maketrans({"’": "'", "‘": "'", "‐": "-", "‑": "-", "–": "-", "—": "-"})
STOP_WORDS = frozenset("a an and are as at be been but by for from had has have he her his i in is it its of on or our she that the their them they this to was we were will with you your".split())


@lru_cache(maxsize=65_536)
def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).translate(PUNCTUATION).casefold().split())


def segments(text: str) -> Iterable[list[str]]:
    # Split before normalizing whitespace so phrases cannot cross line or sentence boundaries.
    for part in BREAK.split(unicodedata.normalize("NFKC", text)):
        yield WORD.findall(normalize(part))


class KnowledgeBase(Protocol):
    max_term_tokens: int

    def role(self, term: str) -> str | None: ...
    def literal_sense(self, term: str) -> str | None: ...
    def candidates(self, term: str) -> tuple[tuple[str, str, float], ...]: ...
    def sense_similarity(self, first: str, second: str) -> float: ...


class Encoder:
    def __init__(self, graph: KnowledgeBase, entropy_cutoff: float = 0.5):
        if not 0 <= entropy_cutoff < float("inf"):
            raise ValueError("Entropy cutoff must be finite and nonnegative")
        self.graph = graph
        self.entropy_cutoff = entropy_cutoff

    def terms(self, text: str) -> list[tuple[str, str]]:
        """Backward Maximum Matching, with stop words skipped as standalone terms."""
        result = []
        for tokens in segments(text):
            matched = []
            right = len(tokens)
            while right:
                leftmost = max(0, right - self.graph.max_term_tokens)
                for left in range(leftmost, right):
                    term = " ".join(tokens[left:right])
                    if term in STOP_WORDS:
                        continue
                    role = self.graph.role(term)
                    if role:
                        matched.append((term, role))
                        right = left
                        break
                else:
                    right -= 1
            result.extend(reversed(matched))
        return result

    def encode(self, text: str) -> Vector:
        vector = defaultdict(float)
        context = []
        ambiguous = []
        for term, role in self.terms(text):
            if role == "concept":
                sense = self.graph.literal_sense(term)
                if sense is not None:
                    vector[sense, term] += 1.0
                    context.append(sense)
                continue
            candidates = defaultdict(list)
            for sense, concept, weight in self.graph.candidates(term):
                candidates[sense].append((concept, weight))
            if not candidates:
                continue
            masses = {}
            for sense, items in candidates.items():
                masses[sense] = fsum(weight for _, weight in items)
            total = fsum(masses.values())
            probabilities = [weight / total for weight in masses.values()]
            entropy = -fsum(p * log2(p) for p in probabilities if p > 0)
            if len(masses) > 1 and entropy >= self.entropy_cutoff:
                ambiguous.append((candidates, masses))
            else:
                chosen = min(masses, key=lambda sense: (-masses[sense], sense))
                context.append(chosen)
                for concept, weight in candidates[chosen]:
                    vector[chosen, concept] += weight

        for candidates, masses in ambiguous:
            scores = {}
            for sense, mass in masses.items():
                evidence = fsum(self.graph.sense_similarity(sense, anchor) for anchor in context)
                scores[sense] = mass * evidence
            chosen = min(masses, key=lambda sense: (-scores[sense], -masses[sense], sense))
            for concept, weight in candidates[chosen]:
                vector[chosen, concept] += weight
        return dict(vector)
