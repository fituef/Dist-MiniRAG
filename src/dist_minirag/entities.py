"""Lightweight lexical entity extraction and hub-entity pruning."""

from collections import Counter
import re
from typing import Dict, Iterable, List, Set

_ENTITY_PATTERNS = (
    re.compile(r"\b[A-Z][a-zA-Z0-9\-]+(?:\s+[A-Z][a-zA-Z0-9\-]+){0,3}\b"),
    re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)*\b"),
)

_STOPWORDS = {
    "The", "This", "That", "These", "Those", "What", "When", "Where",
    "Which", "Who", "Why", "How", "In", "On", "At", "For", "With",
    "As", "By", "From", "To", "Of", "And", "Or", "But", "If", "Then",
    "However", "Therefore", "Additionally", "Specifically", "Abstract",
    "Yes", "No", "Are", "Was", "Were", "Did", "Does", "Have", "Has",
}


def extract_entities(text: str) -> List[str]:
    """Extract normalized lexical entities from a passage or query string."""
    found: Set[str] = set()
    strip_chars = ".,;:!?()[]\"'"
    for pattern in _ENTITY_PATTERNS:
        for match in pattern.findall(text):
            cleaned = match.strip(strip_chars)
            if len(cleaned) >= 2 and cleaned not in _STOPWORDS:
                found.add(cleaned.lower())
    return sorted(found)


def match_query_entities_in_vocab(query: str, vocab: Iterable[str]) -> List[str]:
    """Match query entities via whole-phrase case-insensitive lookup against a vocabulary."""
    q_lower = query.lower()
    extracted = set(extract_entities(query))
    matched: Set[str] = set()
    for ent in vocab:
        if ent in extracted or (len(ent) >= 3 and re.search(rf"\b{re.escape(ent)}\b", q_lower)):
            matched.add(ent)
    return sorted(matched)


def compute_hub_entities(
    passage_entities: Dict[str, List[str]],
    percentile: float = 95.0,
) -> Set[str]:
    """Return high-degree hub entities whose document frequency exceeds the given percentile."""
    df: Counter = Counter()
    for ents in passage_entities.values():
        for e in set(ents):
            df[e] += 1
    if not df:
        return set()
    counts = sorted(df.values())
    idx = min(len(counts) - 1, max(0, int((percentile / 100.0) * (len(counts) - 1))))
    threshold = counts[idx]
    return {e for e, c in df.items() if c > threshold}
