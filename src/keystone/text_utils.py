"""Shared text tokenization, token-sequence matching, and name redaction utilities."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence

_WORD_RE = re.compile(r"[a-z0-9]+")
_POSSESSIVE_SUFFIXES = ("'s", "\u2019s")


def fold_accents(value: str) -> str:
    """Strip combining accents, so "Škoda" reads as "Skoda"."""
    return "".join(c for c in unicodedata.normalize("NFD", value) if not unicodedata.combining(c))


def tokenize_words(text: str) -> list[str]:
    """Split text into lowercase ASCII alphanumeric words."""
    return _WORD_RE.findall(text.lower())


def contains_token_sequence(tokens: Sequence[str], phrase: Sequence[str]) -> bool:
    """Return True when ``phrase`` appears as contiguous whole tokens in ``tokens``."""
    n = len(phrase)
    if n == 0 or len(tokens) < n:
        return False
    first = phrase[0]
    return any(
        tokens[i] == first and all(tokens[i + j] == phrase[j] for j in range(1, n))
        for i in range(len(tokens) - n + 1)
    )


def compile_names_pattern(names: Iterable[str]) -> re.Pattern[str] | None:
    """Compile a case-insensitive whole-token pattern for names (including possessives).

    Names are ordered longest-first so multi-word vehicle nicknames (e.g. ``Alice's sedan``)
    match ahead of shorter person names (``Alice``).
    """
    ordered = sorted(
        {cleaned for raw in names if raw and (cleaned := str(raw).strip())},
        key=len,
        reverse=True,
    )
    if not ordered:
        return None
    body = "|".join(re.escape(name) for name in ordered)
    return re.compile(rf"(?<!\w)(?:{body})(?:['\u2019]s)?(?!\w)", re.IGNORECASE)


def redact_names(
    text: str,
    names: Iterable[str] = (),
    replacement: str = "a person",
    *,
    pattern: re.Pattern[str] | None = None,
) -> str:
    """Replace any occurrence of ``names`` (including possessives) in ``text``."""
    if not text:
        return text
    pat = pattern if pattern is not None else compile_names_pattern(names)
    if pat is None:
        return text
    return pat.sub(lambda _m: replacement, text)


def find_mentioned_names(
    text: str,
    names: Iterable[str],
    *,
    pattern: re.Pattern[str] | None = None,
) -> set[str]:
    """Return the subset of canonical ``names`` mentioned in ``text``."""
    if not text:
        return set()
    lowered: dict[str, str] = {}
    for raw in names:
        cleaned = str(raw).strip() if raw else ""
        if cleaned:
            lowered.setdefault(cleaned.lower(), cleaned)
    if not lowered:
        return set()
    pat = pattern if pattern is not None else compile_names_pattern(lowered.values())
    if pat is None:
        return set()
    found: set[str] = set()
    for match in pat.finditer(text):
        token = match.group(0)
        low = token.lower()
        canon = lowered.get(low)
        if canon is None and low.endswith(_POSSESSIVE_SUFFIXES):
            canon = lowered.get(low[:-2])
        if canon is not None:
            found.add(canon)
    return found


def name_mentioned(text: str, name: str) -> bool:
    """Return True if ``name`` (or its possessive) appears as a whole name in ``text``."""
    if not text:
        return False
    pat = compile_names_pattern((name,))
    return pat is not None and pat.search(text) is not None
