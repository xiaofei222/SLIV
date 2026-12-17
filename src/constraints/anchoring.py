"""Deterministic source-span anchoring for SAP parser outputs."""

from __future__ import annotations

import re
import string
from typing import Any


_WHITESPACE = re.compile(r"\s+")


def normalize_anchor_text(value: str) -> str:
    """Normalize only surface formatting; never infer synonyms."""
    if not isinstance(value, str):
        raise TypeError("anchor text must be a string")
    text = value.lower().replace("-", " ")
    # Punctuation-insensitive matching treats punctuation as a boundary.
    text = text.translate(str.maketrans({char: " " for char in string.punctuation}))
    return _WHITESPACE.sub(" ", text).strip()


def find_anchor(expression: str, span: str) -> dict[str, Any]:
    """Find exact normalized span occurrences with deterministic boundaries."""
    normalized_expression = normalize_anchor_text(expression)
    normalized_span = normalize_anchor_text(span)
    if not normalized_span:
        return {
            "matched": False,
            "normalized_span": normalized_span,
            "start": None,
            "end": None,
            "match_count": 0,
        }
    pattern = re.compile(
        rf"(?<!\w){re.escape(normalized_span)}(?!\w)", re.IGNORECASE
    )
    matches = list(pattern.finditer(normalized_expression))
    first = matches[0] if matches else None
    return {
        "matched": bool(matches),
        "normalized_span": normalized_span,
        "start": first.start() if first else None,
        "end": first.end() if first else None,
        "match_count": len(matches),
    }


def is_anchored(expression: str, span: str) -> bool:
    return bool(find_anchor(expression, span)["matched"])


__all__ = ["find_anchor", "is_anchored", "normalize_anchor_text"]
