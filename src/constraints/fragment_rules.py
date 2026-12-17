"""Conservative explicit relation and direction-only fragment rules."""

from __future__ import annotations

import re
from typing import Any

from src.constraints.anchoring import find_anchor, normalize_anchor_text
from src.constraints.normalization import ORDINAL_DIRECTION_ALIASES, ORDINAL_WORDS


EXPLICIT_RELATION_ALIASES: dict[str, str] = {
    "left of": "left_of",
    "to the left of": "left_of",
    "to left of": "left_of",
    "on the left of": "left_of",
    "right of": "right_of",
    "to the right of": "right_of",
    "to right of": "right_of",
    "on the right of": "right_of",
    "above": "above",
    "over": "above",
    "on top of": "above",
    "below": "below",
    "under": "under",
    "beneath": "under",
    "in front of": "in_front_of",
    "front of": "in_front_of",
    "behind": "behind",
    "next to": "next_to",
    "beside": "next_to",
    "near": "near",
}

_BARE_DIRECTIONS = frozenset({"left", "right", "top", "bottom"})
_DIRECTION_RE = re.compile(r"\b(left|right|top|bottom)\b", re.IGNORECASE)


def explicit_relation(value: str) -> str | None:
    """Return canonical relation only for an explicitly allowed phrase."""
    return EXPLICIT_RELATION_ALIASES.get(normalize_anchor_text(value))


def direction_only_fragment(
    expression: str,
    target_span: str,
    *,
    has_explicit_relation: bool = False,
) -> dict[str, Any] | None:
    """Recover rank-one 2-D ordinal from a standalone direction descriptor."""
    if has_explicit_relation or not target_span:
        return None
    # An ordinal phrase already carries rank/direction; never add a duplicate
    # rank-one recovery to expressions such as "second person from the right".
    if any(token in normalize_anchor_text(expression).split() for token in ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")):
        return None
    target_anchor = find_anchor(expression, target_span)
    if not target_anchor["matched"]:
        return None
    normalized = normalize_anchor_text(expression)
    for match in _DIRECTION_RE.finditer(normalized):
        direction = match.group(1).lower()
        # A direction followed by ``of`` is a binary relation fragment, not a
        # safe positional descriptor.  The explicit relation gate handles
        # fully formed phrases; this guard handles malformed bare ``left of``.
        suffix = normalized[match.end() :].lstrip()
        if suffix.startswith("of"):
            continue
        # ``front``, ``back``, ``middle`` and ``center`` never reach here.
        return {
            "type": "ordinal",
            "value": 1,
            "direction": direction,
            "source_span": direction,
            "origin": "deterministic_fragment_recovery",
        }
    return None


def ordinal_rank(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    if isinstance(value, float) and value.is_integer() and value >= 1:
        return int(value)
    if isinstance(value, str):
        normalized = normalize_anchor_text(value)
        if normalized.isdigit() and int(normalized) >= 1:
            return int(normalized)
        return ORDINAL_WORDS.get(normalized)
    return None


_ORDINAL_DIRECTION_PHRASES = {
    "from left": "left", "from the left": "left",
    "from right": "right", "from the right": "right",
    "from top": "top", "from the top": "top",
    "from bottom": "bottom", "from the bottom": "bottom",
    "from front": "front", "from the front": "front",
    "from back": "back", "from the back": "back",
}


def ordinal_direction(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = normalize_anchor_text(value)
    normalized = _ORDINAL_DIRECTION_PHRASES.get(normalized, normalized)
    return ORDINAL_DIRECTION_ALIASES.get(normalized, normalized if normalized in {"left", "right", "top", "bottom", "front", "back"} else None)


__all__ = [
    "EXPLICIT_RELATION_ALIASES",
    "direction_only_fragment",
    "explicit_relation",
    "ordinal_direction",
    "ordinal_rank",
]



