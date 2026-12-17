"""Canonical, semantics-preserving normalization for parser outputs.

The normalizer deliberately has a small vocabulary.  Unknown relation text is
kept (after whitespace/underscore normalization) instead of being guessed.
This module is independent from model inference so it can also be used by
audits and deterministic regression tests.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from jsonschema import Draft202012Validator

from src.constraints._parser_base import CONSTRAINT_SCHEMA


_WHITESPACE = re.compile(r"\s+")

# Common surface forms emitted by the parser or found in RefCOCO fragments.
# Values not in this table are intentionally retained verbatim.
RELATION_ALIASES = {
    "left": "left_of",
    "left of": "left_of",
    "to left of": "left_of",
    "on the left": "left_of",
    "on left": "left_of",
    "left side": "left_of",
    "right": "right_of",
    "right of": "right_of",
    "to right of": "right_of",
    "on the right": "right_of",
    "on right": "right_of",
    "right side": "right_of",
    "top": "above",
    "top of": "above",
    "on top": "above",
    "on top of": "above",
    "over": "above",
    "above": "above",
    "bottom": "below",
    "bottom of": "below",
    "below": "below",
    "under": "under",
    "beneath": "under",
    "front": "in_front_of",
    "front of": "in_front_of",
    "in front": "in_front_of",
    "in front of": "in_front_of",
    "back": "behind",
    "back of": "behind",
    "behind": "behind",
    "inside": "inside",
    "in": "inside",
    "on": "on",
    "next to": "next_to",
    "beside": "next_to",
    "adjacent to": "next_to",
    "near": "near",
    "near to": "near",
    "holding": "holding",
    "holds": "holding",
    "wearing": "wearing",
}

ORDINAL_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}

ORDINAL_DIRECTION_ALIASES = {
    "up": "top",
    "upper": "top",
    "topmost": "top",
    "down": "bottom",
    "lower": "bottom",
    "bottommost": "bottom",
    "leftmost": "left",
    "rightmost": "right",
}


def normalize_object_phrase(value: str) -> str:
    """Normalize an object/category phrase without adding semantics."""

    if not isinstance(value, str):
        raise TypeError("object phrase must be a string")
    return _WHITESPACE.sub(" ", value.strip().lower().replace("_", " "))


def normalize_relation(value: str) -> str:
    """Map known relation surface forms to the canonical vocabulary."""

    normalized = normalize_object_phrase(value)
    return RELATION_ALIASES.get(normalized, normalized)


def normalize_ordinal_value(value: Any) -> Any:
    """Convert an ordinal word to an integer; preserve unknown values."""

    if isinstance(value, str):
        normalized = normalize_object_phrase(value)
        if normalized.isdigit():
            return int(normalized)
        return ORDINAL_WORDS.get(normalized, normalized)
    return value


def normalize_ordinal_direction(value: str) -> str:
    """Normalize common ordinal directions, retaining unknown directions."""

    normalized = normalize_object_phrase(value)
    return ORDINAL_DIRECTION_ALIASES.get(normalized, normalized)


def normalize_parser_output(parsed: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with canonical object, relation, and ordinal fields."""

    if not isinstance(parsed, dict):
        raise TypeError("parser output must be an object")
    normalized = copy.deepcopy(parsed)
    if isinstance(normalized.get("target_category"), str):
        normalized["target_category"] = normalize_object_phrase(
            normalized["target_category"]
        )
    constraints = normalized.get("constraints")
    if isinstance(constraints, list):
        for constraint in constraints:
            if not isinstance(constraint, dict):
                continue
            if isinstance(constraint.get("value"), str) and constraint.get("type") in {
                "category",
                "attribute",
            }:
                constraint["value"] = normalize_object_phrase(constraint["value"])
            if constraint.get("type") == "relation":
                if isinstance(constraint.get("relation"), str):
                    constraint["relation"] = normalize_relation(constraint["relation"])
                if isinstance(constraint.get("reference"), str):
                    constraint["reference"] = normalize_object_phrase(
                        constraint["reference"]
                    )
            if constraint.get("type") == "ordinal":
                if "value" in constraint:
                    constraint["value"] = normalize_ordinal_value(constraint["value"])
                if isinstance(constraint.get("direction"), str):
                    constraint["direction"] = normalize_ordinal_direction(
                        constraint["direction"]
                    )
    return normalized


def schema_validation_errors(parsed: Any) -> list[str]:
    """Return deterministic schema/ID errors instead of raising immediately."""

    errors: list[str] = []
    if not isinstance(parsed, dict):
        return ["<root>: parser output must be an object"]
    validator = Draft202012Validator(CONSTRAINT_SCHEMA)
    errors.extend(
        f"{'.'.join(str(part) for part in error.path) or '<root>'}: {error.message}"
        for error in sorted(validator.iter_errors(parsed), key=lambda item: str(item.path))
    )
    constraints = parsed.get("constraints")
    if isinstance(constraints, list):
        ids = [item.get("id") for item in constraints if isinstance(item, dict)]
        expected = [f"c{index}" for index in range(1, len(ids) + 1)]
        if ids != expected:
            errors.append(f"Constraint IDs must be sequential: expected {expected}")
        categories = [item for item in constraints if isinstance(item, dict) and item.get("type") == "category"]
        if not categories:
            errors.append("A category constraint is required")
        elif categories[0].get("value") != parsed.get("target_category"):
            errors.append("The category constraint must match target_category")
    return errors


def validate_constraint_schema(parsed: Any) -> bool:
    """Validate parser output deterministically, raising ``ValueError`` on failure."""

    errors = schema_validation_errors(parsed)
    if errors:
        raise ValueError("Schema validation failed: " + "; ".join(errors))
    return True


__all__ = [
    "ORDINAL_DIRECTION_ALIASES",
    "RELATION_ALIASES",
    "normalize_object_phrase",
    "normalize_relation",
    "normalize_ordinal_direction",
    "normalize_ordinal_value",
    "normalize_parser_output",
    "schema_validation_errors",
    "validate_constraint_schema",
]
