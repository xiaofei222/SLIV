"""JSON-safe schemas for the span-anchored partial parser (SAP)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class PartialParseResult:
    """Result of parsing one expression without all-or-nothing semantics."""

    status: str
    canonical_parse: dict[str, Any] | None
    target_provenance: dict[str, Any] | None
    constraint_provenance: list[dict[str, Any]]
    dropped_constraints: list[dict[str, Any]]
    raw_outputs: list[str]
    model_calls: int
    main_parse_attempts: int
    target_fallback_used: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


VALID_STATUSES = frozenset({"FULL", "PARTIAL", "TARGET_ONLY", "FAIL"})

__all__ = ["PartialParseResult", "VALID_STATUSES"]
