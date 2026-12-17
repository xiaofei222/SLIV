"""Span-Anchored Partial Constraint Parser (SAP Parser).

The parser keeps target recovery separate from constraint validation.  Every
accepted field is backed by an exact normalized source span; invalid
constraints are dropped independently instead of failing the expression.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Protocol

from src.constraints._parser_base import ConstraintParseError
from src.constraints.anchoring import find_anchor, normalize_anchor_text
from src.constraints.fragment_rules import (
    EXPLICIT_RELATION_ALIASES,
    direction_only_fragment,
    explicit_relation,
    ordinal_direction,
    ordinal_rank,
)
from src.constraints.partial_schemas import PartialParseResult


HUMAN_ALIASES = frozenset(
    {
        "man", "woman", "boy", "girl", "person", "guy", "lady", "kid",
        "dude", "biker", "rider", "spectator", "player", "athlete", "chef",
        "worker", "batter",
    }
)
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_ORDINAL_CUES = {"first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"}
_DIRECTION_CUES = {"left", "right", "top", "bottom", "front", "back", "upper", "lower", "leftmost", "rightmost", "topmost", "bottommost"}


class TextGenerator(Protocol):
    def generate(self, image: None, prompt: str, max_new_tokens: int | None = None) -> str: ...


def _safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return str(value)


class PartialConstraintParser:
    """Independent SAP parser with at most two main calls and one fallback."""

    def __init__(self, generator: TextGenerator, max_new_tokens: int = 384) -> None:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self.generator = generator
        self.max_new_tokens = max_new_tokens
        self.last_result: PartialParseResult | None = None

    @staticmethod
    def _prompt(expression: str) -> str:
        return f'''Parse the referring expression into strict JSON using only text explicitly present.
Do not infer missing reference objects. Every target/constraint must include an exact source_span copied from the expression.
Do not do visual reasoning, bbox prediction, or candidate selection. Do not emit category constraints or constraint IDs.
Allowed constraint types: attribute, relation, ordinal, count.
For relations include relation_span, reference, and reference_span; bare left/right/top/bottom are positional fragments, not relations.
For ordinal include value, direction, and source_span. Return one JSON object only.\nCopy every relation_span and reference_span character-for-character from the expression; do not add or remove articles such as the (for example, preserve to right of exactly). Emit each allowed explicit relation phrase (left of, right of, above, under, in front of, behind, next to, near) with its anchored reference object, while keeping bare positional words (left/right/top/bottom) as non-relation fragments. Emit every explicit attribute cue (color, size, wearing, holding, etc.) with its lexical value/source_span, and emit number/count cues using the count field or numeric value plus an anchored source_span. Preserve article-free relation phrases exactly as written (for example, never change an input "to right of" into "to the right of").

Example explicit relation: {{"target":{{"category":"dog","source_span":"dog"}},"constraints":[{{"type":"relation","relation":"left_of","relation_span":"to the left of","reference":"chair","reference_span":"chair"}}]}}
Example positional fragment: {{"target":{{"category":"cat","source_span":"cat"}},"constraints":[]}}

Referring expression: {json.dumps(expression.strip(), ensure_ascii=False)}'''

    @staticmethod
    def _format_retry_prompt(expression: str, previous: str) -> str:
        return PartialConstraintParser._prompt(expression) + (
            "\nYour previous response was not a JSON object. Return only the required JSON object."
            f"\nPrevious response: {previous}"
        )

    @staticmethod
    def _target_fallback_prompt(expression: str) -> str:
        return f'''From this referring expression, identify only the object being referred to.
Return strict JSON with exactly a canonical object category and an exact source_span copied from the expression.
Do not parse attributes, relations, ordinal, count, image content, or candidates.
Expression: {json.dumps(expression.strip(), ensure_ascii=False)}'''

    @staticmethod
    def _extract_json(raw: str) -> dict[str, Any]:
        text = str(raw).strip()
        decoder = json.JSONDecoder()
        for index, char in enumerate(text):
            if char != "{":
                continue
            try:
                value, _ = decoder.raw_decode(text[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
        raise json.JSONDecodeError("No JSON object found", text, 0)

    @staticmethod
    def _plural_compatible(category: str, source: str) -> bool:
        category = normalize_anchor_text(category)
        source = normalize_anchor_text(source)
        if category == source:
            return True
        if source.endswith("es") and source[:-2] == category:
            return True
        if source.endswith("s") and source[:-1] == category:
            return True
        if category.endswith("es") and category[:-2] == source:
            return True
        if category.endswith("s") and category[:-1] == source:
            return True
        return False

    def _validate_target(self, expression: str, target: Any) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
        if not isinstance(target, dict):
            return None, None, "target_missing"
        # Qwen may use the equivalent object_category key in fallback output.
        category = target.get("category", target.get("object_category"))
        source_span = target.get("source_span")
        if not isinstance(category, str) or not isinstance(source_span, str) or not source_span.strip():
            return None, None, "target_anchor_failure"
        anchor = find_anchor(expression, source_span)
        if not anchor["matched"]:
            return None, {"category": category, "source_span": source_span, "anchor": anchor}, "target_anchor_failure"
        source_norm = anchor["normalized_span"]
        category_norm = normalize_anchor_text(category)
        source_tokens = source_norm.split()
        category_tokens = category_norm.split()
        category_in_span = any(
            source_tokens[i : i + len(category_tokens)] == category_tokens
            for i in range(max(1, len(source_tokens) - len(category_tokens) + 1))
        ) if category_tokens else False
        human_in_span = any(token in HUMAN_ALIASES for token in source_tokens)
        if category_norm in HUMAN_ALIASES or human_in_span:
            canonical = "person"
        elif category_in_span or any(self._plural_compatible(category_norm, token) for token in source_tokens):
            if category_norm.endswith("es") and any(token.endswith("es") for token in source_tokens):
                canonical = category_norm[:-2]
            elif category_norm.endswith("s") and any(token.endswith("s") for token in source_tokens):
                canonical = category_norm[:-1]
            else:
                canonical = category_norm
        else:
            return None, {"category": category, "source_span": source_span, "anchor": anchor}, "target_category_span_mismatch"
        provenance = {"category": canonical, "source_span": source_span, "normalized_span": source_norm, "anchor_valid": True, "start": anchor["start"], "end": anchor["end"], "match_count": anchor["match_count"]}
        return {"category": canonical, "source_span": source_span}, provenance, None

    def _validate_attribute(self, expression: str, raw: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
        value = raw.get("value", raw.get("attribute"))
        source = raw.get("source_span", raw.get("attribute_span"))
        if not isinstance(value, str) or not isinstance(source, str):
            return None, None, "unanchored_source_span"
        anchor = find_anchor(expression, source)
        if not anchor["matched"]:
            return None, {"type": "attribute", "source_span": source, "anchor_valid": False}, "unanchored_source_span"
        source_tokens = anchor["normalized_span"].split()
        value_tokens = normalize_anchor_text(value).split()
        def _contains(tokens: list[str]) -> bool:
            return bool(tokens) and any(
                source_tokens[i : i + len(tokens)] == tokens
                for i in range(max(1, len(source_tokens) - len(tokens) + 1))
            )
        # Some Qwen outputs use a semantic attribute name (e.g. ``color``)
        # while putting the lexical cue in ``attribute_span``.  Preserve only
        # the anchored lexical span in that case; never invent a value.
        canonical_value = normalize_anchor_text(value)
        if not _contains(value_tokens):
            span_tokens = anchor["normalized_span"].split()
            if _contains(span_tokens):
                canonical_value = anchor["normalized_span"]
            else:
                return None, {"type": "attribute", "source_span": source, "anchor_valid": True}, "attribute_span_mismatch"
        return {"type": "attribute", "value": canonical_value, "source_span": source}, {"type": "attribute", "source_span": source, "anchor_valid": True, "start": anchor["start"], "end": anchor["end"], "match_count": anchor["match_count"], "origin": "model"}, None

    def _validate_relation(self, expression: str, raw: dict[str, Any], target: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
        relation_span, reference_span = raw.get("relation_span"), raw.get("reference_span")
        if not isinstance(relation_span, str) or not isinstance(reference_span, str) or not reference_span.strip():
            return None, None, "unanchored_relation_span"
        relation = explicit_relation(relation_span)
        relation_anchor = find_anchor(expression, relation_span)
        reference_anchor = find_anchor(expression, reference_span)
        if relation is None:
            return None, {"type": "relation", "relation_span": relation_span, "reference_span": reference_span, "anchor_valid": False}, "relation_span_not_explicit"
        if not relation_anchor["matched"]:
            return None, {"type": "relation", "relation_span": relation_span, "reference_span": reference_span, "anchor_valid": False}, "unanchored_relation_span"
        if not reference_anchor["matched"]:
            return None, {"type": "relation", "relation_span": relation_span, "reference_span": reference_span, "anchor_valid": False}, "unanchored_reference"
        if reference_anchor["normalized_span"] == normalize_anchor_text(target["source_span"]):
            if reference_anchor["match_count"] < 2:
                return None, {"type": "relation", "relation_span": relation_span, "reference_span": reference_span, "anchor_valid": True}, "same_target_reference_without_second_mention"
        reference = normalize_anchor_text(str(raw.get("reference") or reference_span))
        if not reference:
            return None, None, "unanchored_reference"
        return {"type": "relation", "relation": relation, "reference": reference, "source_span": relation_span + " " + reference_span}, {"type": "relation", "relation_span": relation_span, "reference_span": reference_span, "source_span": relation_span + " " + reference_span, "anchor_valid": True, "start": relation_anchor["start"], "end": reference_anchor["end"], "match_count": reference_anchor["match_count"], "origin": "model"}, None

    def _validate_ordinal(self, expression: str, raw: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
        source = raw.get("source_span")
        if not isinstance(source, str):
            return None, None, "ordinal_span_mismatch"
        anchor = find_anchor(expression, source)
        if not anchor["matched"]:
            return None, {"type": "ordinal", "source_span": source, "anchor_valid": False}, "unanchored_source_span"
        rank = ordinal_rank(raw.get("value")); direction = ordinal_direction(raw.get("direction"))
        tokens = set(anchor["normalized_span"].split())
        rank_ok = rank is not None and (str(rank) in tokens or any(word in tokens and number == rank for word, number in (("first",1),("second",2),("third",3),("fourth",4),("fifth",5),("sixth",6),("seventh",7),("eighth",8),("ninth",9),("tenth",10))))
        direction_ok = direction is not None and (direction in tokens or (direction == "right" and "rightmost" in tokens) or (direction == "left" and "leftmost" in tokens) or (direction == "top" and "topmost" in tokens) or (direction == "bottom" and "bottommost" in tokens))
        if not rank_ok or not direction_ok:
            return None, {"type": "ordinal", "source_span": source, "anchor_valid": True}, "ordinal_span_mismatch"
        return {"type": "ordinal", "value": rank, "direction": direction, "source_span": source}, {"type": "ordinal", "source_span": source, "anchor_valid": True, "start": anchor["start"], "end": anchor["end"], "match_count": anchor["match_count"], "origin": "model"}, None

    def _validate_count(self, expression: str, raw: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
        source = raw.get("source_span"); count = raw.get("count", raw.get("value"))
        if not isinstance(source, str):
            return None, None, "count_span_mismatch"
        anchor = find_anchor(expression, source)
        if not anchor["matched"]:
            return None, {"type": "count", "source_span": source, "anchor_valid": False}, "unanchored_source_span"
        numeric = count
        if isinstance(count, str):
            numeric = _NUMBER_WORDS.get(normalize_anchor_text(count), int(count) if count.isdigit() else None)
        if not isinstance(numeric, int) or numeric < 1:
            return None, {"type": "count", "source_span": source, "anchor_valid": True}, "count_span_mismatch"
        if not any(token == str(numeric) or _NUMBER_WORDS.get(token) == numeric for token in anchor["normalized_span"].split()):
            return None, {"type": "count", "source_span": source, "anchor_valid": True}, "count_span_mismatch"
        return {"type": "count", "count": numeric, "source_span": source}, {"type": "count", "source_span": source, "anchor_valid": True, "start": anchor["start"], "end": anchor["end"], "match_count": anchor["match_count"], "origin": "model"}, None

    def parse_partial(self, expression: str) -> PartialParseResult:
        expression = str(expression).strip()
        if not expression:
            raise ValueError("expression must not be empty")
        raw_outputs: list[str] = []; model_calls = 0; attempts = 0; parsed: dict[str, Any] | None = None; parse_error: Exception | None = None
        prompt = self._prompt(expression)
        started = time.perf_counter()
        for attempt in range(2):
            attempts += 1; model_calls += 1
            raw = self.generator.generate(None, prompt, max_new_tokens=self.max_new_tokens)
            raw_outputs.append(str(raw))
            try:
                candidate = self._extract_json(str(raw))
                if not isinstance(candidate.get("target"), dict):
                    raise ValueError("root target object is missing")
                parsed = candidate; break
            except (json.JSONDecodeError, ValueError) as exc:
                parse_error = exc
                if attempt == 0:
                    prompt = self._format_retry_prompt(expression, str(raw))
        fallback_used = False
        target: dict[str, Any] | None = None; target_prov: dict[str, Any] | None = None; target_error: str | None = None
        if parsed is not None:
            target, target_prov, target_error = self._validate_target(expression, parsed.get("target"))
        if target is None:
            fallback_used = True; model_calls += 1
            fallback_raw = self.generator.generate(None, self._target_fallback_prompt(expression), max_new_tokens=self.max_new_tokens)
            raw_outputs.append(str(fallback_raw))
            try:
                fallback = self._extract_json(str(fallback_raw)); target, target_prov, target_error = self._validate_target(expression, fallback)
                if target is None:
                    target_error = "target_fallback_failure"
            except (json.JSONDecodeError, ValueError):
                target_error = "target_fallback_failure"
        if target is None:
            result = PartialParseResult("FAIL", None, target_prov, [], [], raw_outputs, model_calls, attempts, fallback_used, [target_error or str(parse_error or "target_failure")])
            self.last_result = result; return result

        accepted: list[dict[str, Any]] = []; provenance: list[dict[str, Any]] = []; dropped: list[dict[str, Any]] = []; constraints = parsed.get("constraints", []) if parsed else []
        if not isinstance(constraints, list):
            constraints = []; dropped.append({"type": "unknown", "drop_reason": "other"})
        normalized_expression = " " + normalize_anchor_text(expression) + " "
        textual_relation = any(f" {phrase} " in normalized_expression for phrase in EXPLICIT_RELATION_ALIASES)
        # Only a relation phrase actually present in the expression blocks
        # positional fragment recovery; an unanchored model relation is not
        # evidence and must not suppress the deterministic rank-one ordinal.
        has_explicit_relation = textual_relation
        for raw_constraint in constraints:
            if not isinstance(raw_constraint, dict):
                dropped.append({"type": "unknown", "drop_reason": "other"}); continue
            ctype = str(raw_constraint.get("type", ""))
            if ctype == "attribute":
                valid, prov, reason = self._validate_attribute(expression, raw_constraint)
            elif ctype == "relation":
                valid, prov, reason = self._validate_relation(expression, raw_constraint, target)
            elif ctype == "ordinal":
                valid, prov, reason = self._validate_ordinal(expression, raw_constraint)
            elif ctype == "count":
                valid, prov, reason = self._validate_count(expression, raw_constraint)
            else:
                valid, prov, reason = None, None, "other"
            if valid is None:
                dropped.append({"type": ctype or "unknown", "source_span": raw_constraint.get("source_span"), "drop_reason": reason or "other", "raw": _safe(raw_constraint)})
            else:
                accepted.append(valid); provenance.append({"constraint_id": None, "type": ctype, "source_span": prov.get("source_span") or prov.get("relation_span"), "anchor_valid": True, "origin": "model", "details": prov})
        recovered = direction_only_fragment(expression, target["source_span"], has_explicit_relation=has_explicit_relation)
        if recovered is not None:
            accepted.append(recovered); provenance.append({"constraint_id": None, "type": "ordinal", "source_span": recovered["source_span"], "anchor_valid": True, "origin": "deterministic_fragment_recovery"})
        canonical_constraints = [{"id": "c1", "type": "category", "value": target["category"]}]
        for index, constraint in enumerate(accepted, start=2):
            ctype = str(constraint.get("type"))
            allowed = {
                "attribute": ("type", "value"),
                "relation": ("type", "relation", "reference"),
                "ordinal": ("type", "value", "direction"),
                "count": ("type", "count"),
            }.get(ctype, ("type",))
            item = {key: constraint[key] for key in allowed if key in constraint}
            canonical_constraints.append({"id": f"c{index}", **item})
            provenance[index - 2]["constraint_id"] = f"c{index}"
        canonical = {"target_category": target["category"], "constraints": canonical_constraints}
        warnings = []
        if fallback_used: warnings.append("target_fallback_used")
        if recovered is not None: warnings.append("direction_only_fragment_recovered")
        status = "TARGET_ONLY" if not accepted else "FULL" if not dropped and not fallback_used and recovered is None else "PARTIAL"
        result = PartialParseResult(status, canonical, target_prov, provenance, dropped, raw_outputs, model_calls, attempts, fallback_used, warnings)
        result.target_provenance = target_prov
        self.last_result = result
        return result

    def parse(self, expression: str) -> dict[str, Any]:
        result = self.parse_partial(expression)
        if result.status == "FAIL":
            raise ConstraintParseError(
                "SAP parser could not recover a validated target after "
                f"{result.model_calls} model calls",
                result.raw_outputs,
            )
        return result.canonical_parse or {}


__all__ = ["PartialConstraintParser", "TextGenerator", "HUMAN_ALIASES"]







