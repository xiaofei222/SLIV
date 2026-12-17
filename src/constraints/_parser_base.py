"""Constraint parsing with strict JSON extraction and schema validation."""

from __future__ import annotations

import json
from typing import Any, Protocol

from jsonschema import Draft202012Validator


ALLOWED_CONSTRAINT_TYPES = {"category", "attribute", "relation", "count", "ordinal"}
HUMAN_CATEGORY_WORDS = {"person", "people", "man", "woman", "boy", "girl"}
ID_SCHEMA = {"type": "string", "pattern": "^c[1-9][0-9]*$"}
NONEMPTY_STRING = {"type": "string", "minLength": 1}


def _constraint_schema(
    constraint_type: str,
    fields: dict[str, Any],
    required_fields: list[str],
) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["id", "type", *required_fields],
        "properties": {"id": ID_SCHEMA, "type": {"const": constraint_type}, **fields},
    }


CONSTRAINT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": ["target_category", "constraints"],
    "properties": {
        "target_category": NONEMPTY_STRING,
        "constraints": {
            "type": "array",
            "minItems": 1,
            "items": {
                "oneOf": [
                    _constraint_schema("category", {"value": NONEMPTY_STRING}, ["value"]),
                    _constraint_schema("attribute", {"value": NONEMPTY_STRING}, ["value"]),
                    _constraint_schema(
                        "relation",
                        {"relation": NONEMPTY_STRING, "reference": NONEMPTY_STRING},
                        ["relation", "reference"],
                    ),
                    _constraint_schema(
                        "count",
                        {"count": {"type": "integer", "minimum": 1}},
                        ["count"],
                    ),
                    _constraint_schema(
                        "ordinal",
                        {
                            "value": {"type": "integer", "minimum": 1},
                            "direction": {
                                "type": "string",
                                "enum": ["left", "right", "top", "bottom", "front", "back"],
                            },
                        },
                        ["value", "direction"],
                    ),
                ]
            },
        },
    },
}


class TextGenerator(Protocol):
    def generate(
        self, image: None, prompt: str, max_new_tokens: int | None = None
    ) -> str: ...


class ConstraintParseError(ValueError):
    """Raised after the parser exhausts all allowed model attempts."""

    def __init__(self, message: str, raw_outputs: list[str]) -> None:
        super().__init__(message)
        self.raw_outputs = raw_outputs


class ConstraintParser:
    """Parse a referring expression into the five allowed constraint types."""

    def __init__(
        self,
        generator: TextGenerator,
        max_retries: int = 2,
        max_new_tokens: int = 384,
    ) -> None:
        if max_retries < 0 or max_retries > 2:
            raise ValueError("max_retries must be between 0 and 2")
        self.generator = generator
        self.max_retries = max_retries
        self.max_new_tokens = max_new_tokens
        self.validator = Draft202012Validator(CONSTRAINT_SCHEMA)
        self.last_raw_outputs: list[str] = []

    @staticmethod
    def _prompt(expression: str) -> str:
        return f"""You convert a referring expression into strict JSON.

Allowed constraint types are exactly: category, attribute, relation, count, ordinal.
Do not invent information. Always include a category constraint for the target.
Use snake_case spatial relations such as left_of, right_of, under, above, in_front_of.
For ordinal constraints use an integer `value` and one `direction` from:
left, right, top, bottom, front, back.
Return only one JSON object, without Markdown or commentary.

Required shape:
{{
  "target_category": "person",
  "constraints": [
    {{"id": "c1", "type": "category", "value": "person"}},
    {{"id": "c2", "type": "relation", "relation": "right_of", "reference": "bicycle"}},
    {{"id": "c3", "type": "attribute", "value": "black backpack"}}
  ]
}}

Referring expression: {json.dumps(expression, ensure_ascii=False)}
"""

    @staticmethod
    def _extract_json_object(raw_output: str) -> dict[str, Any]:
        text = raw_output.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].strip().lower() in {"```", "```json"}:
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        decoder = json.JSONDecoder()
        for index, character in enumerate(text):
            if character != "{":
                continue
            try:
                value, _ = decoder.raw_decode(text[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
        raise json.JSONDecodeError("No JSON object found", text, 0)

    def _validate(self, parsed: dict[str, Any], expression: str) -> None:
        errors = sorted(self.validator.iter_errors(parsed), key=lambda error: str(error.path))
        if errors:
            details = "; ".join(
                f"{'.'.join(str(part) for part in error.path) or '<root>'}: {error.message}"
                for error in errors
            )
            raise ValueError(f"Schema validation failed: {details}")

        constraints = parsed["constraints"]
        ids = [constraint["id"] for constraint in constraints]
        expected_ids = [f"c{index}" for index in range(1, len(ids) + 1)]
        if ids != expected_ids:
            raise ValueError(f"Constraint IDs must be sequential: expected {expected_ids}")
        categories = [item for item in constraints if item["type"] == "category"]
        if not categories:
            raise ValueError("A category constraint is required")
        if categories[0]["value"] != parsed["target_category"]:
            raise ValueError("The category constraint must match target_category")
        if any(item["type"] not in ALLOWED_CONSTRAINT_TYPES for item in constraints):
            raise ValueError("Unsupported constraint type")

        normalized_expression = " ".join(expression.lower().replace("-", " ").split())
        expression_words = set(normalized_expression.split())
        target_category = parsed["target_category"].lower()
        has_human_target = bool(expression_words & HUMAN_CATEGORY_WORDS)
        if has_human_target:
            if target_category != "person":
                raise ValueError("Human target categories must normalize to 'person'")
        elif target_category not in normalized_expression:
            raise ValueError(
                f"Target category {target_category!r} is absent from the expression"
            )

        for constraint in constraints:
            if constraint["type"] != "relation":
                continue
            reference = " ".join(constraint["reference"].lower().replace("-", " ").split())
            if reference not in normalized_expression:
                raise ValueError(
                    f"Relation reference {reference!r} is absent from the expression"
                )

    def parse(self, expression: str) -> dict[str, Any]:
        """Parse, validate, and retry at most twice after the first attempt."""
        if not expression.strip():
            raise ValueError("expression must not be empty")
        expression = expression.strip()
        self.last_raw_outputs = []
        base_prompt = self._prompt(expression)
        prompt = base_prompt
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            raw_output = self.generator.generate(None, prompt, max_new_tokens=self.max_new_tokens)
            self.last_raw_outputs.append(raw_output)
            try:
                parsed = self._extract_json_object(raw_output)
                self._validate(parsed, expression)
                return parsed
            except (json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    prompt = (
                        base_prompt
                        + "\nYour previous response was invalid. Correct it and return only JSON.\n"
                        + f"Validation error: {exc}\n"
                        + f"Previous response: {raw_output}\n"
                    )

        raise ConstraintParseError(
            f"Could not parse a valid constraint object after {self.max_retries + 1} attempts: {last_error}",
            self.last_raw_outputs.copy(),
        )
