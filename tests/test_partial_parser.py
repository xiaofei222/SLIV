from __future__ import annotations

import json

import pytest

from src.constraints.anchoring import find_anchor
from src.constraints.fragment_rules import explicit_relation
from src.constraints.partial_parser import PartialConstraintParser


class FakeGenerator:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def generate(self, image, prompt, max_new_tokens=None):
        self.calls += 1
        value = self.outputs[min(self.calls - 1, len(self.outputs) - 1)]
        return value


def parse(expression, payload):
    return PartialConstraintParser(FakeGenerator([json.dumps(payload)])).parse_partial(expression)


def target(category, span):
    return {"category": category, "source_span": span}


def test_source_span_anchored():
    assert find_anchor("A red dog", "red")["matched"]


def test_source_span_missing():
    assert not find_anchor("A red dog", "blue")["matched"]


def test_human_alias_person():
    result = parse("the guy", {"target": target("guy", "guy"), "constraints": []})
    assert result.canonical_parse["target_category"] == "person"


@pytest.mark.parametrize("span,category", [("cats", "cat"), ("dogs", "dog"), ("bottles", "bottle")])
def test_plural_target(span, category):
    assert parse(span, {"target": target(category, span), "constraints": []}).status == "TARGET_ONLY"


def test_explicit_left_of():
    result = parse("dog left of chair", {"target": target("dog", "dog"), "constraints": [{"type": "relation", "relation": "left_of", "relation_span": "left of", "reference": "chair", "reference_span": "chair"}]})
    assert result.canonical_parse["constraints"][1]["relation"] == "left_of"
    assert explicit_relation("left") is None


@pytest.mark.parametrize("expression", ["left cat", "right person", "top dog", "bottom bottle", "cat on left", "person on the right"])
def test_direction_only_recovery(expression):
    span = expression.split()[-1] if expression.split()[0] in {"left", "right", "top", "bottom"} else expression.split()[0]
    result = parse(expression, {"target": target("person" if span == "person" else span, span), "constraints": []})
    assert result.status == "PARTIAL"
    assert result.canonical_parse["constraints"][1]["type"] == "ordinal"


def test_unsupported_middle_is_target_only():
    assert parse("middle elephant", {"target": target("elephant", "elephant"), "constraints": []}).status == "TARGET_ONLY"


def test_hallucinated_reference_dropped():
    result = parse("left cat", {"target": target("cat", "cat"), "constraints": [{"type": "relation", "relation": "left_of", "relation_span": "left", "reference": "person", "reference_span": "person"}]})
    assert all(item["type"] != "relation" for item in result.canonical_parse["constraints"])
    assert result.dropped_constraints[0]["drop_reason"] in {"relation_span_not_explicit", "unanchored_reference"}


def test_same_target_guard():
    result = parse("left dog", {"target": target("dog", "dog"), "constraints": [{"type": "relation", "relation": "left_of", "relation_span": "left", "reference": "dog", "reference_span": "dog"}]})
    assert all(item.get("type") != "relation" for item in result.canonical_parse["constraints"])


def test_same_target_second_mention_allowed():
    result = parse("dog left of dog", {"target": target("dog", "dog"), "constraints": [{"type": "relation", "relation": "left_of", "relation_span": "left of", "reference": "dog", "reference_span": "dog"}]})
    assert result.status == "FULL"


def test_attribute_anchor():
    result = parse("small dog", {"target": target("dog", "dog"), "constraints": [{"type": "attribute", "value": "small", "source_span": "small"}]})
    assert result.status == "FULL"


def test_invalid_attribute_dropped_only():
    result = parse("small dog", {"target": target("dog", "dog"), "constraints": [{"type": "attribute", "value": "large", "source_span": "large"}]})
    assert result.status == "TARGET_ONLY"
    assert result.dropped_constraints[0]["drop_reason"] == "unanchored_source_span"


def test_ordinal_second_right():
    result = parse("second person from the right", {"target": target("person", "person"), "constraints": [{"type": "ordinal", "value": 2, "direction": "right", "source_span": "second person from the right"}]})
    assert result.status == "FULL"
    assert result.canonical_parse["constraints"][1]["value"] == 2


def test_invalid_ordinal_dropped():
    result = parse("second person from the right", {"target": target("person", "person"), "constraints": [{"type": "ordinal", "value": 3, "direction": "right", "source_span": "second person from the right"}]})
    assert result.status == "TARGET_ONLY"


def test_count_two():
    result = parse("two dogs", {"target": target("dogs", "dogs"), "constraints": [{"type": "count", "count": 2, "source_span": "two dogs"}]})
    assert result.status == "FULL"


def test_invalid_count_dropped():
    result = parse("two dogs", {"target": target("dogs", "dogs"), "constraints": [{"type": "count", "count": 3, "source_span": "two dogs"}]})
    assert result.status == "TARGET_ONLY"


def test_constraint_reindexing():
    result = parse("small dog", {"target": target("dog", "dog"), "constraints": [{"type": "attribute", "value": "large", "source_span": "large"}, {"type": "attribute", "value": "small", "source_span": "small"}]})
    assert [item["id"] for item in result.canonical_parse["constraints"]] == ["c1", "c2"]


def test_partial_status_after_drop():
    result = parse("small dog", {"target": target("dog", "dog"), "constraints": [{"type": "attribute", "value": "large", "source_span": "large"}, {"type": "attribute", "value": "small", "source_span": "small"}]})
    assert result.status == "PARTIAL"


def test_target_only_status():
    assert parse("middle elephant", {"target": target("elephant", "elephant"), "constraints": []}).status == "TARGET_ONLY"


def test_fail_status_after_fallback_failure():
    generator = FakeGenerator(["{}", "{}", "{}"])
    result = PartialConstraintParser(generator).parse_partial("unknown")
    assert result.status == "FAIL"


def test_target_fallback_one_call():
    generator = FakeGenerator(["{}", json.dumps(target("dog", "dog"))])
    result = PartialConstraintParser(generator).parse_partial("dog")
    assert result.status == "TARGET_ONLY"
    assert result.target_fallback_used is True
    assert result.model_calls == 3  # two main attempts plus one targeted fallback


def test_main_json_retry_max_one():
    generator = FakeGenerator(["not json", json.dumps({"target": target("dog", "dog"), "constraints": []})])
    result = PartialConstraintParser(generator).parse_partial("dog")
    assert result.main_parse_attempts == 2


def test_model_calls_at_most_three():
    generator = FakeGenerator(["not json", "still not json", "{}"])
    result = PartialConstraintParser(generator).parse_partial("dog")
    assert result.model_calls <= 3


def test_canonical_schema_legacy_compatible():
    result = parse("man wearing red shirt", {"target": target("man", "man"), "constraints": [{"type": "attribute", "value": "red shirt", "source_span": "red shirt"}]})
    assert set(result.canonical_parse) == {"target_category", "constraints"}
    assert all(set(item) <= {"id", "type", "value", "relation", "reference", "count", "direction"} for item in result.canonical_parse["constraints"])


def test_json_serialization():
    result = parse("blue cup", {"target": target("cup", "cup"), "constraints": [{"type": "attribute", "value": "blue", "source_span": "blue"}]})
    json.dumps(result.to_dict(), allow_nan=False)


def test_accepted_anchor_flags_are_true():
    result = parse("blue cup", {"target": target("cup", "cup"), "constraints": [{"type": "attribute", "value": "blue", "source_span": "blue"}]})
    assert all(item["anchor_valid"] for item in result.constraint_provenance)


def test_target_provenance_records_match():
    result = parse("the guy", {"target": target("guy", "guy"), "constraints": []})
    assert result.target_provenance["match_count"] == 1


def test_direction_origin_is_recorded():
    result = parse("left cat", {"target": target("cat", "cat"), "constraints": []})
    assert result.constraint_provenance[0]["origin"] == "deterministic_fragment_recovery"


def test_explicit_relation_origin_model():
    result = parse("dog left of chair", {"target": target("dog", "dog"), "constraints": [{"type": "relation", "relation": "left_of", "relation_span": "left of", "reference": "chair", "reference_span": "chair"}]})
    assert result.constraint_provenance[0]["origin"] == "model"


def test_front_is_not_recovered():
    result = parse("front bottle", {"target": target("bottle", "bottle"), "constraints": []})
    assert result.status == "TARGET_ONLY"


def test_bare_right_not_binary_relation():
    result = parse("right cat", {"target": target("cat", "cat"), "constraints": [{"type": "relation", "relation": "right_of", "relation_span": "right", "reference": "person", "reference_span": "person"}]})
    assert all(item.get("type") != "relation" for item in result.canonical_parse["constraints"])


def test_dropped_constraint_preserves_raw():
    result = parse("small dog", {"target": target("dog", "dog"), "constraints": [{"type": "attribute", "value": "large", "source_span": "large"}]})
    assert "raw" in result.dropped_constraints[0]

