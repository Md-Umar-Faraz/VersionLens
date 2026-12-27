from copy import deepcopy

import pytest
from generation_support import supported
from pydantic import ValidationError

from app.services.generation.models import (
    GeneratedAnswer,
    GenerationConfig,
    compact_json,
    generated_answer_schema,
)


def test_compact_schema_preserves_fields_and_adds_only_branch_constraints():
    original = GeneratedAnswer.model_json_schema()

    def expand(value):
        if isinstance(value, dict):
            if "$ref" in value:
                return expand(original["$defs"][value["$ref"].split("/")[-1]])
            return {k: expand(v) for k, v in value.items() if k not in {"title", "$defs"}}
        if isinstance(value, list):
            return [expand(v) for v in value]
        return value

    base = expand(original)
    expected = []
    for status in ("answered", "insufficient_evidence"):
        branch = deepcopy(base)
        branch["properties"]["status"] = {"const": status}
        if status == "answered":
            branch["properties"]["claims"]["minItems"] = 1
        else:
            branch["properties"]["claims"] = {"type": "array", "maxItems": 0}
            branch["properties"]["unanswered"]["minItems"] = 1
        expected.append(branch)
    assert generated_answer_schema() == {"anyOf": expected}
    assert GeneratedAnswer.model_json_schema() == original


def test_schema_budget_and_fresh_results():
    schema = generated_answer_schema()
    assert len(compact_json(schema).encode("utf-8")) == 829
    assert GenerationConfig().input_budget == 2816
    schema["anyOf"][0]["properties"].clear()
    assert generated_answer_schema()["anyOf"][0]["properties"]


@pytest.mark.parametrize(
    "status,has_claims,has_unanswered,valid",
    [
        ("answered", True, False, True),
        ("answered", True, True, True),
        ("insufficient_evidence", False, True, True),
        ("answered", False, True, False),
        ("insufficient_evidence", True, True, False),
        ("insufficient_evidence", False, False, False),
    ],
)
def test_branch_cardinalities_agree_with_runtime(status, has_claims, has_unanswered, valid):
    value = supported()
    value.update(
        status=status,
        claims=value["claims"] if has_claims else [],
        unanswered=["Not covered"] if has_unanswered else [],
    )
    properties = next(
        b["properties"]
        for b in generated_answer_schema()["anyOf"]
        if b["properties"]["status"]["const"] == status
    )
    # Check the specific cross-field contract, not a substitute JSON Schema engine.
    within_bounds = all(
        properties[field].get("minItems", 0) <= len(value[field]) <= properties[field]["maxItems"]
        for field in ("claims", "unanswered")
    )
    assert within_bounds == valid
    if valid:
        assert GeneratedAnswer.model_validate(value).status == status
    else:
        with pytest.raises(ValidationError):
            GeneratedAnswer.model_validate(value)


@pytest.mark.parametrize("ids", [[], ["E0"], ["E100"], ["E1", 2], ["E1"] * 6])
def test_invalid_evidence_ids_rejected(ids):
    value = supported()
    value["claims"][0]["evidence_ids"] = ids
    with pytest.raises(ValidationError):
        GeneratedAnswer.model_validate(value)
