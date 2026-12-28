"""The two assistant-endpoint JSON Schemas are valid and describe the plan's shapes."""

from __future__ import annotations

import json
from importlib import resources
from typing import Any

import pytest
from jsonschema import Draft202012Validator, ValidationError

NAMES = ["business_hub_assistant_v1", "focus_shield_assistant_v1"]


def load(name: str) -> dict[str, Any]:
    path = resources.files("personal_assistant.contracts.http_schemas") / f"{name}.json"
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def validator(schema: dict[str, Any], defn: str) -> Draft202012Validator:
    return Draft202012Validator({"$ref": f"#/$defs/{defn}", "$defs": schema["$defs"]})


@pytest.mark.parametrize("name", NAMES)
def test_schema_is_valid_and_refs_resolve(name: str) -> None:
    schema = load(name)
    Draft202012Validator.check_schema(schema)
    for ep in schema["x-endpoints"]:
        for key in ("request", "response"):
            if key in ep:
                assert ep[key] in schema["$defs"], ep
    for ref in schema["x-errors"].values():
        assert ref in schema["$defs"]


def test_business_hub_requests() -> None:
    s = load("business_hub_assistant_v1")
    v = validator(s, "CreateTaskRequest")
    v.validate({"title": "Call Sam", "due_date": "2026-12-11", "kind": "follow_up", "deal_id": 3})
    for bad in (
        {},
        {"title": ""},
        {"title": "x" * 301},
        {"title": "a", "kind": "email"},
        {"title": "a", "z": 1},
    ):
        with pytest.raises(ValidationError):
            v.validate(bad)
    iv = validator(s, "CreateInteractionRequest")
    iv.validate({"deal_id": 1, "kind": "call", "summary": "ok"})
    with pytest.raises(ValidationError):
        iv.validate({"kind": "call"})  # needs deal_id, org_id or contact_id
    with pytest.raises(ValidationError):
        iv.validate({"deal_id": 1, "kind": "email"})  # excluded on purpose
    with pytest.raises(ValidationError):
        iv.validate({"deal_id": 1, "kind": "note", "summary": "x" * 1001})


def test_business_hub_responses() -> None:
    s = load("business_hub_assistant_v1")
    validator(s, "ListDealsResponse").validate(
        {
            "schema_version": 1,
            "deals": [
                {
                    "id": 1,
                    "title": "t",
                    "org_id": None,
                    "org_name": None,
                    "stage": "lead",
                    "stage_changed_utc": 5,
                    "next_task": {"id": 2, "title": "x", "due_date": None},
                }
            ],
        }
    )
    validator(s, "CreateTaskResponse").validate({"id": 1, "write_id": 2, "undo_until_utc": 3})
    validator(s, "CompleteTaskResponse").validate(
        {"id": 1, "status": "done", "write_id": 2, "undo_until_utc": 3}
    )
    with pytest.raises(ValidationError):
        validator(s, "ListTasksResponse").validate({"schema_version": 2, "tasks": []})
    validator(s, "UndoResponse").validate({"undone": True})


def test_focus_shield_shapes() -> None:
    s = load("focus_shield_assistant_v1")
    d = validator(s, "CreateDistractionLogRequest")
    d.validate({"category_name": "social", "minutes": 20})
    for bad in (
        {"minutes": 20},
        {"category_id": 1, "minutes": 0},
        {"category_id": 1, "minutes": 601},
        {"category_id": 1, "minutes": 5, "note": "n" * 201},
    ):
        with pytest.raises(ValidationError):
            d.validate(bad)
    life = validator(s, "CreateLifeLogRequest")
    life.validate({"kind": "gym", "minutes": 45})
    with pytest.raises(ValidationError):
        life.validate({"kind": "other"})
    validator(s, "ListCategoriesResponse").validate(
        {
            "schema_version": 1,
            "categories": [{"id": 1, "name": "n", "daily_limit_min": None, "today_min": 3, "over": False}],
        }
    )
    validator(s, "ListInboxResponse").validate({"schema_version": 1, "items": []})
    validator(s, "CreateDistractionLogResponse").validate(
        {"id": 1, "write_id": 2, "today_min": 20, "over": False, "undo_until_utc": 9}
    )


def test_error_shapes() -> None:
    s = load("business_hub_assistant_v1")
    validator(s, "Error401").validate({"error": "unauthorised"})
    validator(s, "Error422").validate({"error": "invalid", "field": "title"})
    with pytest.raises(ValidationError):
        validator(s, "Error410").validate({"error": "gone"})
