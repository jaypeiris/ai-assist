"""Tests for schema loading, validation, and missing-field detection."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from assist.core.enums import FieldKind
from assist.core.errors import SchemaError
from assist.core.models import Field, Schema
from assist.schemas import (
    get_missing_required_fields,
    load_all_schemas,
    load_schema,
)


# ── Helpers ──────────────────────────────────────────────────────────


def _write_schema(directory: Path, filename: str, data: dict) -> Path:
    filepath = directory / filename
    filepath.write_text(yaml.dump(data))
    return filepath


def _minimal_schema_data(
    name: str = "test_schema",
    fields: list[dict] | None = None,
) -> dict:
    if fields is None:
        fields = [{"name": "topic", "prompt": "What is the topic?"}]
    return {"name": name, "fields": fields}


# ── TestLoadSchema ───────────────────────────────────────────────────


class TestLoadSchema:
    def test_load_minimal_schema(self, tmp_path: Path) -> None:
        fp = _write_schema(tmp_path, "s.yaml", _minimal_schema_data())
        name, schema = load_schema(fp)

        assert name == "test_schema"
        assert len(schema.fields) == 1

        f = schema.fields[0]
        assert f.name == "topic"
        assert f.description == "What is the topic?"
        assert f.kind == FieldKind.TEXT
        assert f.required is True
        assert f.default is None
        assert f.choices == ()

    def test_load_schema_all_field_types(self, tmp_path: Path) -> None:
        data = _minimal_schema_data(fields=[
            {"name": "a", "prompt": "a?", "kind": "text"},
            {"name": "b", "prompt": "b?", "kind": "choice", "choices": ["x", "y"]},
            {"name": "c", "prompt": "c?", "kind": "boolean"},
            {"name": "d", "prompt": "d?", "kind": "list"},
        ])
        fp = _write_schema(tmp_path, "s.yaml", data)
        _, schema = load_schema(fp)

        assert schema.fields[0].kind == FieldKind.TEXT
        assert schema.fields[1].kind == FieldKind.CHOICE
        assert schema.fields[2].kind == FieldKind.BOOLEAN
        assert schema.fields[3].kind == FieldKind.LIST

    def test_load_schema_prompt_maps_to_description(self, tmp_path: Path) -> None:
        data = _minimal_schema_data(fields=[
            {"name": "x", "prompt": "Enter your value"},
        ])
        fp = _write_schema(tmp_path, "s.yaml", data)
        _, schema = load_schema(fp)

        assert schema.fields[0].description == "Enter your value"

    def test_load_schema_optional_field_with_default(self, tmp_path: Path) -> None:
        data = _minimal_schema_data(fields=[
            {"name": "ctx", "prompt": "Context?", "required": False, "default": "none"},
        ])
        fp = _write_schema(tmp_path, "s.yaml", data)
        _, schema = load_schema(fp)

        f = schema.fields[0]
        assert f.required is False
        assert f.default == "none"

    def test_load_schema_choice_with_choices(self, tmp_path: Path) -> None:
        data = _minimal_schema_data(fields=[
            {"name": "lang", "prompt": "Language?", "kind": "choice",
             "choices": ["python", "rust", "go"]},
        ])
        fp = _write_schema(tmp_path, "s.yaml", data)
        _, schema = load_schema(fp)

        assert schema.fields[0].choices == ("python", "rust", "go")

    def test_load_schema_name_returned_separately(self, tmp_path: Path) -> None:
        data = _minimal_schema_data(name="my_schema")
        fp = _write_schema(tmp_path, "s.yaml", data)
        name, schema = load_schema(fp)

        assert name == "my_schema"
        assert not hasattr(schema, "name")

    def test_load_schema_field_order_preserved(self, tmp_path: Path) -> None:
        data = _minimal_schema_data(fields=[
            {"name": "c_field", "prompt": "c"},
            {"name": "a_field", "prompt": "a"},
            {"name": "b_field", "prompt": "b"},
        ])
        fp = _write_schema(tmp_path, "s.yaml", data)
        _, schema = load_schema(fp)

        assert schema.field_names() == ("c_field", "a_field", "b_field")

    def test_load_schema_boolean_default_coerced_to_string(self, tmp_path: Path) -> None:
        data = _minimal_schema_data(fields=[
            {"name": "flag", "prompt": "Enable?", "kind": "boolean",
             "required": False, "default": True},
        ])
        fp = _write_schema(tmp_path, "s.yaml", data)
        _, schema = load_schema(fp)

        assert schema.fields[0].default == "True"
        assert isinstance(schema.fields[0].default, str)


# ── TestLoadSchemaValidation ─────────────────────────────────────────


class TestLoadSchemaValidation:
    def test_not_a_mapping(self, tmp_path: Path) -> None:
        fp = tmp_path / "s.yaml"
        fp.write_text("just a string")
        with pytest.raises(SchemaError, match="expected a YAML mapping"):
            load_schema(fp)

    def test_missing_top_level_keys(self, tmp_path: Path) -> None:
        fp = _write_schema(tmp_path, "s.yaml", {"name": "incomplete"})
        with pytest.raises(SchemaError, match="missing keys"):
            load_schema(fp)

    def test_fields_not_a_list(self, tmp_path: Path) -> None:
        fp = _write_schema(tmp_path, "s.yaml", {"name": "x", "fields": "not a list"})
        with pytest.raises(SchemaError, match="must be a non-empty list"):
            load_schema(fp)

    def test_fields_empty_list(self, tmp_path: Path) -> None:
        fp = _write_schema(tmp_path, "s.yaml", {"name": "x", "fields": []})
        with pytest.raises(SchemaError, match="must be a non-empty list"):
            load_schema(fp)

    def test_field_not_a_mapping(self, tmp_path: Path) -> None:
        fp = _write_schema(tmp_path, "s.yaml", {"name": "x", "fields": ["bare_string"]})
        with pytest.raises(SchemaError, match="must be a mapping"):
            load_schema(fp)

    def test_field_missing_name(self, tmp_path: Path) -> None:
        fp = _write_schema(tmp_path, "s.yaml", _minimal_schema_data(fields=[
            {"prompt": "no name here"},
        ]))
        with pytest.raises(SchemaError, match="missing keys"):
            load_schema(fp)

    def test_field_missing_prompt(self, tmp_path: Path) -> None:
        fp = _write_schema(tmp_path, "s.yaml", _minimal_schema_data(fields=[
            {"name": "x"},
        ]))
        with pytest.raises(SchemaError, match="missing keys"):
            load_schema(fp)

    def test_duplicate_field_names(self, tmp_path: Path) -> None:
        fp = _write_schema(tmp_path, "s.yaml", _minimal_schema_data(fields=[
            {"name": "dup", "prompt": "first"},
            {"name": "dup", "prompt": "second"},
        ]))
        with pytest.raises(SchemaError, match="duplicate field name 'dup'"):
            load_schema(fp)

    def test_invalid_kind(self, tmp_path: Path) -> None:
        fp = _write_schema(tmp_path, "s.yaml", _minimal_schema_data(fields=[
            {"name": "x", "prompt": "x?", "kind": "invalid"},
        ]))
        with pytest.raises(SchemaError, match="invalid kind"):
            load_schema(fp)

    def test_choice_without_choices(self, tmp_path: Path) -> None:
        fp = _write_schema(tmp_path, "s.yaml", _minimal_schema_data(fields=[
            {"name": "x", "prompt": "x?", "kind": "choice"},
        ]))
        with pytest.raises(SchemaError, match="'choices' is missing or empty"):
            load_schema(fp)

    def test_choice_with_empty_choices(self, tmp_path: Path) -> None:
        fp = _write_schema(tmp_path, "s.yaml", _minimal_schema_data(fields=[
            {"name": "x", "prompt": "x?", "kind": "choice", "choices": []},
        ]))
        with pytest.raises(SchemaError, match="'choices' is missing or empty"):
            load_schema(fp)

    def test_non_choice_with_choices(self, tmp_path: Path) -> None:
        fp = _write_schema(tmp_path, "s.yaml", _minimal_schema_data(fields=[
            {"name": "x", "prompt": "x?", "kind": "text", "choices": ["a", "b"]},
        ]))
        with pytest.raises(SchemaError, match="has 'choices' but kind is"):
            load_schema(fp)


# ── TestLoadAllSchemas ───────────────────────────────────────────────


class TestLoadAllSchemas:
    def test_load_all_finds_schemas(self, tmp_path: Path) -> None:
        for n in ("alpha", "beta", "gamma"):
            _write_schema(tmp_path, f"{n}.yaml", _minimal_schema_data(name=n))

        result = load_all_schemas(tmp_path)
        assert set(result.keys()) == {"alpha", "beta", "gamma"}

    def test_load_all_missing_directory(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="Schemas directory not found"):
            load_all_schemas(tmp_path / "nonexistent")

    def test_load_all_empty_directory(self, tmp_path: Path) -> None:
        d = tmp_path / "empty"
        d.mkdir()
        assert load_all_schemas(d) == {}

    def test_load_all_ignores_non_yaml(self, tmp_path: Path) -> None:
        _write_schema(tmp_path, "good.yaml", _minimal_schema_data(name="good"))
        (tmp_path / "notes.txt").write_text("not a schema")
        (tmp_path / "data.json").write_text("{}")

        result = load_all_schemas(tmp_path)
        assert list(result.keys()) == ["good"]


# ── TestGetMissingRequiredFields ─────────────────────────────────────


def _make_field(
    name: str,
    required: bool = True,
    default: str | None = None,
) -> Field:
    return Field(
        name=name,
        description=f"{name}?",
        kind=FieldKind.TEXT,
        required=required,
        default=default,
    )


class TestGetMissingRequiredFields:
    def test_no_fields_missing_when_all_provided(self) -> None:
        schema = Schema(fields=(_make_field("a"), _make_field("b")))
        result = get_missing_required_fields(schema, {"a": "1", "b": "2"})
        assert result == ()

    def test_missing_required_field_returned(self) -> None:
        f = _make_field("topic")
        schema = Schema(fields=(f,))
        result = get_missing_required_fields(schema, {})
        assert result == (f,)

    def test_field_with_default_not_missing(self) -> None:
        schema = Schema(fields=(_make_field("x", default="fallback"),))
        result = get_missing_required_fields(schema, {})
        assert result == ()

    def test_optional_field_never_missing(self) -> None:
        schema = Schema(fields=(_make_field("opt", required=False),))
        result = get_missing_required_fields(schema, {})
        assert result == ()

    def test_empty_provided_values(self) -> None:
        a = _make_field("a")
        b = _make_field("b")
        schema = Schema(fields=(a, b))
        result = get_missing_required_fields(schema, {})
        assert result == (a, b)

    def test_all_required_have_defaults(self) -> None:
        schema = Schema(fields=(
            _make_field("a", default="d1"),
            _make_field("b", default="d2"),
        ))
        result = get_missing_required_fields(schema, {})
        assert result == ()

    def test_mixed_scenario(self) -> None:
        provided = _make_field("provided")
        defaulted = _make_field("defaulted", default="val")
        optional = _make_field("optional", required=False)
        missing = _make_field("missing")

        schema = Schema(fields=(provided, defaulted, optional, missing))
        result = get_missing_required_fields(schema, {"provided": "yes"})
        assert result == (missing,)

    def test_provided_empty_string_counts_as_provided(self) -> None:
        schema = Schema(fields=(_make_field("topic"),))
        result = get_missing_required_fields(schema, {"topic": ""})
        assert result == ()

    def test_order_matches_schema_field_order(self) -> None:
        c = _make_field("c")
        a = _make_field("a")
        b = _make_field("b")
        schema = Schema(fields=(c, a, b))
        result = get_missing_required_fields(schema, {})
        assert result == (c, a, b)

    def test_provided_values_for_unknown_fields_ignored(self) -> None:
        f = _make_field("real")
        schema = Schema(fields=(f,))
        result = get_missing_required_fields(schema, {"fake": "v", "real": "v"})
        assert result == ()
