"""Load and validate YAML schema definitions from disk."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml

from assist.core.enums import FieldKind
from assist.core.errors import SchemaError
from assist.core.models import Field, Schema


SCHEMAS_DIR = Path(os.environ.get("ASSIST_SCHEMAS_DIR", "schemas"))

REQUIRED_KEYS = {"name", "fields"}

REQUIRED_FIELD_KEYS = {"name", "prompt"}


def _validate_raw(data: dict, filepath: Path) -> None:
    """Validate raw YAML structure before building domain objects."""
    missing = REQUIRED_KEYS - data.keys()
    if missing:
        raise SchemaError(f"{filepath}: missing keys {missing}")

    if not isinstance(data["fields"], list) or not data["fields"]:
        raise SchemaError(f"{filepath}: 'fields' must be a non-empty list")

    seen_names: set[str] = set()
    for i, raw_field in enumerate(data["fields"]):
        if not isinstance(raw_field, dict):
            raise SchemaError(
                f"{filepath}: field at index {i} must be a mapping"
            )

        field_missing = REQUIRED_FIELD_KEYS - raw_field.keys()
        if field_missing:
            raise SchemaError(
                f"{filepath}: field at index {i} missing keys {field_missing}"
            )

        fname = raw_field["name"]
        if fname in seen_names:
            raise SchemaError(f"{filepath}: duplicate field name '{fname}'")
        seen_names.add(fname)

        kind_str = str(raw_field.get("kind", "text")).upper()
        valid_kinds = {k.name for k in FieldKind}
        if kind_str not in valid_kinds:
            raise SchemaError(
                f"{filepath}: field '{fname}' has invalid kind "
                f"'{raw_field['kind']}'. Must be one of: "
                f"{', '.join(sorted(valid_kinds))}"
            )

        if kind_str == "CHOICE":
            choices = raw_field.get("choices")
            if not isinstance(choices, list) or not choices:
                raise SchemaError(
                    f"{filepath}: field '{fname}' has kind 'choice' "
                    f"but 'choices' is missing or empty"
                )

        if kind_str != "CHOICE" and raw_field.get("choices"):
            raise SchemaError(
                f"{filepath}: field '{fname}' has 'choices' but kind "
                f"is '{kind_str}', not CHOICE"
            )


def _build_field(raw_field: dict) -> Field:
    """Convert a validated raw field dict to a Field dataclass."""
    kind_str = str(raw_field.get("kind", "text")).upper()
    kind = FieldKind[kind_str]

    choices: tuple[str, ...] = ()
    if "choices" in raw_field:
        choices = tuple(str(c) for c in raw_field["choices"])

    default: Optional[str] = None
    if "default" in raw_field:
        default = str(raw_field["default"])

    required: bool = raw_field.get("required", True)

    return Field(
        name=str(raw_field["name"]),
        description=str(raw_field["prompt"]),
        kind=kind,
        required=required,
        default=default,
        choices=choices,
    )


def load_schema(filepath: Path) -> tuple[str, Schema]:
    """Load a single schema from a YAML file.

    Returns (name, Schema) so the caller can use the name as a dict key.
    """
    with open(filepath, "r") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise SchemaError(f"{filepath}: expected a YAML mapping at top level")
    _validate_raw(data, filepath)
    fields = tuple(_build_field(rf) for rf in data["fields"])
    return data["name"], Schema(fields=fields)


def load_all_schemas(schemas_dir: Path | None = None) -> dict[str, Schema]:
    """Load all *.yaml schemas from the schemas directory."""
    d = schemas_dir or SCHEMAS_DIR
    if not d.is_dir():
        raise FileNotFoundError(f"Schemas directory not found: {d}")
    schemas: dict[str, Schema] = {}
    for filepath in sorted(d.glob("*.yaml")):
        name, schema = load_schema(filepath)
        schemas[name] = schema
    return schemas


def get_missing_required_fields(
    schema: Schema,
    provided_values: dict[str, str],
) -> tuple[Field, ...]:
    """Determine which required fields still need values.

    A required field is considered satisfied if:
    - Its name appears as a key in provided_values, OR
    - It has a non-None default value.

    Args:
        schema: The schema to check against.
        provided_values: Merged dict of all values supplied by the caller
                         (CLI positional args + --set overrides combined).

    Returns:
        Tuple of Field objects that are required but have no value and no default.
    """
    missing: list[Field] = []
    for field in schema.required_fields():
        if field.name in provided_values:
            continue
        if field.default is not None:
            continue
        missing.append(field)
    return tuple(missing)
