"""Domain exceptions for structured thinking."""


class CoreError(Exception):
    """Base for all domain errors."""


class SchemaError(CoreError):
    """Invalid schema definition (duplicate fields, empty schema)."""


class CollectionError(CoreError):
    """Failed to collect required fields."""


class ValidationError(CoreError):
    """Collected values fail constraints."""


class PhaseError(CoreError):
    """Reasoning phase fails."""
