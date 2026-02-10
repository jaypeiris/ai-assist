"""Domain enumerations for structured thinking."""

from enum import Enum, auto


class FieldKind(Enum):
    """What kind of input a field accepts."""

    TEXT = auto()
    CHOICE = auto()
    BOOLEAN = auto()
    LIST = auto()


class CollectionStrategy(Enum):
    """How field values are gathered."""

    DETERMINISTIC = auto()
    LLM_ASSISTED = auto()


class ReasoningPhase(Enum):
    """Discrete steps in the thinking pipeline."""

    COLLECT = auto()
    VALIDATE = auto()
    REASON = auto()
    RENDER = auto()
