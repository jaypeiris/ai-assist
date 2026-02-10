"""Fill template slots and render the final prompt."""
from __future__ import annotations

from jinja2 import BaseLoader, Environment

from assist.templates import Template


# Priority order for mapping the positional <idea> arg to a slot.
IDEA_SLOT_PRIORITY = ["problem", "system", "workflow", "decision", "trigger", "step"]


def choose_idea_slot(slots: list[str]) -> str:
    """Pick which slot receives the positional <idea> argument."""
    for candidate in IDEA_SLOT_PRIORITY:
        if candidate in slots:
            return candidate
    return slots[0]


def build_context(
    template: Template,
    idea: str,
    overrides: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build the full slot->value mapping for rendering.

    1. Start from template defaults.
    2. Set the auto-chosen idea slot.
    3. Apply explicit --set overrides.
    """
    context: dict[str, str] = dict(template.defaults)

    idea_slot = choose_idea_slot(template.slots)
    context[idea_slot] = idea

    if overrides:
        for key, value in overrides.items():
            if key not in template.slots:
                raise ValueError(
                    f"Unknown slot '{key}'. Available: {', '.join(template.slots)}"
                )
            context[key] = value

    # Check for any slots still unfilled.
    missing = [s for s in template.slots if s not in context]
    if missing:
        raise ValueError(
            f"Slots without values or defaults: {', '.join(missing)}. "
            f"Use --set key=value to provide them."
        )
    return context


def render_prompt(template: Template, context: dict[str, str]) -> str:
    """Render the Jinja2 prompt string with the given context."""
    env = Environment(
        loader=BaseLoader(),
        variable_start_string="{{",
        variable_end_string="}}",
        keep_trailing_newline=True,
    )
    tpl = env.from_string(template.prompt)
    return tpl.render(**context)
