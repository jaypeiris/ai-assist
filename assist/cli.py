"""Typer CLI for the assist tool."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer

from assist.templates import load_all, TEMPLATES_DIR
from assist.render import build_context, choose_idea_slot, render_prompt
from assist.llm import call_llm
from assist.interview import run_interview
from assist.schemas import load_schema, SCHEMAS_DIR
from assist.core.errors import CollectionError, PhaseError, SchemaError
from assist.core.models import Schema
from assist.collect import collect_fields, collect_fields_llm, collect_fields_noninteractive
from assist.reasoning import run_reasoning
from assist.synthesis import synthesize_deterministic
from assist.output import render_plain
from assist.runstate import RunState

app = typer.Typer(
    help=(
        "Structured thinking tool with optional LLM acceleration.\n\n"
        "Guarantees:\n"
        "  - Deterministic by default (no LLM calls without explicit flags).\n"
        "  - All LLM interactions are bounded (max turns, max requests).\n"
        "  - Runs are reproducible via --save-run / replay.\n"
        "  - Non-interactive mode available for scripting (-n).\n\n"
        "Primary command: brainstorm\n"
        "Replay saved runs: replay <file>"
    ),
)


def _parse_overrides(raw: list[str] | None) -> dict[str, str]:
    """Parse --set key=value flags into a dict. Supports \\n for newlines."""
    if not raw:
        return {}
    result: dict[str, str] = {}
    for item in raw:
        if "=" not in item:
            print(f"Error: --set value must be key=value, got: {item}", file=sys.stderr)
            raise typer.Exit(1)
        key, value = item.split("=", 1)
        result[key.strip()] = value.replace("\\n", "\n")
    return result


@app.command()
def list_templates() -> None:
    """List available prompt templates."""
    try:
        templates = load_all()
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        raise typer.Exit(1)
    if not templates:
        print("No templates found.", file=sys.stderr)
        raise typer.Exit(1)
    for tpl in templates.values():
        print(f"{tpl.name:20s}  {tpl.description}")


# Typer maps "list_templates" to "list-templates"; alias to "list".
app.command(name="list")(list_templates)


@app.command()
def render(
    template_name: str,
    idea: str,
    set_: Annotated[
        Optional[list[str]],
        typer.Option("--set", help="Override a slot: --set key=value"),
    ] = None,
) -> None:
    """Render a prompt template to stdout."""
    templates = _load_or_exit()
    tpl = _get_template_or_exit(templates, template_name)
    overrides = _parse_overrides(set_)
    try:
        context = build_context(tpl, idea, overrides)
        output = render_prompt(tpl, context)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        raise typer.Exit(1)
    print(output)


@app.command()
def run(
    template_name: str,
    idea: str,
    set_: Annotated[
        Optional[list[str]],
        typer.Option("--set", help="Override a slot: --set key=value"),
    ] = None,
    model: Annotated[
        Optional[str],
        typer.Option(help="Model name to use with the LLM provider."),
    ] = None,
) -> None:
    """Render a prompt and send it to an LLM."""
    templates = _load_or_exit()
    tpl = _get_template_or_exit(templates, template_name)
    overrides = _parse_overrides(set_)
    try:
        context = build_context(tpl, idea, overrides)
        prompt = render_prompt(tpl, context)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        raise typer.Exit(1)
    try:
        output = call_llm(prompt, model)
    except PhaseError as e:
        print(f"Error: {e}", file=sys.stderr)
        raise typer.Exit(1)
    print(output)


@app.command()
def decide(
    template_name: str,
    idea: Annotated[
        Optional[str],
        typer.Argument(help="High-level idea. If omitted, you will be prompted."),
    ] = None,
    set_: Annotated[
        Optional[list[str]],
        typer.Option("--set", help="Override a slot: --set key=value"),
    ] = None,
    model: Annotated[
        Optional[str],
        typer.Option(help="Model name to use with the LLM provider."),
    ] = None,
) -> None:
    """Run an interactive decision interview, then print a final synthesis.

    If IDEA is omitted, you will be asked a seed question first.
    """
    templates = _load_or_exit()
    tpl = _get_template_or_exit(templates, template_name)
    overrides = _parse_overrides(set_)

    # If no idea provided, prompt the user for the primary slot value.
    if idea is None:
        slot_name = choose_idea_slot(tpl.slots)
        try:
            idea = input(f"Briefly describe the {slot_name}: ")
        except EOFError:
            idea = ""
        if not idea.strip():
            print("Error: no input provided.", file=sys.stderr)
            raise typer.Exit(1)

    try:
        context = build_context(tpl, idea, overrides)
        base_prompt = render_prompt(tpl, context)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        raise typer.Exit(1)
    try:
        output = run_interview(base_prompt, model)
    except PhaseError as e:
        print(f"Error: {e}", file=sys.stderr)
        raise typer.Exit(1)
    print(output)


@app.command()
def doctor() -> None:
    """Validate templates, rendering, and API key availability."""
    ok = True

    # 1. Check templates dir.
    tdir = TEMPLATES_DIR
    if not tdir.is_dir():
        print(f"FAIL  Templates directory missing: {tdir}")
        ok = False
    else:
        print(f"OK    Templates directory: {tdir}")

    # 2. Load at least one template.
    try:
        templates = load_all()
        if not templates:
            raise ValueError("no templates found")
        print(f"OK    Loaded {len(templates)} template(s)")
    except Exception as e:
        print(f"FAIL  Loading templates: {e}")
        ok = False
        templates = {}

    # 3. Try rendering each template with dummy values.
    for name, tpl in templates.items():
        try:
            dummy = {s: "test" for s in tpl.slots}
            render_prompt(tpl, dummy)
            print(f"OK    Render '{name}'")
        except Exception as e:
            print(f"FAIL  Render '{name}': {e}")
            ok = False

    # 4. Check API key if a provider is configured.
    provider = os.environ.get("ASSIST_LLM_PROVIDER", "").lower()
    if provider == "openai":
        if os.environ.get("OPENAI_API_KEY"):
            print("OK    OPENAI_API_KEY is set")
        else:
            print("FAIL  OPENAI_API_KEY is not set")
            ok = False
    elif provider == "anthropic":
        if os.environ.get("ANTHROPIC_API_KEY"):
            print("OK    ANTHROPIC_API_KEY is set")
        else:
            print("FAIL  ANTHROPIC_API_KEY is not set")
            ok = False
    elif provider:
        print(f"FAIL  Unknown ASSIST_LLM_PROVIDER: {provider}")
        ok = False
    else:
        print("SKIP  ASSIST_LLM_PROVIDER not set (LLM calls disabled)")

    if not ok:
        raise typer.Exit(1)
    print("\nAll checks passed.")


# ── mode commands ────────────────────────────────────────────────────


@app.command()
def brainstorm(
    set_: Annotated[
        Optional[list[str]],
        typer.Option("--set", help="Override a field: --set key=value"),
    ] = None,
    model: Annotated[
        Optional[str],
        typer.Option(help="Model name to use with the LLM provider."),
    ] = None,
    llm_input: Annotated[
        bool,
        typer.Option("--llm-input", help="Use LLM to suggest field values."),
    ] = False,
    non_interactive: Annotated[
        bool,
        typer.Option(
            "--non-interactive", "-n",
            help="No stdin prompts. All inputs from --set or defaults.",
        ),
    ] = False,
    save_run: Annotated[
        Optional[str],
        typer.Option("--save-run", help="Save run state to a JSON file for replay."),
    ] = None,
) -> None:
    """Brainstorm ideas around a problem.

    Pipeline: collect inputs -> [reasoning (LLM, optional)] -> synthesis -> render.

    Guarantees:
      - Deterministic by default: no LLM calls, no API keys needed.
      - Reasoning only runs when ASSIST_LLM_PROVIDER is set.
      - Reasoning is bounded (max 5 turns).
      - Non-interactive mode (-n) makes zero stdin reads.
      - Output is deterministic given the same inputs.

    Failure modes:
      - Missing required fields without defaults: exit 1.
      - --llm-input without ASSIST_LLM_PROVIDER: exit 1.
      - Schema file missing: exit 1 with path shown.

    Flags:
      --set key=value   Pre-fill a field (repeatable).
      --llm-input       Use LLM to suggest field values (requires provider).
      -n                Non-interactive: no stdin, no reasoning.
      --save-run FILE   Save run state for later replay.
      --model NAME      Override the LLM model.
    """
    schema = _load_schema_or_exit("brainstorm")
    overrides = _parse_overrides(set_)

    has_provider = bool(os.environ.get("ASSIST_LLM_PROVIDER", ""))

    # Phase 1: Collection (always).
    if non_interactive:
        try:
            values = collect_fields_noninteractive(schema, overrides)
        except CollectionError as e:
            print(f"Error: {e}", file=sys.stderr)
            raise typer.Exit(1)
    elif llm_input:
        if not has_provider:
            print(
                "Error: --llm-input requires ASSIST_LLM_PROVIDER to be set.",
                file=sys.stderr,
            )
            raise typer.Exit(1)
        values = collect_fields_llm(schema, overrides, model=model)
    else:
        values = collect_fields(schema, overrides)

    # Phase 2: Reasoning (optional — LLM only, skipped in deterministic mode).
    # Phase 3: Synthesis (always).
    if has_provider and not non_interactive:
        try:
            result = run_reasoning(schema, values, model=model)
            synthesis = result.content
        except PhaseError as e:
            print(f"Error: {e}", file=sys.stderr)
            raise typer.Exit(1)
    else:
        synthesis = synthesize_deterministic(schema, values)

    # Phase 4: Render.
    output = render_plain(schema, values, synthesis)
    print(output)

    # Save run state if requested.
    if save_run:
        provider = os.environ.get("ASSIST_LLM_PROVIDER", "")
        state = RunState(
            mode="brainstorm",
            values=values,
            provider=provider or None,
            model=model,
            final_output=output,
        )
        state.save(Path(save_run))


@app.command()
def replay(
    run_file: str,
) -> None:
    """Replay a saved run file. Produces identical output with zero LLM calls.

    The run file is a JSON file created by --save-run.
    Replay is fully deterministic and offline.
    """
    filepath = Path(run_file)
    if not filepath.is_file():
        print(f"Error: run file not found: {filepath}", file=sys.stderr)
        raise typer.Exit(1)
    try:
        state = RunState.load(filepath)
    except (ValueError, KeyError) as e:
        print(f"Error: invalid run file: {e}", file=sys.stderr)
        raise typer.Exit(1)

    print(state.final_output)


# ── helpers ──────────────────────────────────────────────────────────


def _load_schema_or_exit(name: str) -> Schema:
    """Load a named schema from the schemas directory."""
    filepath = SCHEMAS_DIR / f"{name}.yaml"
    if not filepath.exists():
        print(
            f"Error: schema '{name}' not found at {filepath}",
            file=sys.stderr,
        )
        raise typer.Exit(1)
    try:
        _, schema = load_schema(filepath)
    except SchemaError as e:
        print(f"Error: {e}", file=sys.stderr)
        raise typer.Exit(1)
    return schema


def _load_or_exit() -> dict:
    try:
        return load_all()
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        raise typer.Exit(1)


def _get_template_or_exit(templates: dict, name: str):
    if name not in templates:
        available = ", ".join(templates.keys()) or "(none)"
        print(
            f"Error: template '{name}' not found. Available: {available}",
            file=sys.stderr,
        )
        raise typer.Exit(1)
    return templates[name]
