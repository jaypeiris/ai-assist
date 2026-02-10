# CLAUDE.md — Development Context for `assist`

## What This Project Is

A CLI tool for **structured human thinking** with optional LLM acceleration. It is not a chatbot. It guides users through a deterministic pipeline: define inputs via schema, collect values, synthesize output.

## Pipeline

Every run follows: **Schema -> Collection -> [Reasoning] -> Synthesis -> Rendering**

- **Schema**: YAML files in `schemas/` defining fields (name, prompt, kind, required, default, choices).
- **Collection**: Gather field values. Deterministic by default (prompts or `--set`). Optionally LLM-assisted (`--llm-input`). Non-interactive mode (`-n`) uses only `--set` and defaults.
- **Reasoning** (optional, LLM-only): Bounded LLM interview loop. Max 5 turns. LLM asks one question per turn. Skipped entirely when no provider is configured or in non-interactive mode.
- **Synthesis** (always): Produce final output. Deterministic mode uses `synthesize_deterministic()`. LLM mode uses the reasoning module's synthesis.
- **Rendering**: Pure deterministic formatting. No LLM calls. Plain text or JSON via renderer registry.

## Tech Stack

- Python 3.11+
- Typer (CLI framework)
- PyYAML (schema + config loading)
- Jinja2 (legacy template rendering)
- pytest (testing)
- No third-party LLM SDKs — raw `urllib.request` HTTP calls

## Project Structure

```
assist/
  core/                 # Pure types, zero I/O, stdlib only
    __init__.py         # Re-exports all public types
    enums.py            # FieldKind, CollectionStrategy, ReasoningPhase
    models.py           # Field, Schema, Mode, FieldValue, CollectedInput, ReasoningResult, RunContext
    contracts.py        # Protocols: Collector, Reasoner, OutputRenderer, ModeRegistry, LLMPort
    errors.py           # CoreError -> SchemaError, CollectionError, ValidationError, PhaseError
  schemas.py            # YAML schema loading + validation (uses core types)
  collect.py            # Field collection: deterministic, non-interactive, LLM-assisted
  reasoning.py          # Bounded LLM reasoning loop (optional enrichment, always LLM-backed)
  synthesis.py          # Deterministic synthesis: structured output from inputs alone
  output.py             # Renderer protocol, plain/JSON renderers, registry
  modes.py              # Mode registry + ModeRunner pipeline enforcement state machine
  provider.py           # Provider resolution (env -> CLI override), API key checks
  policy.py             # ExecutionPolicy (immutable limits) + ExecutionTracker (mutable counter)
  config.py             # YAML config loading, profiles, model resolution
  runstate.py           # RunState capture (JSON) + replay
  audit.py              # Append-only JSON-lines audit log with secret redaction
  llm.py                # Thin HTTP clients for OpenAI (Responses API) and Anthropic (Messages API)
  cli.py                # Typer CLI: brainstorm, replay, render, run, decide, doctor, list
  templates.py          # Legacy: Jinja2 template loading
  render.py             # Legacy: template rendering + slot resolution
  interview.py          # Legacy: interactive interview loop (pre-reasoning)
schemas/
  brainstorm.yaml       # Production schema: problem (required), audience (default), count (default)
tests/
  conftest.py           # Shared fixtures: tmp_templates, tmp_schemas
  test_*.py             # 18 test files, 284 tests total
```

## Key Architectural Patterns

### Dependency Injection via Function Parameters
All I/O boundaries are injected: `input_fn: Callable`, `out: TextIO`, `llm: Callable`. This makes everything testable without monkeypatching.

```python
def run_reasoning(schema, values, *, llm=call_llm, model=None, max_turns=5, input_fn=None, out=sys.stdout):
```

### Frozen Dataclasses for Domain Objects
`Field`, `Schema`, `Mode`, `RunContext`, `ExecutionPolicy`, `ResolvedProvider`, `Config`, `ModeConfig` are all `frozen=True`. Use tuples instead of lists for frozen compatibility.

### Protocol-Based Contracts
`typing.Protocol` for structural subtyping. No inheritance required. Contracts live in `core/contracts.py`.

### Domain Exceptions (Not SystemExit)
All errors are `CoreError` subclasses. The CLI layer catches domain exceptions and converts to `typer.Exit(1)`. The `llm.py` module raises `PhaseError`, never `SystemExit`.

### Module-Level Registries
- `output.py`: `_RENDERERS` dict with `get_renderer()`, `register_renderer()`
- `modes.py`: `_REGISTRY` dict with `register_mode()`, `get_mode()`, `clear_registry()`
- `policy.py`: `MODE_POLICIES` dict with `policy_for_mode()`

### Resolution Order
Config/model resolution: CLI flags > profile > mode config > global config > env vars > defaults.

## Testing Patterns

### CliRunner for CLI Tests
Tests use `typer.testing.CliRunner` with `SCHEMAS_DIR` patched via `monkeypatch` to point at `tmp_schemas` fixture.

**Critical caveat**: `input()` prompts do NOT appear in `CliRunner`'s `result.output`. To test prompting behavior, mock `collect_fields` with `wraps=` and inspect the values it collected, rather than checking output text.

### Mocking LLM Calls
`run_reasoning` is typically mocked in CLI tests to avoid real LLM calls:
```python
@mock.patch("assist.cli.run_reasoning")
def test_something(mock_reasoning, tmp_schemas, monkeypatch):
    mock_reasoning.return_value = ReasoningResult(phase=ReasoningPhase.REASON, content="test")
```

### Test Fixtures
- `tmp_schemas` (conftest.py): Creates a temp `schemas/` dir with `brainstorm.yaml`
- `tmp_templates` (conftest.py): Creates a temp `templates/` dir with alpha/beta/gamma templates
- Tests that touch the mode registry must call `clear_registry()` in teardown

### Running Tests
```bash
python -m pytest tests/ -v
```

## Important Implementation Details

### LLM Module (`llm.py`)
- Uses raw `urllib.request`, no SDKs
- OpenAI: Responses API (`/v1/responses`), parses `output[].content[].text`
- Anthropic: Messages API (`/v1/messages`), parses `content[].text`
- Default models: `gpt-4o` (OpenAI), `claude-sonnet-4-20250514` (Anthropic)
- Provider selected via `ASSIST_LLM_PROVIDER` env var

### Deterministic Synthesis (`synthesis.py`)
- `synthesize_deterministic(schema, values) -> str` — produces structured brainstorm artifact
- Includes: problem restatement, audience, brainstorm directions (count-controlled), next steps
- Never imports or calls LLM code. Pure stdlib.

### Reasoning Loop (`reasoning.py`)
- Optional enrichment phase — only called when LLM provider is configured
- Bounded by `MAX_TURNS = 5` (configurable via `max_turns` param)
- LLM receives structured context + instruction, asks ONE question per turn
- Stop conditions: max turns reached, empty user answer, LLM returns `FINAL:` prefix
- Final synthesis always happens (either from `FINAL:` or forced after loop)

### Schema Loading (`schemas.py`)
- `SCHEMAS_DIR` defaults to `schemas/` but overridable via `ASSIST_SCHEMAS_DIR` env var
- Validates: required keys, non-empty fields list, no duplicate names, valid FieldKind, CHOICE requires choices list
- YAML field `prompt` maps to `Field.description`

### Collection Modes (`collect.py`)
- `collect_fields()`: Interactive. Prompts for missing required fields.
- `collect_fields_noninteractive()`: No stdin. Uses `--set` and defaults only. Raises `CollectionError` if required fields missing.
- `collect_fields_llm()`: Single LLM call for missing fields, with deterministic fallback for anything the LLM missed. Exception catch: `(CoreError, OSError, ValueError, RuntimeError)`.

### ModeRunner (`modes.py`)
State machine enforcing: collect -> reason -> render ordering. Validates strategy is allowed, checks provider before LLM calls, validates required fields before marking collection complete.

### Config File (`config.py`)
Search order: `$ASSIST_CONFIG` > `./assist.yaml` > `~/.config/assist/config.yaml`. Supports per-mode settings and named profiles.

### RunState (`runstate.py`)
JSON serializable run state for replay. CLI flags: `--save-run FILE` to capture, `assist replay FILE` to reproduce with zero LLM calls.

### Audit Logging (`audit.py`)
Append-only JSON-lines. Redacts patterns matching OpenAI keys (`sk-...`), Anthropic keys (`sk-ant-...`), and Bearer tokens.

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `ASSIST_LLM_PROVIDER` | `openai` or `anthropic` |
| `OPENAI_API_KEY` | API key for OpenAI |
| `ANTHROPIC_API_KEY` | API key for Anthropic |
| `ASSIST_SCHEMAS_DIR` | Custom schemas directory (default: `schemas/`) |
| `ASSIST_CONFIG` | Explicit path to config file |

## CLI Commands

| Command | Purpose |
|---------|---------|
| `assist brainstorm` | Primary command. Schema -> collect -> reason -> render. |
| `assist replay FILE` | Replay a saved run (zero LLM calls). |
| `assist list` | List prompt templates. |
| `assist render NAME IDEA` | Render a template (no LLM). |
| `assist run NAME IDEA` | Render + send to LLM. |
| `assist decide NAME [IDEA]` | Interactive interview. |
| `assist doctor` | Validate setup. |

## Common Development Tasks

### Adding a New Mode
1. Create schema YAML in `schemas/`
2. Register in `modes.py` or create a new CLI command in `cli.py`
3. Optionally add a custom renderer in `output.py` via `register_renderer()`
4. Add execution policy in `policy.py` `MODE_POLICIES`

### Adding a New LLM Provider
1. Add HTTP client function in `llm.py` (follow `call_openai`/`call_anthropic` pattern)
2. Add provider name to `VALID_PROVIDERS` in `provider.py`
3. Add default model to `DEFAULT_MODELS` and key var to `API_KEY_VARS`
4. Add dispatch branch in `call_llm()`

### Adding a New Renderer
```python
from assist.output import register_renderer
register_renderer("markdown", my_markdown_renderer)
```
Renderer must match the `Renderer` protocol: `(Schema, dict[str, str], ReasoningResult) -> str`.
