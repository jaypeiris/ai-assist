# assist

A CLI tool for structured human thinking with optional LLM acceleration.

## Purpose

`assist` helps you think through problems using a structured pipeline:
schema-defined inputs, bounded reasoning, deterministic output.

It is not a chatbot. It is a thinking tool that happens to use LLMs
when you explicitly ask it to.

## Mental Model

Every run follows this pipeline:

```
Schema -> Collection -> Reasoning -> Rendering
```

1. **Schema**: YAML file defining what inputs are needed (fields, types, defaults).
2. **Collection**: Gather field values. Deterministic by default (prompts or `--set`). Optionally LLM-assisted (`--llm-input`).
3. **Reasoning**: Bounded interview loop with LLM. Max 5 turns. Produces a synthesis.
4. **Rendering**: Deterministic formatting. No LLM calls. Plain text or JSON.

## Guarantees

- **Deterministic by default.** No LLM calls happen unless you use flags that require them (`brainstorm` reasoning phase, `--llm-input`).
- **Bounded interactions.** The reasoning loop has a hard cap (default: 5 turns). Execution policies limit total requests per run.
- **Reproducible.** Use `--save-run file.json` to capture run state. Use `assist replay file.json` to reproduce output with zero LLM calls.
- **Non-interactive mode.** Use `-n` / `--non-interactive` for scripting. No stdin reads. All inputs from `--set` or defaults.
- **Fail fast.** Missing fields, missing provider, invalid schemas all produce clear errors and exit 1.

## Deterministic vs LLM Behavior

| Action | LLM calls | Deterministic |
|--------|-----------|---------------|
| `--set problem=X` | 0 | Yes |
| Field with default | 0 | Yes |
| Interactive prompt | 0 | Yes |
| `--llm-input` | 1 | No |
| Reasoning phase | 1-6 | No |
| Rendering | 0 | Yes |
| `replay` | 0 | Yes |

## Reproducibility

```bash
# Save a run
assist brainstorm --set problem="scaling APIs" --save-run run.json

# Replay it (zero LLM calls, identical output)
assist replay run.json
```

The run file captures: mode, schema values, provider, model, and final output.

## Usage

### Primary command: brainstorm

```bash
# Interactive (prompts for missing fields, LLM reasoning)
assist brainstorm

# Pre-fill fields
assist brainstorm --set problem="scaling APIs" --set audience="engineers"

# LLM-assisted field collection
assist brainstorm --llm-input --set problem="scaling APIs"

# Non-interactive (for scripts)
assist brainstorm -n --set problem="scaling APIs"

# Choose model
assist brainstorm --set problem="test" --model gpt-4o-mini

# Save run for replay
assist brainstorm --set problem="test" --save-run output.json
```

### Replay

```bash
assist replay output.json
```

### Other commands

```bash
assist --help              # All commands and guarantees
assist brainstorm --help   # Brainstorm flags and failure modes
assist doctor              # Validate setup
assist list                # List prompt templates
```

## Configuration

### Environment variables

| Variable | Purpose |
|----------|---------|
| `ASSIST_LLM_PROVIDER` | `openai` or `anthropic` |
| `OPENAI_API_KEY` | API key for OpenAI |
| `ANTHROPIC_API_KEY` | API key for Anthropic |
| `ASSIST_SCHEMAS_DIR` | Custom schemas directory (default: `schemas/`) |
| `ASSIST_CONFIG` | Path to config file |

### Config file (optional)

Searched in order: `$ASSIST_CONFIG`, `./assist.yaml`, `~/.config/assist/config.yaml`.

```yaml
provider: openai
model: gpt-4o-mini
max_requests: 10
max_tokens: 50000

modes:
  brainstorm:
    model: gpt-4o
    max_requests: 8

profiles:
  fast:
    model: gpt-4o-mini
    max_requests: 3
```

## Schemas

Schemas are YAML files in the `schemas/` directory. Each defines the inputs for a mode.

```yaml
name: brainstorm
fields:
  - name: problem
    prompt: "What problem are you brainstorming about?"
    required: true
  - name: audience
    prompt: "Who is the target audience?"
    required: true
    default: "general"
  - name: count
    prompt: "How many ideas to generate?"
    required: true
    default: "5"
```

## Exit codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Error (missing field, missing provider, invalid schema, LLM failure) |

Error messages go to stderr. Output goes to stdout.
