# Lighthouse

24/7 market judgment engine — a persistent-object alternative to one-shot research copilots.

## Phase 0 status

This repository is currently at **Phase 0**: schema only. No ingestion, no LLM calls,
no storage, no deployment. The goal of Phase 0 is to nail down the core Pydantic
types so that downstream phases (event ingestion, judgment generation, state machine,
trigger monitoring, REST/MCP surfaces) all build on a single fixed contract.

## Local development

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
pytest
```

If `uv` is not available, the equivalent with stock tooling:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Architecture (target)

Lighthouse is a **standalone service**, not an agent runtime. It runs 24/7 with
APScheduler driving event ingestion and judgment lifecycle ticks, exposes its
state via a REST API, and additionally publishes an MCP server so downstream
agents and dashboards can consume judgments as first-class objects.

LLM calls are confined to the judgment generation step. Every other component —
storage, status machine, trigger monitoring, scheduling — is deterministic
Python, so calibration data stays comparable across model and prompt versions.

## Design principles (enforced by the schema)

1. **Judgments are objects, not summaries.** Every judgment carries an ID, a
   schema version, a lifecycle, and a status history.
2. **Counter (opposing view) is mandatory.** Schema-level guard against
   confirmation bias: if the model cannot articulate a credible counter, the
   judgment should not be persisted.
3. **Trigger and invalidation conditions are both required**, and both carry a
   machine-readable `spec` dict so downstream monitors can evaluate them
   without re-reading prose.
4. **Provenance is required** (`model_id` + `prompt_version`). Without these
   two fields, judgment data cannot be compared across time, and calibration
   becomes meaningless.
5. **LLM only at generation time.** Storage, state transitions, and trigger
   evaluation are all deterministic Python — the only way to keep calibration
   data comparable across runs.
