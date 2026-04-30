"""Live-fire test against the real Anthropic API.

Skipped by default (see pyproject.toml: addopts = "-m 'not live'").

Run with:
    pytest -m live

Requires ANTHROPIC_API_KEY in env. Uses Haiku to keep cost minimal.
"""

import os
from datetime import datetime, timezone

import pytest

from lighthouse.bus import InMemoryEventBus
from lighthouse.detection import LLMDetector
from lighthouse.enums import EventKind
from lighthouse.llm_client import AnthropicJudgmentClient
from lighthouse.prompts.registry import PromptRegistry
from lighthouse.schemas import Event, MarketJudgment

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"),
        reason="ANTHROPIC_API_KEY not set",
    ),
]

LIVE_MODEL_ID = "claude-haiku-4-5-20251001"
LIVE_PROMPT_VERSION = "judgment_gen_v0.1"


async def test_real_anthropic_produces_schema_valid_judgment() -> None:
    from anthropic import AsyncAnthropic

    bus = InMemoryEventBus()
    judgments: list[MarketJudgment] = []

    async def sink(j: MarketJudgment) -> None:
        judgments.append(j)

    bus.subscribe_judgment(sink)

    sdk = AsyncAnthropic()
    registry = PromptRegistry.with_defaults()
    client = AnthropicJudgmentClient(sdk, LIVE_MODEL_ID, registry)
    detector = LLMDetector(bus, client, LIVE_PROMPT_VERSION)

    event = Event(
        kind=EventKind.PRICE,
        source="live-test:btc",
        observed_at=datetime.now(timezone.utc),
        summary=(
            "BTC printed a new 30-day high at 79,400 on rising US spot ETF "
            "inflows; daily volume is 1.4x the 30-day average."
        ),
        symbols=["BTC"],
    )
    await bus.publish_event(event)

    assert len(judgments) == 1, "live LLM should emit one schema-valid judgment"
    j = judgments[0]
    print("\n--- live LLM judgment ---")
    print(j.model_dump_json(indent=2))
    print("--- end ---\n")
    assert j.symbols == ["BTC"]
    assert j.source_event_ids == [event.id]
    assert j.model_id == LIVE_MODEL_ID
    assert j.prompt_version == LIVE_PROMPT_VERSION
    assert j.counter.strength >= 0.0 and j.counter.strength <= 1.0
    assert len(j.thesis) >= 20
    _ = detector
