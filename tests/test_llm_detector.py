import logging
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock

import pytest

from lighthouse.bus import InMemoryEventBus
from lighthouse.detection import LLMDetector
from lighthouse.enums import EventKind
from lighthouse.llm_client import AnthropicJudgmentClient
from lighthouse.prompts.registry import PromptRegistry
from lighthouse.schemas import Event, MarketJudgment


def _make_event() -> Event:
    return Event(
        kind=EventKind.PRICE,
        source="test:fake",
        observed_at=datetime.now(timezone.utc),
        summary="BTC printed a new 30-day high at 79,400.",
        symbols=["BTC"],
    )


def _valid_draft_input() -> dict[str, Any]:
    return {
        "direction": "long",
        "thesis": "BTC will rally on continued ETF inflows over the coming week.",
        "counter": {
            "argument": "ETF inflow momentum is fading and macro liquidity is tightening.",
            "strength": 0.4,
        },
        "trigger": {
            "kind": "price",
            "description": "BTC closes above 80000.",
            "spec": {"symbol": "BTC", "op": ">", "value": 80000},
        },
        "invalidation": {
            "kind": "price",
            "description": "BTC closes below 70000.",
            "spec": {"symbol": "BTC", "op": "<", "value": 70000},
        },
        "valid_until": (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(),
        "symbols": ["BTC"],
    }


class _Block:
    def __init__(self, type: str, **kwargs: Any) -> None:
        self.type = type
        for k, v in kwargs.items():
            setattr(self, k, v)


class _Message:
    def __init__(self, content: list[_Block]) -> None:
        self.content = content


@pytest.fixture
def registry() -> PromptRegistry:
    return PromptRegistry.with_defaults()


def _client_returning(
    registry: PromptRegistry,
    response: _Message,
    model_id: str = "claude-fake",
) -> AnthropicJudgmentClient:
    fake_sdk = AsyncMock()
    fake_sdk.messages.create = AsyncMock(return_value=response)
    return AnthropicJudgmentClient(fake_sdk, model_id, registry)


async def test_llm_detector_publishes_judgment_on_valid_draft(
    registry: PromptRegistry,
) -> None:
    bus = InMemoryEventBus()
    judgments: list[MarketJudgment] = []

    async def sink(j: MarketJudgment) -> None:
        judgments.append(j)

    bus.subscribe_judgment(sink)
    client = _client_returning(
        registry,
        _Message([_Block("tool_use", name="emit_judgment", input=_valid_draft_input())]),
    )
    detector = LLMDetector(bus, client, "judgment_gen_v0.1")

    event = _make_event()
    await bus.publish_event(event)

    assert len(judgments) == 1
    j = judgments[0]
    assert j.symbols == ["BTC"]
    assert j.source_event_ids == [event.id]
    _ = detector


async def test_llm_detector_stamps_provenance_from_client_not_from_llm(
    registry: PromptRegistry,
) -> None:
    """The LLM cannot self-attest model_id or prompt_version.

    Even if the model returns a draft input that includes those fields
    (they aren't in the schema, so they'd fail validation), the composed
    judgment must carry the values from the configured client and the
    detector's prompt_version.
    """
    bus = InMemoryEventBus()
    judgments: list[MarketJudgment] = []

    async def sink(j: MarketJudgment) -> None:
        judgments.append(j)

    bus.subscribe_judgment(sink)
    client = _client_returning(
        registry,
        _Message([_Block("tool_use", name="emit_judgment", input=_valid_draft_input())]),
        model_id="claude-haiku-4-5-20251001",
    )
    detector = LLMDetector(bus, client, "judgment_gen_v0.1")

    await bus.publish_event(_make_event())

    assert len(judgments) == 1
    assert judgments[0].model_id == "claude-haiku-4-5-20251001"
    assert judgments[0].prompt_version == "judgment_gen_v0.1"
    _ = detector


async def test_llm_detector_drops_on_schema_error_and_logs(
    registry: PromptRegistry,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bus = InMemoryEventBus()
    judgments: list[MarketJudgment] = []

    async def sink(j: MarketJudgment) -> None:
        judgments.append(j)

    bus.subscribe_judgment(sink)

    bad = _valid_draft_input()
    bad["counter"]["strength"] = 1.5
    client = _client_returning(
        registry, _Message([_Block("tool_use", name="emit_judgment", input=bad)])
    )
    detector = LLMDetector(bus, client, "judgment_gen_v0.1")

    event = _make_event()
    with caplog.at_level(logging.WARNING, logger="lighthouse.detection"):
        await bus.publish_event(event)

    assert judgments == []
    schema_logs = [r for r in caplog.records if r.message == "lighthouse.judgment.schema_error"]
    assert len(schema_logs) == 1
    rec = schema_logs[0]
    assert rec.event_id == str(event.id)  # type: ignore[attr-defined]
    assert rec.model_id == "claude-fake"  # type: ignore[attr-defined]
    assert rec.prompt_version == "judgment_gen_v0.1"  # type: ignore[attr-defined]
    assert rec.raw_output["counter"]["strength"] == 1.5  # type: ignore[attr-defined]
    _ = detector


async def test_llm_detector_drops_on_refusal_and_logs(
    registry: PromptRegistry,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bus = InMemoryEventBus()
    judgments: list[MarketJudgment] = []

    async def sink(j: MarketJudgment) -> None:
        judgments.append(j)

    bus.subscribe_judgment(sink)
    client = _client_returning(
        registry, _Message([_Block("text", text="cannot produce a counter")])
    )
    detector = LLMDetector(bus, client, "judgment_gen_v0.1")

    with caplog.at_level(logging.INFO, logger="lighthouse.detection"):
        await bus.publish_event(_make_event())

    assert judgments == []
    refusal_logs = [r for r in caplog.records if r.message == "lighthouse.judgment.refusal"]
    assert len(refusal_logs) == 1
    _ = detector


async def test_llm_detector_drops_on_composition_error(
    registry: PromptRegistry,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Draft passes JudgmentDraft schema but valid_until is in the past.

    Composition into MarketJudgment runs `valid_until > valid_from(now)`
    which fails. The detector should log and drop, not raise.
    """
    bus = InMemoryEventBus()
    judgments: list[MarketJudgment] = []

    async def sink(j: MarketJudgment) -> None:
        judgments.append(j)

    bus.subscribe_judgment(sink)

    raw = _valid_draft_input()
    raw["valid_until"] = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    client = _client_returning(
        registry, _Message([_Block("tool_use", name="emit_judgment", input=raw)])
    )
    detector = LLMDetector(bus, client, "judgment_gen_v0.1")

    with caplog.at_level(logging.WARNING, logger="lighthouse.detection"):
        await bus.publish_event(_make_event())

    assert judgments == []
    comp_logs = [
        r for r in caplog.records if r.message == "lighthouse.judgment.composition_error"
    ]
    assert len(comp_logs) == 1
    _ = detector


def test_llm_detector_unknown_prompt_version_fails_at_construction(
    registry: PromptRegistry,
) -> None:
    bus = InMemoryEventBus()
    client = _client_returning(registry, _Message([]))
    with pytest.raises(KeyError):
        LLMDetector(bus, client, "nope_v0")


# ---------- detect_with_provenance() boundary ----------


async def test_detect_with_provenance_returns_full_marketjudgment(
    registry: PromptRegistry,
) -> None:
    """The method must return a fully-composed MarketJudgment, not a JudgmentDraft.

    JudgmentDraft is an internal type. The detector composes provenance and
    timestamps in deterministic Python before returning.
    """
    bus = InMemoryEventBus()
    client = _client_returning(
        registry,
        _Message([_Block("tool_use", name="emit_judgment", input=_valid_draft_input())]),
    )
    detector = LLMDetector(bus, client, "judgment_gen_v0.1")

    event = _make_event()
    result = await detector.detect_with_provenance(event)

    assert isinstance(result, MarketJudgment)
    assert result.model_id == "claude-fake"
    assert result.prompt_version == "judgment_gen_v0.1"
    assert result.source_event_ids == [event.id]
    assert result.created_at is not None


async def test_detect_with_provenance_returns_none_on_schema_error(
    registry: PromptRegistry,
) -> None:
    bus = InMemoryEventBus()
    bad = _valid_draft_input()
    bad["counter"]["strength"] = 1.5
    client = _client_returning(
        registry, _Message([_Block("tool_use", name="emit_judgment", input=bad)])
    )
    detector = LLMDetector(bus, client, "judgment_gen_v0.1")

    result = await detector.detect_with_provenance(_make_event())
    assert result is None


# ---------- min_counter_strength gate ----------


async def test_default_min_counter_strength_does_not_drop(registry: PromptRegistry) -> None:
    """Default 0.0 must not drop any draft, regardless of counter strength."""
    bus = InMemoryEventBus()
    raw = _valid_draft_input()
    raw["counter"]["strength"] = 0.0  # absolute floor
    client = _client_returning(
        registry, _Message([_Block("tool_use", name="emit_judgment", input=raw)])
    )
    detector = LLMDetector(bus, client, "judgment_gen_v0.1")  # default min=0.0

    result = await detector.detect_with_provenance(_make_event())
    assert result is not None


async def test_low_counter_strength_is_dropped_and_logged(
    registry: PromptRegistry,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bus = InMemoryEventBus()
    raw = _valid_draft_input()
    raw["counter"]["strength"] = 0.2
    client = _client_returning(
        registry, _Message([_Block("tool_use", name="emit_judgment", input=raw)])
    )
    detector = LLMDetector(
        bus, client, "judgment_gen_v0.1", min_counter_strength=0.5
    )

    event = _make_event()
    with caplog.at_level(logging.INFO, logger="lighthouse.detection"):
        result = await detector.detect_with_provenance(event)

    assert result is None
    drop_logs = [
        r for r in caplog.records if r.message == "lighthouse.judgment.low_counter_strength"
    ]
    assert len(drop_logs) == 1
    rec = drop_logs[0]
    assert rec.event_id == str(event.id)  # type: ignore[attr-defined]
    assert rec.counter_strength == 0.2  # type: ignore[attr-defined]
    assert rec.threshold == 0.5  # type: ignore[attr-defined]


async def test_at_threshold_strength_is_kept(registry: PromptRegistry) -> None:
    """Boundary: strength == threshold passes (we use strict <)."""
    bus = InMemoryEventBus()
    raw = _valid_draft_input()
    raw["counter"]["strength"] = 0.5
    client = _client_returning(
        registry, _Message([_Block("tool_use", name="emit_judgment", input=raw)])
    )
    detector = LLMDetector(
        bus, client, "judgment_gen_v0.1", min_counter_strength=0.5
    )

    result = await detector.detect_with_provenance(_make_event())
    assert result is not None


async def test_low_strength_drop_does_not_publish_to_bus(
    registry: PromptRegistry,
) -> None:
    """The on_event path (bus subscription) must also honor the strength gate."""
    bus = InMemoryEventBus()
    judgments: list[MarketJudgment] = []

    async def sink(j: MarketJudgment) -> None:
        judgments.append(j)

    bus.subscribe_judgment(sink)

    raw = _valid_draft_input()
    raw["counter"]["strength"] = 0.1
    client = _client_returning(
        registry, _Message([_Block("tool_use", name="emit_judgment", input=raw)])
    )
    detector = LLMDetector(
        bus, client, "judgment_gen_v0.1", min_counter_strength=0.5
    )

    await bus.publish_event(_make_event())

    assert judgments == []
    _ = detector
