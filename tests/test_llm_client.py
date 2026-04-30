from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock

import pytest

from lighthouse.enums import Direction, EventKind, TriggerKind
from lighthouse.llm_client import (
    AnthropicJudgmentClient,
    JudgmentRefusal,
    JudgmentSchemaError,
)
from lighthouse.prompts.registry import PromptRegistry
from lighthouse.schemas import Event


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


def _client_with_response(registry: PromptRegistry, response: _Message) -> AnthropicJudgmentClient:
    fake_sdk = AsyncMock()
    fake_sdk.messages.create = AsyncMock(return_value=response)
    return AnthropicJudgmentClient(fake_sdk, "claude-fake", registry)


async def test_client_parses_valid_tool_use(registry: PromptRegistry) -> None:
    client = _client_with_response(
        registry,
        _Message([_Block("tool_use", name="emit_judgment", input=_valid_draft_input())]),
    )
    draft = await client.generate_draft(_make_event(), "judgment_gen_v0.1")
    assert draft.direction == Direction.LONG
    assert draft.symbols == ["BTC"]
    assert draft.trigger.kind == TriggerKind.PRICE


async def test_client_normalizes_symbols_in_draft(registry: PromptRegistry) -> None:
    raw = _valid_draft_input()
    raw["symbols"] = ["eth", " btc "]
    client = _client_with_response(
        registry, _Message([_Block("tool_use", name="emit_judgment", input=raw)])
    )
    draft = await client.generate_draft(_make_event(), "judgment_gen_v0.1")
    assert draft.symbols == ["ETH", "BTC"]


async def test_client_raises_schema_error_on_out_of_range_strength(
    registry: PromptRegistry,
) -> None:
    bad = _valid_draft_input()
    bad["counter"]["strength"] = 1.5
    client = _client_with_response(
        registry, _Message([_Block("tool_use", name="emit_judgment", input=bad)])
    )
    with pytest.raises(JudgmentSchemaError) as exc:
        await client.generate_draft(_make_event(), "judgment_gen_v0.1")
    assert exc.value.raw is not None
    assert exc.value.raw["counter"]["strength"] == 1.5


async def test_client_raises_schema_error_on_missing_counter(registry: PromptRegistry) -> None:
    bad = _valid_draft_input()
    del bad["counter"]
    client = _client_with_response(
        registry, _Message([_Block("tool_use", name="emit_judgment", input=bad)])
    )
    with pytest.raises(JudgmentSchemaError):
        await client.generate_draft(_make_event(), "judgment_gen_v0.1")


async def test_client_raises_refusal_when_no_tool_call(registry: PromptRegistry) -> None:
    client = _client_with_response(
        registry,
        _Message([_Block("text", text="I cannot articulate a credible counter.")]),
    )
    with pytest.raises(JudgmentRefusal):
        await client.generate_draft(_make_event(), "judgment_gen_v0.1")


async def test_client_unknown_prompt_version_raises_keyerror(registry: PromptRegistry) -> None:
    client = _client_with_response(registry, _Message([]))
    with pytest.raises(KeyError):
        await client.generate_draft(_make_event(), "nope_v0")


async def test_client_passes_forced_tool_choice_to_sdk(registry: PromptRegistry) -> None:
    fake_sdk = AsyncMock()
    fake_sdk.messages.create = AsyncMock(
        return_value=_Message(
            [_Block("tool_use", name="emit_judgment", input=_valid_draft_input())]
        )
    )
    client = AnthropicJudgmentClient(fake_sdk, "claude-fake", registry)
    await client.generate_draft(_make_event(), "judgment_gen_v0.1")

    call_kwargs = fake_sdk.messages.create.await_args.kwargs
    assert call_kwargs["model"] == "claude-fake"
    assert call_kwargs["tool_choice"] == {"type": "tool", "name": "emit_judgment"}
    assert call_kwargs["tools"][0]["name"] == "emit_judgment"
    assert call_kwargs["tools"][0]["input_schema"]["type"] == "object"
