from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from pydantic import ValidationError

from lighthouse.enums import Direction, EventKind, TriggerKind
from lighthouse.schemas import Counter, Event, MarketJudgment, TriggerCondition


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _make_judgment(**overrides: Any) -> MarketJudgment:
    base: dict[str, Any] = {
        "direction": Direction.LONG,
        "thesis": "BTC will rally on continued ETF inflows over the next week.",
        "counter": Counter(
            argument="ETF inflow momentum is fading and macro liquidity is tightening.",
            strength=0.4,
            would_invalidate_if="Net ETF outflows for 3 consecutive days.",
        ),
        "trigger": TriggerCondition(
            kind=TriggerKind.PRICE,
            description="BTC closes above 80000 on daily candle.",
            spec={"symbol": "BTC", "op": ">", "value": 80000},
        ),
        "invalidation": TriggerCondition(
            kind=TriggerKind.PRICE,
            description="BTC closes below 70000 on daily candle.",
            spec={"symbol": "BTC", "op": "<", "value": 70000},
        ),
        "valid_until": _now() + timedelta(days=7),
        "symbols": ["BTC"],
        "model_id": "claude-opus-4-7",
        "prompt_version": "judgment.v1",
    }
    base.update(overrides)
    return MarketJudgment(**base)


def _make_event(**overrides: Any) -> Event:
    base: dict[str, Any] = {
        "kind": EventKind.PRICE,
        "source": "coingecko:btc",
        "observed_at": _now(),
        "summary": "BTC printed a new 30-day high at 79,400.",
    }
    base.update(overrides)
    return Event(**base)


# ---------- happy paths ----------


def test_minimal_judgment_constructs() -> None:
    j = _make_judgment()
    assert j.direction == Direction.LONG
    assert j.symbols == ["BTC"]
    assert j.model_id == "claude-opus-4-7"


def test_minimal_event_constructs() -> None:
    e = _make_event()
    assert e.kind == EventKind.PRICE
    assert e.source == "coingecko:btc"


# ---------- required-field failures ----------


def test_missing_counter_raises() -> None:
    with pytest.raises(ValidationError):
        _make_judgment(counter=None)


def test_missing_trigger_raises() -> None:
    with pytest.raises(ValidationError):
        _make_judgment(trigger=None)


def test_missing_invalidation_raises() -> None:
    with pytest.raises(ValidationError):
        _make_judgment(invalidation=None)


def test_empty_symbols_raises() -> None:
    with pytest.raises(ValidationError):
        _make_judgment(symbols=[])


def test_empty_model_id_raises() -> None:
    with pytest.raises(ValidationError):
        _make_judgment(model_id="")


def test_empty_prompt_version_raises() -> None:
    with pytest.raises(ValidationError):
        _make_judgment(prompt_version="")


# ---------- temporal constraints ----------


def test_valid_until_not_after_valid_from_raises() -> None:
    now = _now()
    with pytest.raises(ValidationError) as exc:
        _make_judgment(valid_from=now, valid_until=now)
    assert "valid_until" in str(exc.value)


# ---------- content constraints ----------


def test_thesis_too_short_raises() -> None:
    with pytest.raises(ValidationError):
        _make_judgment(thesis="too short")


def test_counter_strength_above_one_raises() -> None:
    with pytest.raises(ValidationError):
        Counter(argument="A perfectly fine counter argument here.", strength=1.5)


# ---------- normalization ----------


def test_symbols_are_uppercased_and_stripped() -> None:
    j = _make_judgment(symbols=["eth", " btc ", "sol"])
    assert j.symbols == ["ETH", "BTC", "SOL"]


# ---------- extra-fields rejection ----------


def test_judgment_extra_field_raises() -> None:
    with pytest.raises(ValidationError):
        _make_judgment(unexpected_field="nope")


def test_counter_extra_field_raises() -> None:
    with pytest.raises(ValidationError):
        Counter(
            argument="A perfectly fine counter argument here.",
            strength=0.5,
            unexpected_field="nope",
        )
