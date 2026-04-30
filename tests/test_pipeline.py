import asyncio
import random
from datetime import datetime, timezone

from lighthouse.bus import InMemoryEventBus
from lighthouse.detection import DummyDetector
from lighthouse.enums import EventKind
from lighthouse.ingestion import FakePriceSource
from lighthouse.runtime import Runtime
from lighthouse.schemas import Event, MarketJudgment


def _make_event(symbols: list[str] | None = None) -> Event:
    return Event(
        kind=EventKind.PRICE,
        source="test:fake",
        observed_at=datetime.now(timezone.utc),
        summary="test event",
        symbols=symbols if symbols is not None else ["BTC"],
    )


# ---------- bus ----------


async def test_bus_event_delivered_to_subscribers() -> None:
    bus = InMemoryEventBus()
    received: list[Event] = []

    async def sink(e: Event) -> None:
        received.append(e)

    bus.subscribe_event(sink)
    event = _make_event()
    await bus.publish_event(event)
    assert received == [event]


async def test_bus_judgment_delivered_to_subscribers() -> None:
    bus = InMemoryEventBus()
    received: list[MarketJudgment] = []

    async def sink(j: MarketJudgment) -> None:
        received.append(j)

    bus.subscribe_judgment(sink)
    detector = DummyDetector(bus)

    await bus.publish_event(_make_event(symbols=["ETH"]))

    assert len(received) == 1
    assert received[0].symbols == ["ETH"]
    _ = detector


async def test_bus_event_no_subscribers_is_noop() -> None:
    bus = InMemoryEventBus()
    await bus.publish_event(_make_event())  # must not raise


# ---------- ingestor ----------


async def test_fake_price_source_emits_valid_events() -> None:
    source = FakePriceSource(symbol="btc", interval_seconds=1.0, rng=random.Random(7))
    events = await source.tick()
    assert len(events) == 1
    e = events[0]
    assert e.kind == EventKind.PRICE
    assert e.symbols == ["BTC"]
    assert "BTC" in e.summary
    assert e.raw["symbol"] == "BTC"


async def test_fake_price_source_advances_price_each_tick() -> None:
    source = FakePriceSource(
        symbol="BTC",
        starting_price=80_000.0,
        interval_seconds=1.0,
        rng=random.Random(42),
    )
    e1 = (await source.tick())[0]
    e2 = (await source.tick())[0]
    assert e1.raw["price"] != e2.raw["price"]


# ---------- detector ----------


async def test_dummy_detector_publishes_judgment_per_event() -> None:
    bus = InMemoryEventBus()
    judgments: list[MarketJudgment] = []

    async def sink(j: MarketJudgment) -> None:
        judgments.append(j)

    bus.subscribe_judgment(sink)
    detector = DummyDetector(bus)

    event = _make_event(symbols=["BTC"])
    await bus.publish_event(event)

    assert len(judgments) == 1
    j = judgments[0]
    assert j.symbols == ["BTC"]
    assert j.source_event_ids == [event.id]
    assert j.model_id == DummyDetector.MODEL_ID
    assert j.prompt_version == DummyDetector.PROMPT_VERSION
    _ = detector


# ---------- end-to-end ----------


async def test_runtime_end_to_end_pipeline() -> None:
    bus = InMemoryEventBus()
    events: list[Event] = []
    judgments: list[MarketJudgment] = []

    async def event_sink(e: Event) -> None:
        events.append(e)

    async def judgment_sink(j: MarketJudgment) -> None:
        judgments.append(j)

    bus.subscribe_event(event_sink)
    bus.subscribe_judgment(judgment_sink)

    source = FakePriceSource(symbol="BTC", interval_seconds=0.1, rng=random.Random(0))
    detector = DummyDetector(bus)
    runtime = Runtime(bus, [source])

    runtime.start()
    try:
        await asyncio.sleep(0.5)
    finally:
        runtime.stop()

    assert len(events) >= 2, f"expected ≥2 events in 0.5s, got {len(events)}"
    assert len(judgments) == len(events), "every event should yield exactly one judgment"
    for j in judgments:
        assert j.symbols == ["BTC"]
        assert j.model_id == DummyDetector.MODEL_ID
    _ = detector
