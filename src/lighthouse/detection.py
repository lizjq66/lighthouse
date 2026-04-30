import logging
from datetime import datetime, timedelta, timezone

from pydantic import ValidationError

from lighthouse.bus import InMemoryEventBus
from lighthouse.enums import Direction, TriggerKind
from lighthouse.llm_client import (
    AnthropicJudgmentClient,
    JudgmentRefusal,
    JudgmentSchemaError,
)
from lighthouse.schemas import (
    Counter,
    Event,
    JudgmentDraft,
    MarketJudgment,
    TriggerCondition,
)

logger = logging.getLogger(__name__)


class DummyDetector:
    """Hardcoded detector for 1a.0 plumbing validation.

    Subscribes to events on construction and emits a fixed-template
    MarketJudgment for every event received. No reasoning is performed —
    the only thing this validates is that the bus / scheduler / schema
    layers compose correctly. Replaced in 1a.1 by an LLM-backed detector
    using the same pub/sub contract.
    """

    MODEL_ID = "dummy-detector"
    PROMPT_VERSION = "1a.0"

    def __init__(self, bus: InMemoryEventBus) -> None:
        self._bus = bus
        bus.subscribe_event(self._on_event)

    async def _on_event(self, event: Event) -> None:
        judgment = self._build_judgment(event)
        await self._bus.publish_judgment(judgment)

    def _build_judgment(self, event: Event) -> MarketJudgment:
        symbols = event.symbols if event.symbols else ["BTC"]
        now = datetime.now(timezone.utc)
        return MarketJudgment(
            direction=Direction.WATCH,
            thesis=(
                f"Placeholder thesis for {symbols[0]}: detector is in 1a.0 "
                "dummy mode and emits a fixed-template judgment for every "
                "incoming event. Replaced by LLM-backed generation in 1a.1."
            ),
            counter=Counter(
                argument="Dummy counter — no real reasoning was performed at this stage.",
                strength=0.5,
            ),
            trigger=TriggerCondition(
                kind=TriggerKind.PRICE,
                description="Placeholder trigger — not evaluated downstream.",
                spec={},
            ),
            invalidation=TriggerCondition(
                kind=TriggerKind.PRICE,
                description="Placeholder invalidation — not evaluated downstream.",
                spec={},
            ),
            valid_until=now + timedelta(hours=1),
            symbols=symbols,
            source_event_ids=[event.id],
            model_id=self.MODEL_ID,
            prompt_version=self.PROMPT_VERSION,
        )


class LLMDetector:
    """Generates MarketJudgments by calling Anthropic with a versioned prompt.

    Provenance discipline:
    - id, created_at, valid_from set server-side at composition time
    - source_event_ids derived from the incoming event
    - model_id taken from the configured client (= the model the SDK
      actually called), never something the LLM self-reports
    - prompt_version passed at construction and validated against the
      registry, never hardcoded inside the detector

    Failure handling: schema errors and refusals are logged as structured
    calibration data and dropped. We do not retry (same input → same error)
    and we do not escalate (would crash the pipeline). The log itself is
    Phase-2-relevant data: the rate of schema/refusal events is part of
    calibration eval.
    """

    def __init__(
        self,
        bus: InMemoryEventBus,
        client: AnthropicJudgmentClient,
        prompt_version: str,
        min_counter_strength: float = 0.0,
    ) -> None:
        # Fail fast if prompt_version is not registered — cheaper than
        # discovering it on the first event.
        client.registry.get(prompt_version)

        self._bus = bus
        self._client = client
        self._prompt_version = prompt_version
        self._min_counter_strength = min_counter_strength
        bus.subscribe_event(self._on_event)

    async def _on_event(self, event: Event) -> None:
        judgment = await self.detect_with_provenance(event)
        if judgment is not None:
            await self._bus.publish_judgment(judgment)

    async def detect_with_provenance(self, event: Event) -> MarketJudgment | None:
        """Generate a fully-composed MarketJudgment, or None if the event was dropped.

        Returns a complete MarketJudgment (with model_id, prompt_version,
        source_event_ids, created_at populated) — never a JudgmentDraft.
        JudgmentDraft is an internal LLM-output type and must not leak past
        this method's return boundary; the bus contract is MarketJudgment-only.

        Returns None when the event is dropped: schema error, model refusal,
        composition error, or the draft fails a policy gate (e.g. counter
        strength below threshold). Each drop emits a structured log record
        carrying event_id + model_id + prompt_version, which is the
        calibration signal Phase 2 will mine.
        """
        try:
            draft = await self._client.generate_draft(event, self._prompt_version)
        except JudgmentSchemaError as e:
            logger.warning(
                "lighthouse.judgment.schema_error",
                extra={
                    "event_id": str(event.id),
                    "model_id": self._client.model_id,
                    "prompt_version": self._prompt_version,
                    "raw_output": e.raw,
                    "error": str(e),
                },
            )
            return None
        except JudgmentRefusal as e:
            logger.info(
                "lighthouse.judgment.refusal",
                extra={
                    "event_id": str(event.id),
                    "model_id": self._client.model_id,
                    "prompt_version": self._prompt_version,
                    "error": str(e),
                },
            )
            return None

        if draft.counter.strength < self._min_counter_strength:
            logger.info(
                "lighthouse.judgment.low_counter_strength",
                extra={
                    "event_id": str(event.id),
                    "model_id": self._client.model_id,
                    "prompt_version": self._prompt_version,
                    "counter_strength": draft.counter.strength,
                    "threshold": self._min_counter_strength,
                },
            )
            return None

        try:
            return self._compose(event, draft)
        except ValidationError as e:
            logger.warning(
                "lighthouse.judgment.composition_error",
                extra={
                    "event_id": str(event.id),
                    "model_id": self._client.model_id,
                    "prompt_version": self._prompt_version,
                    "draft": draft.model_dump(mode="json"),
                    "error": str(e),
                },
            )
            return None

    def _compose(self, event: Event, draft: JudgmentDraft) -> MarketJudgment:
        now = datetime.now(timezone.utc)
        return MarketJudgment(
            direction=draft.direction,
            thesis=draft.thesis,
            counter=draft.counter,
            trigger=draft.trigger,
            invalidation=draft.invalidation,
            valid_from=now,
            valid_until=draft.valid_until,
            symbols=draft.symbols,
            source_event_ids=[event.id],
            model_id=self._client.model_id,
            prompt_version=self._prompt_version,
        )
