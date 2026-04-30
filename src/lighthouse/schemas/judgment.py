from datetime import datetime, timezone
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from lighthouse.enums import Direction, Status, TriggerKind


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Counter(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    argument: str = Field(min_length=10, max_length=1000)
    strength: float = Field(ge=0.0, le=1.0)
    would_invalidate_if: str | None = Field(default=None, max_length=500)


class TriggerCondition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: TriggerKind
    description: str = Field(min_length=5, max_length=500)
    spec: dict = Field(
        default_factory=dict,
        description=(
            "Machine-readable condition, evaluated deterministically downstream. "
            'e.g. {"symbol": "BTC", "op": ">", "value": 80000}.'
        ),
    )


class StatusTransition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    from_status: Status
    to_status: Status
    at: datetime
    reason: str = Field(min_length=1, max_length=500)
    triggering_event_id: UUID | None = None


class MarketJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    id: UUID = Field(default_factory=uuid4)
    schema_version: str = "0.1"
    direction: Direction
    thesis: str = Field(min_length=20, max_length=2000)
    counter: Counter
    trigger: TriggerCondition
    invalidation: TriggerCondition
    created_at: datetime = Field(default_factory=_utcnow)
    valid_from: datetime = Field(default_factory=_utcnow)
    valid_until: datetime
    symbols: list[str] = Field(min_length=1)
    status: Status = Status.NEW
    status_history: list[StatusTransition] = Field(default_factory=list)
    source_event_ids: list[UUID] = Field(default_factory=list)
    model_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)

    @field_validator("symbols")
    @classmethod
    def _normalize_symbols(cls, v: list[str]) -> list[str]:
        return [s.strip().upper() for s in v]

    @model_validator(mode="after")
    def _check_validity_window(self) -> "MarketJudgment":
        if self.valid_until <= self.valid_from:
            raise ValueError("valid_until must be strictly greater than valid_from")
        return self
