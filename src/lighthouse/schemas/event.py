from datetime import datetime, timezone
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from lighthouse.enums import EventKind


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Event(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    schema_version: str = "0.1"
    kind: EventKind
    source: str = Field(
        min_length=1,
        max_length=200,
        description="Origin descriptor, e.g. 'twitter:@username', 'coingecko:btc', 'etherscan:0xabc'.",
    )
    observed_at: datetime = Field(description="When the event actually happened upstream.")
    ingested_at: datetime = Field(default_factory=_utcnow)
    raw: dict = Field(
        default_factory=dict,
        description="Original payload, preserved for audit and replay.",
    )
    summary: str = Field(
        min_length=1,
        max_length=2000,
        description="LLM-consumable summary of the event.",
    )
    symbols: list[str] = Field(
        default_factory=list,
        description="Symbols derived deterministically at ingestion time, not by the LLM.",
    )
