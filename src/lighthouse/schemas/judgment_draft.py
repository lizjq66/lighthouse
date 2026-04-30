from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from lighthouse.enums import Direction
from lighthouse.schemas.judgment import Counter, TriggerCondition


class JudgmentDraft(BaseModel):
    """LLM-fillable subset of MarketJudgment.

    The detector composes a full MarketJudgment from this draft plus
    deterministic provenance (model_id, prompt_version), source event ids,
    and server-side timestamps. Keeping the LLM-facing surface narrow means
    the model cannot self-attest its own provenance — the calibration data
    stays trustworthy.
    """

    model_config = ConfigDict(extra="forbid")

    direction: Direction
    thesis: str = Field(min_length=20, max_length=2000)
    counter: Counter
    trigger: TriggerCondition
    invalidation: TriggerCondition
    valid_until: datetime
    symbols: list[str] = Field(min_length=1)

    @field_validator("symbols")
    @classmethod
    def _normalize_symbols(cls, v: list[str]) -> list[str]:
        return [s.strip().upper() for s in v]
