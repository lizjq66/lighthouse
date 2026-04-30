from enum import StrEnum


class Direction(StrEnum):
    """Directional stance of a market judgment.

    LONG / SHORT express a directional view. WATCH is intentionally distinct
    from "no position": it means the engine is actively tracking the symbol
    but has not yet formed a directional opinion. Collapsing WATCH into "no
    judgment" would lose the signal that something is being followed.
    """

    LONG = "long"
    SHORT = "short"
    WATCH = "watch"


class Status(StrEnum):
    """Lifecycle status of a MarketJudgment.

    NEW           — created, not yet promoted to active monitoring.
    ACTIVE        — being monitored against its trigger / invalidation specs.
    STRENGTHENING — incoming evidence reinforces the thesis.
    WEAKENING     — incoming evidence partially undermines the thesis but
                    has not yet invalidated it.
    INVALIDATED   — terminal: invalidation condition fired or thesis broke.
    ARCHIVED      — terminal: judgment was retired without being invalidated
                    (e.g. valid_until elapsed, user archived it).

    INVALIDATED and ARCHIVED are terminal states. Downstream code may rely on
    the fact that a terminal-state judgment will not transition again.
    """

    NEW = "new"
    ACTIVE = "active"
    STRENGTHENING = "strengthening"
    WEAKENING = "weakening"
    INVALIDATED = "invalidated"
    ARCHIVED = "archived"


class UserAction(StrEnum):
    """User-driven actions over a judgment.

    The user is positioned as a chooser / authorizer, not a question-asker.
    These are the discrete decisions the user can take on a surfaced judgment.
    ESCALATE is reserved for "I want a deeper look at this" — distinct from
    PROMOTE, which is "I accept this as actionable".
    """

    PROMOTE = "promote"
    IGNORE = "ignore"
    WATCH = "watch"
    ARCHIVE = "archive"
    ESCALATE = "escalate"


class TriggerKind(StrEnum):
    """Categories of trigger / invalidation conditions.

    PRICE     — price-derived condition (level, change, vol regime).
    ONCHAIN   — on-chain metric (flows, balances, addresses).
    TIME      — time-based (deadline, schedule, decay window).
    EXTERNAL  — external feed (news, macro print, exchange event).
    COMPOSITE — AND/OR combination of other TriggerConditions, evaluated
                deterministically downstream.
    """

    PRICE = "price"
    ONCHAIN = "onchain"
    TIME = "time"
    EXTERNAL = "external"
    COMPOSITE = "composite"


class EventKind(StrEnum):
    """Categories of upstream events that feed judgment generation.

    Coarse on purpose: ingestion classifies into these buckets so that the
    LLM-side prompt template can branch on type without us having to enumerate
    every possible source.
    """

    SOCIAL = "social"
    PRICE = "price"
    ONCHAIN = "onchain"
    NEWS = "news"
    MACRO = "macro"
