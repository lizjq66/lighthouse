from collections.abc import Awaitable, Callable
from typing import TypeAlias

from lighthouse.schemas import Event, MarketJudgment

EventHandler: TypeAlias = Callable[[Event], Awaitable[None]]
JudgmentHandler: TypeAlias = Callable[[MarketJudgment], Awaitable[None]]


class InMemoryEventBus:
    """Async pub/sub for Events and MarketJudgments.

    Sequential delivery: handlers are awaited one at a time in registration
    order. A handler raising an exception aborts the publish — desired in
    1a.0 where exceptions surface plumbing bugs in tests; later phases will
    add error isolation if production use demands it.
    """

    def __init__(self) -> None:
        self._event_subscribers: list[EventHandler] = []
        self._judgment_subscribers: list[JudgmentHandler] = []

    def subscribe_event(self, handler: EventHandler) -> None:
        self._event_subscribers.append(handler)

    def subscribe_judgment(self, handler: JudgmentHandler) -> None:
        self._judgment_subscribers.append(handler)

    async def publish_event(self, event: Event) -> None:
        for handler in self._event_subscribers:
            await handler(event)

    async def publish_judgment(self, judgment: MarketJudgment) -> None:
        for handler in self._judgment_subscribers:
            await handler(judgment)
