import random
from abc import ABC, abstractmethod
from datetime import datetime, timezone

from lighthouse.enums import EventKind
from lighthouse.schemas import Event


class BaseIngestor(ABC):
    """Abstract base for any source that produces Events on a schedule.

    Subclasses implement tick() — a single fetch / batch / synthesis cycle.
    Runtime is responsible for invoking tick() at the configured interval
    and publishing the returned events. Ingestors do not touch the bus
    directly, which keeps them unit-testable in isolation.
    """

    def __init__(self, name: str, interval_seconds: float) -> None:
        self.name = name
        self.interval_seconds = interval_seconds

    @abstractmethod
    async def tick(self) -> list[Event]: ...


class FakePriceSource(BaseIngestor):
    """Synthetic price ingestor for plumbing validation.

    Each tick advances a random walk and emits a single PRICE event. No
    network calls. Replaced in 1b by a real exchange-backed ingestor.
    """

    def __init__(
        self,
        symbol: str = "BTC",
        starting_price: float = 80_000.0,
        interval_seconds: float = 1.0,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(
            name=f"fake_price:{symbol.upper()}",
            interval_seconds=interval_seconds,
        )
        self.symbol = symbol.upper()
        self._price = starting_price
        self._rng = rng or random.Random()

    async def tick(self) -> list[Event]:
        delta = self._rng.uniform(-0.005, 0.005)
        self._price *= 1 + delta
        observed_at = datetime.now(timezone.utc)
        return [
            Event(
                kind=EventKind.PRICE,
                source=f"fake:{self.symbol.lower()}",
                observed_at=observed_at,
                summary=f"{self.symbol} synthetic price tick: ${self._price:,.2f}",
                symbols=[self.symbol],
                raw={"symbol": self.symbol, "price": self._price},
            )
        ]
