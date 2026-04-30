from collections.abc import Iterable

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger

from lighthouse.bus import InMemoryEventBus
from lighthouse.ingestion import BaseIngestor


class Runtime:
    """Wires ingestors to APScheduler and routes their events to the bus.

    Detectors are not registered here — they self-subscribe to the bus on
    construction. The caller owns their lifetime and must keep references
    so they aren't garbage-collected.
    """

    def __init__(self, bus: InMemoryEventBus, ingestors: Iterable[BaseIngestor]) -> None:
        self._bus = bus
        self._ingestors = list(ingestors)
        self._scheduler = AsyncIOScheduler()

    def start(self) -> None:
        for ingestor in self._ingestors:
            self._scheduler.add_job(
                self._run_ingestor,
                trigger=IntervalTrigger(seconds=ingestor.interval_seconds),
                args=[ingestor],
                id=ingestor.name,
            )
        self._scheduler.start()

    def stop(self) -> None:
        self._scheduler.shutdown(wait=False)

    async def _run_ingestor(self, ingestor: BaseIngestor) -> None:
        events = await ingestor.tick()
        for event in events:
            await self._bus.publish_event(event)
