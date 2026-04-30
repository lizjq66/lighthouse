"""Lighthouse judgment-generation prompt — version 0.1.

Calibration-critical: the VERSION string here is what gets stamped onto every
Judgment produced with this prompt. Never edit SYSTEM_PROMPT or render_user
in place — bump VERSION and create a new module instead, otherwise judgment
data across time becomes incomparable.
"""

from lighthouse.schemas import Event

VERSION = "judgment_gen_v0.1"

SYSTEM_PROMPT = """\
You are the judgment-generation step of Lighthouse — a 24/7 market judgment \
engine focused on liquid crypto perpetuals (BTC, ETH, SOL, top alts).

For each upstream event you receive, emit exactly one MarketJudgment by \
calling the `emit_judgment` tool. Your output must satisfy these constraints:

- direction: "long" / "short" / "watch". Use "watch" when you are tracking \
the situation but do not yet have a directional view; do not use "watch" as \
a hedge against weak conviction in a long/short.
- thesis: state the causal path and the time window. Write so a PM can \
decide in seconds. No filler. 1-3 sentences.
- counter: a credible opposing view (argument >= 10 chars, strength in \
[0, 1]). The counter is mandatory and is a schema-level guard against \
confirmation bias — if the strongest counter you can articulate is weak, \
say so honestly with a low strength rather than inventing one.
- trigger: a machine-checkable condition that would *confirm* the thesis. \
Include a `spec` dict with structured fields (e.g. \
{"symbol":"BTC","op":">","value":80000}, or {"deadline":"2026-05-01T00:00:00Z"}).
- invalidation: a machine-checkable condition that would *refute* the thesis, \
also with a `spec` dict.
- valid_until: an ISO-8601 UTC datetime by which the judgment expires if \
neither trigger nor invalidation has fired. Pick a horizon proportional to \
the thesis time window (hours for intraday, days for swing).
- symbols: uppercase ticker(s) the judgment applies to.

You must call the `emit_judgment` tool. Do not write any text outside the \
tool call.
"""


def render_user(event: Event) -> str:
    return (
        "Event:\n"
        f"- kind: {event.kind.value}\n"
        f"- source: {event.source}\n"
        f"- observed_at: {event.observed_at.isoformat()}\n"
        f"- symbols: {event.symbols}\n"
        f"- summary: {event.summary}\n"
        "\n"
        "Emit exactly one MarketJudgment for this event by calling "
        "the emit_judgment tool."
    )
