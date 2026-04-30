from datetime import datetime, timezone

import pytest

from lighthouse.enums import EventKind
from lighthouse.prompts.registry import PromptRegistry, PromptVersion
from lighthouse.schemas import Event


def _make_event() -> Event:
    return Event(
        kind=EventKind.PRICE,
        source="test:fake",
        observed_at=datetime.now(timezone.utc),
        summary="BTC printed a new 30-day high at 79,400.",
        symbols=["BTC"],
    )


def _stub_version(version: str = "test_v1") -> PromptVersion:
    return PromptVersion(
        version=version,
        system_prompt="test system prompt",
        render_user=lambda event: f"event: {event.summary}",
    )


def test_registry_register_and_get() -> None:
    r = PromptRegistry()
    v = _stub_version()
    r.register(v)
    assert r.get("test_v1") is v


def test_registry_unknown_version_raises_keyerror() -> None:
    r = PromptRegistry()
    with pytest.raises(KeyError):
        r.get("nope")


def test_registry_double_register_raises() -> None:
    r = PromptRegistry()
    r.register(_stub_version("test_v1"))
    with pytest.raises(ValueError, match="already registered"):
        r.register(_stub_version("test_v1"))


def test_registry_versions_returns_sorted_keys() -> None:
    r = PromptRegistry()
    r.register(_stub_version("b_v1"))
    r.register(_stub_version("a_v1"))
    assert r.versions() == ["a_v1", "b_v1"]


def test_with_defaults_includes_judgment_gen_v0_1() -> None:
    r = PromptRegistry.with_defaults()
    v = r.get("judgment_gen_v0.1")
    assert v.version == "judgment_gen_v0.1"
    assert v.system_prompt
    assert callable(v.render_user)


def test_judgment_gen_v0_1_render_user_includes_event_fields() -> None:
    r = PromptRegistry.with_defaults()
    v = r.get("judgment_gen_v0.1")
    rendered = v.render_user(_make_event())
    assert "BTC printed a new 30-day high" in rendered
    assert "BTC" in rendered
    assert "test:fake" in rendered


def test_promptversion_is_frozen() -> None:
    v = _stub_version()
    with pytest.raises(Exception):  # FrozenInstanceError or AttributeError
        v.version = "mutated"  # type: ignore[misc]
