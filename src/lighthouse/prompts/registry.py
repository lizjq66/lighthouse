from collections.abc import Callable
from dataclasses import dataclass

from lighthouse.prompts.versions import judgment_gen_v0_1
from lighthouse.schemas import Event


@dataclass(frozen=True)
class PromptVersion:
    """A frozen, named bundle of (system_prompt, user-renderer).

    `version` is the calibration-critical string that gets stamped onto every
    judgment produced with this prompt. Treat versions as immutable: to revise
    a prompt, register a new version under a new name, never mutate an old one.
    """

    version: str
    system_prompt: str
    render_user: Callable[[Event], str]


class PromptRegistry:
    """Lookup table from version string → PromptVersion.

    Detectors take a `prompt_version: str` at construction and resolve it
    against the registry. Hardcoding prompt content inside detectors is
    forbidden because prompt_version is the calibration command line —
    losing the registry indirection means we lose the ability to compare
    judgments across prompt revisions.
    """

    def __init__(self) -> None:
        self._versions: dict[str, PromptVersion] = {}

    def register(self, version: PromptVersion) -> None:
        if version.version in self._versions:
            raise ValueError(f"prompt version {version.version!r} already registered")
        self._versions[version.version] = version

    def get(self, version: str) -> PromptVersion:
        if version not in self._versions:
            raise KeyError(f"unknown prompt version: {version!r}")
        return self._versions[version]

    def versions(self) -> list[str]:
        return sorted(self._versions)

    @classmethod
    def with_defaults(cls) -> "PromptRegistry":
        registry = cls()
        registry.register(
            PromptVersion(
                version=judgment_gen_v0_1.VERSION,
                system_prompt=judgment_gen_v0_1.SYSTEM_PROMPT,
                render_user=judgment_gen_v0_1.render_user,
            )
        )
        return registry
