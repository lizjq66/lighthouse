from typing import Any

from anthropic import AsyncAnthropic

from lighthouse.prompts.registry import PromptRegistry
from lighthouse.schemas import Event, JudgmentDraft


class JudgmentSchemaError(Exception):
    """LLM tool-call output failed JudgmentDraft schema validation.

    Carries the raw input dict so the calibration log can record exactly
    what the model produced. The detector logs and drops; we do not retry
    (same input → same error) and we do not escalate (would crash the
    pipeline).
    """

    def __init__(self, message: str, raw: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.raw = raw


class JudgmentRefusal(Exception):
    """LLM did not call the emit_judgment tool.

    With forced tool_choice this is a rare/edge case (SDK hiccup or model
    error), but we still handle it as drop-and-log rather than crashing.
    """


class AnthropicJudgmentClient:
    """Thin wrapper around the Anthropic SDK that produces JudgmentDrafts.

    Owns: SDK client, model id, the tool definition, and response parsing.
    Does not own: prompt content (taken from PromptRegistry) or composition
    into a full MarketJudgment (done by LLMDetector). The split exists so
    that the model_id stamped onto a judgment is the model the SDK was
    actually configured with, never something the LLM self-reports.
    """

    TOOL_NAME = "emit_judgment"
    TOOL_DESCRIPTION = "Emit exactly one MarketJudgment for the given event."

    def __init__(
        self,
        client: AsyncAnthropic,
        model_id: str,
        registry: PromptRegistry,
        max_tokens: int = 2048,
    ) -> None:
        self._client = client
        self._model_id = model_id
        self._registry = registry
        self._max_tokens = max_tokens

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def registry(self) -> PromptRegistry:
        return self._registry

    async def generate_draft(self, event: Event, prompt_version: str) -> JudgmentDraft:
        prompt = self._registry.get(prompt_version)
        tool_schema = JudgmentDraft.model_json_schema()

        response = await self._client.messages.create(
            model=self._model_id,
            max_tokens=self._max_tokens,
            system=prompt.system_prompt,
            messages=[{"role": "user", "content": prompt.render_user(event)}],
            tools=[
                {
                    "name": self.TOOL_NAME,
                    "description": self.TOOL_DESCRIPTION,
                    "input_schema": tool_schema,
                }
            ],
            tool_choice={"type": "tool", "name": self.TOOL_NAME},
        )

        return self._parse(response)

    def _parse(self, response: Any) -> JudgmentDraft:
        for block in response.content:
            if getattr(block, "type", None) == "tool_use" and block.name == self.TOOL_NAME:
                raw = dict(block.input) if block.input else {}
                try:
                    return JudgmentDraft.model_validate(raw)
                except Exception as e:
                    raise JudgmentSchemaError(
                        f"emit_judgment tool input failed schema validation: {e}",
                        raw=raw,
                    ) from e

        # Forced tool_choice should make this unreachable, but handle gracefully.
        text_blocks = [
            getattr(b, "text", "") for b in response.content if getattr(b, "type", None) == "text"
        ]
        text = "".join(text_blocks)
        raise JudgmentRefusal(
            f"model did not call {self.TOOL_NAME!r}; text content: {text!r}"
        )
