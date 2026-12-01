import asyncio
from typing import Any

import httpx
import json_repair
import numpy as np
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from config import LLMConfig, log_clip, logger


def _parse_args(raw: str | None) -> dict:
    """Repair and parse a (potentially malformed) JSON arguments string into a dict."""
    try:
        result = json_repair.loads(raw or "{}")
        if not isinstance(result, dict):
            return {}
        # json_repair sometimes mangles keys when HTML attribute quotes are unescaped,
        # producing prefixes like ', "' (e.g. ', "path' instead of 'path').
        # Strip leading punctuation/whitespace from any such mangled keys.
        cleaned: dict = {}
        for k, v in result.items():
            clean_k = k.lstrip(' ,\'"')
            target = clean_k if clean_k and clean_k not in cleaned else k
            cleaned[target] = v
        return cleaned
    except Exception:
        return {}


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict


class LLMResponse(BaseModel):
    content: str
    finish_reason: str  # "stop" | "tool_calls" | "length" | "error"
    tool_calls: list[ToolCall] = []
    parsed: BaseModel | None = None
    input_tokens: int = 0
    error: str = ""


class LLMClient:
    n_ctx: int  # set by fetch_context_window(); unset until then, so a call before it fails loudly

    def __init__(self, cfg: LLMConfig) -> None:
        self._cfg = cfg
        self._schema_tools: list[dict] = []
        self._client = AsyncOpenAI(
            base_url=cfg.base_url,
            api_key="sk-local",  # required by AsyncOpenAI; llama.cpp ignores it
        )

    def set_schema_tools(self, tools: list[dict]) -> None:
        self._schema_tools = tools

    async def fetch_context_window(self) -> int:
        """Context window the server runs with (llama.cpp: meta.n_ctx), retrying until it is up."""
        while True:
            try:
                models = await self._client.models.list()
                break
            except Exception as exc:
                logger.info(f"waiting for LLM to be ready: {exc}")
                await asyncio.sleep(5)
        # Outside the retry and without a default: a missing field must stop startup, not loop forever
        # or size every limit from a guessed window.
        self.n_ctx = int((models.data[0].model_extra or {})["meta"]["n_ctx"])
        return self.n_ctx

    @property
    def max_tokens(self) -> int:
        return int(self.n_ctx * self._cfg.max_tokens_ratio)

    @property
    def reasoning_budget(self) -> int:
        return int(self.n_ctx * self._cfg.reasoning_budget_ratio)

    async def embed(self, text: str) -> np.ndarray | None:
        """Generate embedding via /v1/embeddings. Uses embeddings_url if set, else base_url."""
        url = (self._cfg.embeddings_url or self._cfg.base_url).rstrip("/")
        try:
            async with httpx.AsyncClient() as http:
                resp = await http.post(
                    f"{url}/embeddings",
                    json={"input": text, "model": "local"},
                    timeout=10.0,
                )
                if resp.status_code != 200:
                    logger.warning(f"embedding endpoint returned {resp.status_code}")
                    return None
                data = resp.json()
                return np.array(data["data"][0]["embedding"], dtype=np.float32)
        except Exception as exc:
            logger.warning(f"embedding generation failed: {exc}")
            return None

    async def chat(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[dict] | None = None,
        response_model: type[BaseModel] | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> LLMResponse:
        # enable_thinking also changes the rendered prefix, so a caller that overrides it must use
        # the same value for its cache warm or the warm is wasted on a prefix that never recurs.
        thinking = self._cfg.enable_thinking if enable_thinking is None else enable_thinking
        kwargs: dict[str, Any] = {
            "model": "local",  # llama.cpp ignores this field
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "extra_body": {
                "chat_template_kwargs": {"enable_thinking": thinking},
                "reasoning_budget_tokens": self.reasoning_budget,
                "reasoning_budget_message": self._cfg.reasoning_budget_message,
            },
        }
        sampling = self._cfg.sampling_thinking if thinking else self._cfg.sampling_instruct
        kwargs["extra_body"].update(sampling.model_dump(exclude_none=True))
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if response_model is not None and not tools:
            # Phase 2 / reviewer / extractor calls: no real tools, enforce JSON schema.
            schema = response_model.model_json_schema()
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": response_model.__name__, "schema": schema},
            }
            # Deliberately NOT also passing self._schema_tools here. llama.cpp b10889
            # cannot build a sampler grammar for response_format AND tools together --
            # each alone is fine, the combination returns
            # 400 "Failed to initialize samplers: failed to parse grammar". That made
            # every Phase 2 call fail, so the agent retried 20x and fell through to the
            # abstention line on every single message.

        chunks: list[Any] = []
        try:
            stream = await self._client.chat.completions.create(**kwargs)
            async for chunk in stream:
                chunks.append(chunk)
        except Exception as exc:
            return LLMResponse(content="", finish_reason="error", error=str(exc))

        result = self._parse_chunks(chunks)
        if result.finish_reason == "length" and kwargs["max_tokens"] > 1:
            # Otherwise invisible: a cut-off tool call is executed with repaired arguments, and a
            # cut-off JSON body is repaired below. max_tokens=1 is the cache-warm call, where
            # stopping on length is the entire point.
            logger.warning(
                f"⚠️ truncated at max_tokens={kwargs['max_tokens']} — "
                f"{len(result.content)} content chars, {len(result.tool_calls)} tool call(s)"
            )
        if response_model is not None and result.content:
            parsed: BaseModel | None = None
            try:
                parsed = response_model.model_validate_json(result.content)
            except Exception:
                try:
                    # Extract the JSON object from the content — handles preamble text,
                    # markdown code fences, and any trailing prose.
                    # A cut-off body has no closing brace of its own: the last "}" would be one
                    # inside the text, and slicing there would drop everything after it.
                    truncated = result.finish_reason == "length"
                    raw = result.content
                    start = raw.find("{")
                    end = len(raw) if truncated else raw.rfind("}") + 1
                    if start != -1 and end > start:
                        raw = raw[start:end]
                    repaired = json_repair.loads(raw)
                    if isinstance(repaired, dict):
                        if truncated:
                            # Cut before a later field: keep what was written rather than fail the
                            # parse. An empty message then takes the agent's normal empty-message path.
                            for name, field in response_model.model_fields.items():
                                if field.is_required() and field.annotation is str:
                                    repaired.setdefault(name, "")
                        parsed = response_model.model_validate(repaired)
                except Exception as exc:
                    logger.warning(f"structured output parse failed: {exc}")
            if parsed is None:
                logger.warning(
                    f"parse produced None: finish={result.finish_reason!r} content={log_clip(result.content or '')!r}"
                )
            result = result.model_copy(update={"parsed": parsed})
        return result

    def _parse_chunks(self, chunks: list[Any]) -> LLMResponse:
        content_parts: list[str] = []
        finish_reason = "stop"
        tool_call_accum: dict[int, dict] = {}  # index → partial tool call
        input_tokens = 0

        for chunk in chunks:
            if not chunk.choices:
                # usage chunk
                if hasattr(chunk, "usage") and chunk.usage:
                    input_tokens = chunk.usage.prompt_tokens or 0
                continue

            choice = chunk.choices[0]
            if choice.finish_reason:
                finish_reason = choice.finish_reason

            delta = choice.delta
            if delta.content:
                content_parts.append(delta.content)

            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_call_accum:
                        tool_call_accum[idx] = {"id": "", "name": "", "arguments": ""}
                    if tc_delta.id:
                        tool_call_accum[idx]["id"] += tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            tool_call_accum[idx]["name"] += tc_delta.function.name
                        if tc_delta.function.arguments:
                            tool_call_accum[idx]["arguments"] += tc_delta.function.arguments

        tool_calls = []
        for v in tool_call_accum.values():
            tool_calls.append(ToolCall(id=v["id"] or "0", name=v["name"], arguments=_parse_args(v["arguments"])))

        return LLMResponse(
            content="".join(content_parts),
            finish_reason=finish_reason,
            tool_calls=tool_calls,
            input_tokens=input_tokens,
        )
