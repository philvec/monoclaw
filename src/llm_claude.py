"""LLM backend that runs each call through `claude -p` on a Claude subscription (LLM__BACKEND=claude-cli).

Same interface as LLMClient. Every call is one fresh, stateless CLI process: the conversation is
rendered into a single user message (images as image blocks), the system message becomes the whole
system prompt, and the reply comes back through --json-schema -- {content, tool_calls} when tools
are offered (monoclaw executes them, as with llama.cpp), else the caller's response_model schema.
All of Claude Code's own tools are off (--tools ""), and no settings, CLAUDE.md or MCP servers load.

Auth: the subscription's setup-token is re-read from claude_token_file on every call (so a token
switch follows without a restart) and passed as CLAUDE_CODE_OAUTH_TOKEN; ANTHROPIC_API_KEY is
removed from the child's environment, since it would take precedence and bill the API instead.
"""
import asyncio
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from config import LLMConfig, logger
from llm import LLMClient, LLMResponse, ToolCall

_TOOL_PROTOCOL = """

TOOL CALLING: you have these tools; monoclaw runs them and returns their results to you as
[tool result] entries in the conversation. To call tools, list them in `tool_calls` (name and
arguments exactly as in each tool's JSON schema); `content` may then carry a short interim note
or be empty. When no tool is needed, return your final reply in `content` with `tool_calls` empty.
TOOLS:
"""


def _schema_for_tools(tools: list[dict]) -> dict:
    names = [t["function"]["name"] for t in tools]
    return {
        "type": "object",
        "properties": {
            "content": {"type": "string"},
            "tool_calls": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"name": {"type": "string", "enum": names}, "arguments": {"type": "object"}},
                    "required": ["name", "arguments"],
                },
            },
        },
        "required": ["content", "tool_calls"],
    }


def _blocks(content: Any) -> list[dict]:
    """OpenAI message content -> Anthropic content blocks (text, base64 images)."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    out: list[dict] = []
    for part in content or []:
        kind = part.get("type")
        if kind == "text":
            out.append({"type": "text", "text": part["text"]})
        elif kind == "image_url":
            head, _, data = part["image_url"]["url"].partition(",")
            media = head.removeprefix("data:").removesuffix(";base64")
            out.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
        else:
            out.append({"type": "text", "text": f"({kind} attachment: this model cannot view it)"})
    return out


def _render(messages: list[ChatCompletionMessageParam]) -> tuple[str, list[dict]]:
    """-> (system prompt, content blocks of the one user message carrying the conversation)."""
    system: list[str] = []
    blocks: list[dict] = [{"type": "text", "text": "CONVERSATION SO FAR (oldest first):"}]
    for m in messages:
        role = m.get("role")
        if role == "system" and not blocks[1:]:
            system.append(str(m.get("content") or ""))
            continue
        head = {"tool": f"[tool result {m.get('tool_call_id', '')}]"}.get(role, f"[{role}]")
        blocks.append({"type": "text", "text": head})
        if m.get("content"):
            blocks += _blocks(m["content"])
        for tc in m.get("tool_calls") or []:
            fn = tc["function"]
            blocks.append({"type": "text", "text": f"[tool call {tc['id']}] {fn['name']} {fn['arguments']}"})
    blocks.append({"type": "text", "text": "Now respond as the assistant to the conversation above."})
    return "\n\n".join(system), blocks


class ClaudeCLIClient(LLMClient):
    def __init__(self, cfg: LLMConfig) -> None:
        super().__init__(cfg)  # keeps embed() on the local embedding server
        self._workdir = tempfile.mkdtemp(prefix="claude-cli-")  # empty: nothing for the CLI to pick up

    async def fetch_context_window(self) -> int:
        self.n_ctx = self._cfg.claude_n_ctx
        return self.n_ctx

    async def chat(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[dict] | None = None,
        response_model: type[BaseModel] | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> LLMResponse:
        if max_tokens == 1:
            # a llama.cpp cache warm: Anthropic caches prompts on its own, so there is nothing to do
            return LLMResponse(content="", finish_reason="length")
        system, blocks = _render(messages)
        if tools:
            fns = [t["function"] for t in tools]
            system += _TOOL_PROTOCOL + json.dumps(fns, ensure_ascii=False)
            schema = _schema_for_tools(tools)
        elif response_model is not None:
            schema = response_model.model_json_schema()
        else:
            schema = None

        cmd = ["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--model", self._cfg.claude_model, "--effort", self._cfg.claude_effort,
               "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"]
        if schema is not None:
            cmd += ["--json-schema", json.dumps(schema)]
        try:
            token = Path(self._cfg.claude_token_file).read_text().strip()
        except OSError as exc:
            return LLMResponse(content="", finish_reason="error", error=f"claude token unreadable: {exc}")
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        env["CLAUDE_CODE_OAUTH_TOKEN"] = token
        line = json.dumps({"type": "user", "message": {"role": "user", "content": blocks}})

        # the system prompt can exceed the argv limit, so it goes through a file
        with tempfile.NamedTemporaryFile("w", suffix=".md", dir=self._workdir) as sp:
            sp.write(system)
            sp.flush()
            cmd += ["--system-prompt-file", sp.name]
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd, cwd=self._workdir, env=env, limit=64 * 1024 * 1024,
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                out, err = await asyncio.wait_for(proc.communicate(line.encode()), self._cfg.claude_timeout_s)
            except asyncio.TimeoutError:
                proc.kill()
                return LLMResponse(content="", finish_reason="error",
                                   error=f"claude -p timed out after {self._cfg.claude_timeout_s}s")
            except Exception as exc:
                return LLMResponse(content="", finish_reason="error", error=f"claude -p failed to run: {exc}")

        result = None
        for raw in out.decode(errors="replace").splitlines():
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if event.get("type") == "result":
                result = event
        if result is None or result.get("is_error"):
            why = (result or {}).get("result") or err.decode(errors="replace")[-500:] or f"exit {proc.returncode}"
            return LLMResponse(content="", finish_reason="error", error=f"claude -p: {why}")

        usage = result.get("usage") or {}
        keys = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        used = sum(usage.get(k) or 0 for k in keys)
        logger.info(f"🟠 claude -p {result.get('duration_ms')} ms, {used} in / {usage.get('output_tokens')} out")
        so = result.get("structured_output")
        if schema is None:
            return LLMResponse(content=result.get("result") or "", finish_reason="stop", input_tokens=used)
        if not isinstance(so, dict):
            return LLMResponse(content="", finish_reason="error", input_tokens=used,
                               error=f"claude -p returned no structured output: {str(result.get('result'))[:300]}")
        if not tools:
            resp = LLMResponse(content=json.dumps(so, ensure_ascii=False), finish_reason="stop", input_tokens=used)
            try:
                return resp.model_copy(update={"parsed": response_model.model_validate(so)})  # type: ignore[union-attr]
            except Exception as exc:
                logger.warning(f"structured output parse failed: {exc}")
                return resp
        calls = [ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=c["name"], arguments=c.get("arguments") or {})
                 for c in so.get("tool_calls") or []]
        return LLMResponse(content=so.get("content") or "", finish_reason="tool_calls" if calls else "stop",
                           tool_calls=calls, input_tokens=used)
