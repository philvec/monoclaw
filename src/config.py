import logging
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)

logger = logging.getLogger("monoclaw")

# Messages and tool calls are logged whole; this only guards against a runaway (e.g. a pasted file).
LOG_MAX_CHARS = 10_000


def log_clip(text: str, limit: int = LOG_MAX_CHARS) -> str:
    """text unchanged, or its first `limit` chars plus how long it really was."""
    return text if len(text) <= limit else f"{text[:limit]}… [{len(text)} chars]"


SYSERR = "SYSTEM ERROR:"
CRON_CHANNEL = "cron"
WS_HOST = "0.0.0.0"
WS_PORT = 8765
MAX_STORED_MSG_CHARS = 8000
ARCHIVE_DIR = Path("./data/archive")
# Inbound images are written here and referenced from history by an "[IMAGE <file> <mime>]" marker;
# history itself stays str-only (see agent._persist_user_content). Deliberately outside
# ./data/workspace so the shell/write_file tools cannot reach them.
IMAGES_DIR = Path("./data/images")
# Explicit, because mimetypes.guess_extension("image/webp") is None on this Python: a fetched webp
# would be stored as "*.bin" and then rejected as an attachment for not looking like an image.
IMAGE_MIME_EXT = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
}


# What the LLM backend can actually decode: llama.cpp's mtmd uses stb_image (JPEG/PNG/GIF/BMP and
# some exotica) and has no WebP support at all — verified in the deployed build. Anything else must
# be converted BEFORE it is stored: an undecodable image in history makes llama-server 400 every
# later turn until it rolls out of the window, i.e. one bad picture bricks the assistant.
LLM_IMAGE_MIMES = {"image/jpeg", "image/png", "image/gif", "image/bmp"}


def to_decodable_image(data: bytes, mime: str) -> tuple[bytes, str]:
    """Return (data, mime) the LLM backend can read, converting if needed. Raises if impossible.

    A large share of web images are WebP, so converting beats refusing them.

    The declared mime is NOT evidence that the bytes are readable. signal-cli served an attachment
    as 200 with an empty body; it arrived labelled image/jpeg, and trusting that label stored a
    0-byte file whose marker then 400'd every later turn — including turns carrying no image at
    all. Verify the pixels whatever the label claims: callers already turn a raise into a visible
    "nie widzę go" note instead of a marker, which fails one message rather than the assistant.
    """
    import io

    from PIL import Image

    if not data:
        raise ValueError("empty image payload")
    if mime in LLM_IMAGE_MIMES:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()  # full parse; trivial next to a 400 that bricks every later turn
        return data, mime

    with Image.open(io.BytesIO(data)) as im:
        buf = io.BytesIO()
        im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").save(buf, format="PNG")
    return buf.getvalue(), "image/png"


def sniff_image_mime(head: bytes) -> str:
    """Identify an image from its magic bytes. Filenames are not trustworthy: a stored file may have
    no extension, or one the local mimetypes db has no entry for (notably .webp)."""
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if head.startswith(b"BM"):
        return "image/bmp"
    return ""


# Long-term memory: post-turn extraction, the pre-compaction flush, memory_search/memory_read and
# scheduled consolidation. Back ON since 2026-10-04, starting from an empty store. MASTER.md is NOT part of this — it is
# still injected into the system prompt and master_memory still works, because rule 5 needs it.
# Every prompt that names a memory tool is conditional on this flag: leaving the instructions in
# while the tools are gone would just teach the model to call something that is not there.
MEMORY_ENABLED = True

# The second-pass reviewer of every answer (reviewer.py). REVIEWER_ENABLED=false (env) sends answers out
# without it: one model call less per answer and no reviewer cache warm-ups. Prompts that mention the
# review are conditional on it; the "message must not be empty" check is not the reviewer and stays.
REVIEWER_ENABLED = os.environ.get("REVIEWER_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")

# The answer as a second, structured call {justification, message} after the last tool-less response.
# FINAL_ANSWER_JUSTIFICATION=false (env) skips it: that response's own text is the reply, one call less.
# Defaults to REVIEWER_ENABLED; the reviewer judges the justification, so it cannot run without one.
FINAL_ANSWER_JUSTIFICATION = os.environ.get(
    "FINAL_ANSWER_JUSTIFICATION", str(REVIEWER_ENABLED)
).strip().lower() not in ("0", "false", "no", "off")
if REVIEWER_ENABLED and not FINAL_ANSWER_JUSTIFICATION:
    raise ValueError(
        "FINAL_ANSWER_JUSTIFICATION=false needs REVIEWER_ENABLED=false: the reviewer judges the justification"
    )

IMAGE_HISTORY_TURNS = 1  # newest USER marker messages shown as pictures; older lose their marker line
WS_MAX_FRAME_BYTES = 16 * 1024 * 1024  # base64 images exceed the websockets default (1 MB)
# Raw bytes of ONE outbound picture — each travels in its own message. base64 inflates by 4/3, and a
# message is one websocket frame: going over WS_MAX_FRAME_BYTES kills the channel mid-delivery.
OUTBOUND_IMAGES_MAX_TOTAL_BYTES = 8 * 1000 * 1000


class SamplingConfig(BaseModel):
    # Unset fields are not sent, so the server's defaults (llama.cpp reads them from the GGUF) apply.
    # Field names are llama.cpp's request keys: repeat_penalty is the usual repetition_penalty.
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    repeat_penalty: float | None = None


class SecondaryLLMConfig(BaseModel):
    # The model a declined turn is rerouted to (tools.refusal_handling=reroute): it runs the whole turn, tools
    # included, through monoclaw's own LLMClient, so it must be a llama.cpp server (OpenAI API + llama.cpp extras).
    base_url: str = ""  # empty = no secondary
    model: str = "local"  # a label for the logs; llama.cpp serves the model it was started with
    api: Literal["llama.cpp"] = "llama.cpp"
    enable_thinking: bool = False
    # the rerouted pass is given up after this long without a progress line (each one resets it); the first
    # one comes only after the model has read the whole history (a 27B at ~270 tok/s: minutes on long chats)
    idle_timeout_s: float = 600.0


class LLMConfig(BaseModel):
    secondary: SecondaryLLMConfig = SecondaryLLMConfig()
    # "llama": llama.cpp at base_url. "claude-cli": `claude -p` on a Claude subscription (llm_claude.py);
    # base_url and the sampling/thinking settings are then unused, embeddings still go to embeddings_url.
    backend: Literal["llama", "claude-cli"] = "llama"
    claude_model: str = "claude-opus-5-5"
    claude_effort: str = "medium"
    claude_token_file: str = "/run/secrets/claude_oauth_token"  # a `claude setup-token`, re-read every call
    claude_n_ctx: int = 1000000  # the window `claude -p` reports for claude-opus-5-5 (modelUsage.contextWindow)
    claude_timeout_s: float = 600.0
    base_url: str = "http://localhost:8080/v1"
    embeddings_url: str = ""  # separate embedding server; falls back to base_url if empty
    # Token limits are *_ratio fractions of the context window the server reports (llama.cpp
    # meta.n_ctx), so they follow the server's -c. Thinking counts against max_tokens, so without a
    # budget a think block alone could use it all and return no content and no tool call. llama.cpp
    # closes the think block at the reasoning budget (forcing the message + end tag), which leaves
    # max_tokens - budget (0.125 of the window) for the tool call or answer. A prompt at the
    # compaction trigger plus a full reply (0.5 + 0.375) still fits the window.
    compaction_trigger_ratio: float = 0.5  # compact once a prompt exceeds this much of the window
    max_tokens_ratio: float = 0.375  # output cap per call, thinking included
    reasoning_budget_ratio: float = 0.25
    reasoning_budget_message: str = "… [thinking budget reached — act on the reasoning above now]"
    max_history_messages: int = 100  # also triggers compaction when history exceeds this many messages
    compaction_keep_ratio: float = 0.25  # fraction of the HISTORY kept after compaction (rest is summarized)
    enable_thinking: bool = True
    # Picked per call by its enable_thinking, e.g. LLM__SAMPLING_INSTRUCT__PRESENCE_PENALTY=1.5.
    sampling_thinking: SamplingConfig = SamplingConfig()
    sampling_instruct: SamplingConfig = SamplingConfig()


class ToolsConfig(BaseModel):
    exec_timeout_max_s: int = 600
    memory_ctx_trunc_n: int = 20
    memory_msg_max_len: int = 500
    memory_keep_recent: int = 10
    memory_decay_halflife_days: int = 30
    # 1.0 = rank by vector score alone; keyword hits only add candidates. The OR-of-all-words FTS score
    # mostly added noise: on 765 memories R@5 0.28 at 0.6 vs 0.58 at 1.0 (aged), 0.40 vs 0.78 (fresh).
    memory_embedding_weight: float = 1.0
    memory_mmr_lambda: float = 0.7
    memory_consolidation_cron: str = ""
    # progress lines (prose the model writes alongside tool calls): "on" = delivered to the channel,
    # "off" = never, "auto" = the model opts in per turn, only when the user asked for running commentary
    interim_messages: Literal["on", "off", "auto"] = "auto"
    # A final reply that declines the request (refusal.py, rules, no LLM): "off" = not classified, "flag" =
    # delivered and stored as "[🚫] ...", "reroute" = "[🚫🔀] ...", then llm.secondary runs the whole turn
    # again. Unset: reroute with a secondary configured, else flag.
    refusal_handling: Literal["off", "flag", "reroute"] | None = None
    refusal_tagging: bool | None = None  # DEPRECATED: true = flag, false = off (refusal_handling wins)


class ClassifierConfig(BaseModel):
    # Fast pre-agent classifier (llama.cpp service, e.g. Qwen3.5-2B). Set via CLASSIFIER__BASE_URL,
    # analogous to LLM__BASE_URL for the main model. Empty ⇒ the whole layer is disabled at startup.
    base_url: str = ""
    # Whitelist of MCP tool names the classifier may call — same names/style as monoclaw-tools
    # TOOLS__ENABLED, over the SAME MCP servers the main model uses. Set via CLASSIFIER__TOOLS_ENABLED
    # (JSON list, e.g. '["ha_light_set"]'). NOTE the deliberate asymmetry: for the main model empty
    # means ALL tools, but for the classifier empty means NO tools — grant fast-path tools explicitly.
    tools_enabled: list[str] = []
    max_tokens: int = 512
    timeout_s: float = 8.0


class MCPServerConfig(BaseModel):
    name: str
    transport: Literal["stdio", "sse", "http"] = "stdio"
    command: str = ""
    args: list[str] = []
    env: dict[str, str] = {}
    url: str = ""


class Config(BaseSettings):
    llm: LLMConfig = LLMConfig()
    tools: ToolsConfig = ToolsConfig()
    classifier: ClassifierConfig = ClassifierConfig()
    mcp: list[MCPServerConfig] = []
    monoclaw_tools_url: str = ""  # shorthand: auto-registers monoclaw-tools sidecar when set
    # a Python file of deployment tools loaded in-process (no MCP hop): its tools(cfg) returns Tool
    # instances, its optional start() runs once the event loop is up (see ToolRegistry.load_extra), and
    # its optional system_prompt() text is read once at startup and appended to the system prompt
    monoclaw_extra_tools: str = ""

    model_config = SettingsConfigDict(
        env_nested_delimiter="__",
        extra="ignore",
    )


def load_config(path: str = "config.yaml") -> Config:
    p = Path(path)
    data: dict[str, Any] = yaml.safe_load(p.read_text()) or {} if p.exists() else {}  # falls back to env vars only
    cfg = Config(**data)
    if cfg.monoclaw_tools_url:
        if any(s.name == "tools" for s in cfg.mcp):
            logger.warning(
                "MONOCLAW_TOOLS_URL is set but an MCP server named 'tools' already exists in config — not adding"
            )
        else:
            cfg.mcp.insert(0, MCPServerConfig(name="tools", transport="http", url=cfg.monoclaw_tools_url))
    return cfg
