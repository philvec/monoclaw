import asyncio
import base64
import json
import re
import time
from datetime import datetime, timezone

from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

from context import ContextManager
from llm import LLMClient
from memory import MemoryManager
from models import Answer, Review
from reviewer import Reviewer, MAX_NEGATIVE_REVIEWS
from scheduler import CronJob
from channels import WebSocketChannelManager, InboundMessage
from config import (
    ARCHIVE_DIR,
    CRON_CHANNEL,
    IMAGE_HISTORY_TURNS,
    IMAGE_MIME_EXT,
    MEMORY_ENABLED,
    REVIEWER_ENABLED,
    FINAL_ANSWER_JUSTIFICATION,
    IMAGES_DIR,
    LLM_IMAGE_MIMES,
    OUTBOUND_IMAGES_MAX_TOTAL_BYTES,
    to_decodable_image,
    logger,
    MAX_STORED_MSG_CHARS,
    SYSERR,
)
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartParam,
    ChatCompletionContentPartTextParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_message_tool_call_param import ChatCompletionMessageToolCallParam
from refusal import (
    MEMORY_NOTE_PREFIX, REROUTE_META, REROUTED_KEY, RefusalHandler, is_declined, primary_view, secondary_view, unflag,
)
from tools import EDIT_IMAGE_TOOL, TURN_MEDIA, ToolRegistry

_MAX_TOOL_ITERATIONS = 40
_REPEATED_CALL_LIMIT = 1  # identical (name, args) executions per turn before the call is refused
# a picture or sound made in a scheduled job reaches no chat on its own: the tool result says how to send it
_CRON_MEDIA_NOTE = ("(not sent yet: a scheduled job has no chat. Deliver it with send_message(channel=..., text=..., "
                    "attach_media=true))")
_MAX_EXTRACT_CANCELS = 8  # force extraction after this many consecutive deferrals
_HISTORY_DIR = Path("./data/history")  # one <quoted channel>.jsonl per channel, created on its first message

# Images never enter session history: _process_inner assigns history straight from the prompt list
# (see "Persist turn to session history" below), so content parts placed in `messages` would be
# written back to history and onto disk. History therefore stays str-only and carries markers;
# _with_images expands them into content parts at the llm.chat() boundary only, on a copy.
IMAGE_MARKER_PREFIX = "[IMAGE "
# Videos ride the same marker with a video/* mime: same storage, same expansion window, same stripping.
_IMAGE_MARKER = re.compile(r"^\[IMAGE ([^\s\]]+) ((?:image|video)/[^\s\]]+)\]$")
# A tool's sound, stored in IMAGES_DIR like its pictures: sent to the user, never put in the model's input
_AUDIO_MARKER = re.compile(r"^\[AUDIO ([^\s\]]+) (audio/[^\s\]]+)\]$")
MAX_REEL_IMAGES = 4  # pictures kept visible in the prompt; each was already sent when it was made
# Answer already HAS a reasoning field — `justification` — so a think block reasons twice and throws
# the expensive copy away. Worse, reasoning is billed against max_tokens but arrives in a separate
# field that _parse_chunks drops, so overrunning yields EMPTY content: 110s spent, no Answer, the
# turn silently retried. Only the generation suffix changes, so the cached prefix still applies.
_ANSWER_THINKING = False


def _persist_user_content(msg: InboundMessage) -> str:
    """Write inbound images to IMAGES_DIR; return the content stored in history: one
    '[IMAGE <file> <mime>]' marker per image, then the user's text. Text-only messages
    are returned verbatim. Raises on undecodable base64 or an unwritable directory."""
    if not msg.images:
        return msg.text
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    markers: list[str] = []
    notes: list[str] = []
    for i, img in enumerate(msg.images):
        raw = base64.b64decode(img.data, validate=True)
        if img.mime.startswith("video/"):
            # No decoder here to verify a video, so accept only what the signal-bridge produces
            # (ffmpeg re-encoded MP4): an undecodable one would 400 every later turn, like a bad image.
            if img.mime != "video/mp4" or raw[4:8] != b"ftyp":
                logger.warning(f"inbound video from {msg.channel!r} is not an MP4 ({img.mime}), dropped")
                notes.append(f"[film {img.name or i} w nieobsługiwanym formacie ({img.mime}) — nie widzę go]")
                continue
            data, mime, ext = raw, img.mime, ".mp4"
        else:
            try:
                # Convert here, not at read time: storing something the backend cannot decode would
                # make every later turn fail, not just this one.
                data, mime = to_decodable_image(raw, img.mime)
            except Exception as exc:
                logger.warning(f"undecodable inbound image from {msg.channel!r} ({img.mime}): {exc}")
                notes.append(f"[obrazek {img.name or i} w nieobsługiwanym formacie ({img.mime}) — nie widzę go]")
                continue
            ext = IMAGE_MIME_EXT.get(mime) or ".img"
        fname = f"{msg.timestamp}-{i}{ext}"
        (IMAGES_DIR / fname).write_bytes(data)
        markers.append(f"{IMAGE_MARKER_PREFIX}{fname} {mime}]")
    logger.info(f"🖼️ stored {len(markers)} image(s) from {msg.channel!r} in {IMAGES_DIR}")
    return "\n".join(markers + notes + ([msg.text] if msg.text else []))


def _strip_markers(content: str) -> str:
    """Content with its leading '[IMAGE ...]' lines removed — the part the model may read.

    A filename is transport, never something the model handles: shown one it copies a neighbouring
    name or invents a variant of it. Pictures reach it as pictures; edit_image's source and the
    outbound attachments are resolved from the reel instead.
    """
    lines = content.split("\n")
    n = 0
    while n < len(lines) and _IMAGE_MARKER.match(lines[n]):
        n += 1
    return "\n".join(lines[n:]).strip()


def _expand_markers(content: str) -> list[ChatCompletionContentPartParam]:
    """Leading '[IMAGE ...]' marker lines → image parts; what _strip_markers leaves → one text part."""
    parts: list[ChatCompletionContentPartParam] = []
    rest: list[str] = []
    for line in content.split("\n"):
        if rest or not (m := _IMAGE_MARKER.match(line)):
            rest.append(line)
            continue
        # basename only: marker text is attacker-reachable (a user can type one, and the agent can
        # write one via its file tools), so never let it escape IMAGES_DIR — cf. tools._safe_path.
        data = (IMAGES_DIR / Path(m.group(1)).name).read_bytes()
        b64 = base64.b64encode(data).decode("ascii")
        if m.group(2).startswith("video/"):
            # llama.cpp's own part type (decoded there with ffmpeg); not in the OpenAI SDK's types.
            parts.append({"type": "input_video", "input_video": {"data": b64}})  # type: ignore[arg-type]
            continue
        parts.append(
            ChatCompletionContentPartImageParam(
                type="image_url",
                image_url={"url": f"data:{m.group(2)};base64,{b64}"},
            )
        )
    if text := _strip_markers(content):
        parts.append(ChatCompletionContentPartTextParam(type="text", text=text))
    return parts


def _newest_image(reel: list[str], messages: list[ChatCompletionMessageParam]) -> str:
    """Filename edit_image should work on: the reel top, else the newest picture the user sent.

    That second case is exactly the message _with_images embeds, so "what it edits" is always "what
    it can see". Returns "" when there is nothing — the caller must then refuse rather than pass a
    name onward, because a tool that cannot open it would quote it back in an error.
    """
    line = reel[-1] if reel else ""
    if not line:
        for m in reversed(messages):
            if m.get("role") != "user" or not isinstance(c := m.get("content"), str):
                continue
            # pictures only: a video marker shares the format but is nothing edit_image can open
            if found := [ln for ln in c.split("\n") if (x := _IMAGE_MARKER.match(ln)) and x.group(2)[:6] == "image/"]:
                line = found[-1]
                break
    if (mm := _IMAGE_MARKER.match(line)) is None:
        return ""
    fname = Path(mm.group(1)).name  # basename only — this string opens a file on the tools side
    return fname if (IMAGES_DIR / fname).is_file() else ""


PROGRESS_MARKER = "[progress:on]"  # auto mode: the model opts in to progress lines (memory.py)


def _is_narration(text: str) -> bool:
    """Whether phase-1 prose is a narration line rather than a leaked Answer.

    The interim reaches a real channel verbatim, and phase 1 has no response_format because it must
    stay free to call tools. After a few rejections the model starts producing the Answer object
    here instead of in phase 2 — that shipped a fenced JSON blob, `justification` included, into a
    group. justification is internal by contract, so drop it: phase 2 delivers the real answer
    moments later, and extracting `message` from it would only double-send.
    """
    t = text.lstrip()
    return not (t.startswith("```") or t.startswith("{") or '"justification"' in t)


def _deliverable(marker: str) -> bool:
    """Whether this picture can go out as its own message.

    base64 inflates by 4/3 and one message is one websocket frame, so an oversized attachment kills
    the channel mid-delivery instead of just failing to send.
    """
    m = _IMAGE_MARKER.match(marker)
    if m is None:
        return False
    path = IMAGES_DIR / Path(m.group(1)).name
    if not path.is_file() or m.group(2) not in LLM_IMAGE_MIMES:
        return False
    return path.stat().st_size <= OUTBOUND_IMAGES_MAX_TOTAL_BYTES


def _request_preview(text: str, limit: int = 2000) -> str:
    """One-line form of the inbound request, for the 'answer THIS' markers. Group turns carry a
    whole transcript, so cap it."""
    one_line = " ".join((text or "").split()) or "(no text)"
    return one_line if len(one_line) <= limit else one_line[:limit] + "… [truncated]"


def _load_attachments(markers: list[str]) -> list[dict]:
    """Marker lines → wire payloads for the outbound frame."""
    out: list[dict] = []
    for line in markers:
        m = _IMAGE_MARKER.match(line)
        if m is None:
            continue
        try:
            data = (IMAGES_DIR / Path(m.group(1)).name).read_bytes()
        except OSError as exc:
            # A vanished file must cost the picture, not the whole reply it travels with.
            logger.warning(f"attachment unreadable, sending without it: {exc}")
            continue
        out.append({
            "mime": m.group(2),
            "data": base64.b64encode(data).decode("ascii"),
            "name": m.group(1),
        })
    return out


def _with_images(
    messages: list[ChatCompletionMessageParam], reel: list[str] | None = None
) -> list[ChatCompletionMessageParam]:
    """Prompt-time only: expand '[IMAGE ...]' markers into content parts. Returns a NEW list —
    `messages` and session history must stay str-only.

    Two pools: history contributes the newest IMAGE_HISTORY_TURNS *user* messages, and the turn
    being answered contributes its reel — the pictures it made, which is how read_image_file and a
    just-generated image get seen at all. Selecting by reel rather than "newest tool message" is
    what keeps an edited picture from appearing beside the source it replaced.

    Whatever is left unexpanded then has its marker lines stripped: that text is the last place a
    filename could still be read, and _strip_markers says why it must not be.

    Tool results are expandable at all because the Qwen chat template renders a tool message inside
    a user block, so images are legal there.
    """
    reel = reel or []
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)

    def _markers(role: str, after: int, only: list[str] | None = None) -> list[int]:
        return [
            i
            for i, m in enumerate(messages)
            if i > after
            and m.get("role") == role
            and isinstance(c := m.get("content"), str)
            and c.startswith(IMAGE_MARKER_PREFIX)
            and (only is None or c.split("\n", 1)[0] in only)
        ]

    out = list(messages)
    for idxs, budget in (
        (_markers("user", -1), IMAGE_HISTORY_TURNS),
        (_markers("tool", last_user, reel), len(reel)),
    ):
        expanded = 0
        for i in reversed(idxs):
            if expanded >= budget:
                break
            try:
                parts = _expand_markers(str(messages[i]["content"]))
                out[i] = {**messages[i], "content": parts}  # type: ignore[typeddict-item]
            except OSError as exc:
                # The marker is permanent history; a pruned or lost file must not brick every later
                # turn. The strip pass below turns it into the placeholder, so the model is told a
                # picture is missing rather than shown a name for one it cannot see.
                logger.warning(f"image file missing for history[{i}], sending text only: {exc}")
                continue
            expanded += 1
    for i, m in enumerate(out):
        if isinstance(c := m.get("content"), str) and c.startswith(IMAGE_MARKER_PREFIX):
            out[i] = {**m, "content": _strip_markers(c) or "(attachment not shown)"}  # type: ignore[call-overload]
    return out


_SCHEMA_INSTRUCTIONS = (
    (
        "RESPONSE SCHEMA RULES:\n"
        "- justification: internal reasoning only, never shown to the user. "
        "Must explicitly justify every factual claim put in the message. "
        "For each claim, cite the exact source: system prompt / MASTER.md rule (e.g. 'system prompt states X'), "
        "named tool result (e.g. 'web_search returned empty'), "
        + ("named memory entry (e.g. 'memory user-prefers-polish'), " if MEMORY_ENABLED else "")
        + "quoted past message, exact channel rule, "
        "or a picture or video you can see (cite as 'the picture shows X' / 'the video shows X').\n"
        if FINAL_ANSWER_JUSTIFICATION else "RESPONSE RULES:\n"
    )
    + "- Every picture you draw, change or fetch is sent to the user as you make it.\n"
    + (
        "- For any admission of inability (e.g. 'I don't have that data', 'I found nothing'): cite the tool "
        "you ran and what it returned, AND the rule that directs you to inform the user of this. "
        + (
            "Vague justifications ('seemed appropriate', 'no relevant info') will fail review.\n"
            if REVIEWER_ENABLED else "\n"
        )
        if FINAL_ANSWER_JUSTIFICATION else ""
    )
    + (
        "- message: the exact text delivered to the user. " if FINAL_ANSWER_JUSTIFICATION
        else "- message: your final response — the text you write without calling a tool — delivered to the "
        "user verbatim. "
    )
    + "Write ONLY the direct answer — no preamble, "
    "no follow-up offers ('Is there anything else?'), no unsolicited suggestions. "
    "Unless the user explicitly asked for those, leave them out. Narration of what you are doing does not "
    "belong here — it goes in the one-line comment before each tool call. "
    "message reports what you ACTUALLY DID and found; it must never announce or promise work "
    "('Szukam w sieci…', 'zaraz sprawdzę', 'a potem napiszę skrypt'). If an action is still needed, call the "
    "tool FIRST and answer with its result — a message that narrates an action you did not perform this turn "
    + ("is a fabrication and will be rejected. " if REVIEWER_ENABLED else "is a fabrication. ")
    + "message MUST NEVER be empty. Every turn gets an answer — there is no way to stay silent. If you could "
    "not do or find what was asked, say exactly that; if you have only a partial result, deliver it. An "
    "empty message is always a bug, never a choice.\n"
    + (
        "Every response is reviewed. The reviewer verifies that every claim in the message is traceable to a "
        "specific cited source in the justification.\n"
        if REVIEWER_ENABLED else ""
    )
    + "TOOL POLICY: For questions about specific named entities (people, places, organisations, events), "
    "current facts (prices, schedules, availability, rankings), or any knowledge not already in this "
    + ("conversation — if memory_search finds nothing relevant, " if MEMORY_ENABLED else "conversation — ")
    + "call web_search before answering. "
    "Never rely on training knowledge alone for such facts; it may be stale or wrong.\n"
    "ACTION RULE: Any action that requires a tool (editing a file, writing a file, running a command) "
    "MUST be executed via a tool call BEFORE your final Answer. "
    "Never state in your message that you edited, modified, updated, or wrote a file unless "
    "an edit_file or write_file tool result already exists in this turn's conversation."
    + (
        " If the reviewer rejects your Answer for a missing tool call, your very next response "
        "MUST call that tool — simply rewording the claim without calling the tool will be rejected again."
        if REVIEWER_ENABLED else ""
    )
)

_CLASSIFIER_INSTRUCTIONS = (
    "FAST PRE-AGENT CLASSIFIER:\n"
    "Before a message reaches you, every WebSocket message first passes through a fast, local "
    "classification layer (a small Qwen3.5-2B model). It returns structured output with a fixed, "
    "immutable schema: language, response_mode ('immediate' or 'complex'), and for immediate output (text) and "
    "— when tools are configured — an optional tool_call.\n"
    "- complex → the layer sends nothing; the message reaches you normally.\n"
    "- immediate → the layer answers the user directly with `output` and does NOT invoke you this turn; "
    "it still records the turn (user message + reply) in history so you know what was already done. In "
    "immediate mode the layer may also execute a whitelisted MCP tool (e.g. light control) and record a "
    "confirmation of the action in history.\n"
    "The classifier's behaviour is driven SOLELY by its own system prompt — a plain text file at "
    "data/memory/fast_classifier_system.md (same directory as MASTER.md). The file is re-read on every "
    "message, so your edits take effect immediately, without a restart. The output schema is hard-coded "
    "and immutable — do NOT try to change it. To change the fast classifier's behaviour, edit "
    "data/memory/fast_classifier_system.md with your file tools; when the user asks for such a change, "
    "do it that way.\n"
    "If you see a '[FAST CLASSIFIER ERROR: ...]' message in a turn, the layer hit an error (bad output "
    "format, model error, missing prompt file). The user's message still reached you — treat it as a "
    "signal that the classifier's prompt or configuration needs fixing."
)


def build_channel_ctx(channel: str) -> str:
    """Channel + current-datetime note injected ahead of the user's message.

    Built at the dispatch layer (main.on_message / handle_cron) and passed via the
    ``preamble`` parameter, rather than deep inside the turn assembly."""
    now = datetime.now(timezone.utc).astimezone()
    ctx = f"INPUT CHANNEL: {channel}\nCURRENT DATETIME: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}"
    if channel == CRON_CHANNEL:
        # Fires for both `schedule` and `defer_turn` — they share this path. A cron turn breaks
        # before the Answer phase, so anything written as a normal reply goes nowhere: two pings
        # were scheduled, both fired on time, and both vanished without a trace.
        ctx += (
            "\n[SCHEDULED TURN — this turn has NO output channel; it is dedicated to calling tools. "
            "Nothing you write as your reply is delivered to anyone. To actually message or notify "
            "someone, call send_message with the target channel.]"
        )
    return ctx


def _checkpoint_path(channel: str) -> Path:
    # quote() with no safe chars: channel names contain '/' (and base64 group ids '+', '='), and the
    # mapping must stay reversible so startup can tell which channel a file belongs to.
    _HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    return _HISTORY_DIR / f"{quote(channel, safe='')}.jsonl"


class AgentLoop:
    def __init__(
        self,
        llm: LLMClient,
        tool_registry: ToolRegistry,
        memory: MemoryManager,
        ctx: ContextManager,
        channel_manager: WebSocketChannelManager,
        refusal: RefusalHandler | None = None,
    ) -> None:
        self._llm = llm
        self._refusal = refusal or RefusalHandler("off")
        self._rerouting = False  # a rerouted pass is running (see _reroute)
        self._reroute_activity = 0.0  # monotonic time of its last progress line
        self._tool_registry = tool_registry
        self._memory = memory
        self._ctx = ctx
        self._channel_manager = channel_manager
        self._reviewer = Reviewer(llm)
        llm.set_schema_tools(tool_registry.definitions)
        # Histories are per channel, but turns stay serialized across all of them: there is one LLM
        # slot, and interleaved turns would evict each other's prompt cache.
        self._lock = asyncio.Lock()
        self.extra_system_prompt = ""  # the extra tools' system_prompt() (main.py), appended to the system prompt
        self._quick: set[str] = set()  # quick sessions: history in memory only, memory extracted once at the end
        self._warm_next: str | None = None  # the newest channel that connected, still to be warmed
        self._connect_warm: asyncio.Task | None = None
        self._histories: dict[str, list[ChatCompletionMessageParam]] = {}
        self._latest: dict[str, InboundMessage] = {}  # per channel — see previous_replies()
        self._running: dict[str, tuple[list[ChatCompletionMessageParam], int]] = {}  # see _keep_interrupted
        self._foreground_count = 0
        self._foreground_idle = asyncio.Event()
        self._foreground_idle.set()
        self._pending_extract: dict[str, asyncio.Task] = {}  # per channel: a newer turn elsewhere covers nothing
        self._extract_cancel_count: dict[str, int] = {}
        self._pending_warm_reviewer: asyncio.Task | None = None
        self._abstention_line: Any = None

    def attach_abstention_line(self, writer: Any) -> None:
        """Lend the agent the fast classifier's small model to word its abstention line."""
        self._abstention_line = writer

    def _build_system_prompt(self, interim_mode: str | None = None, primary: bool = True) -> str:
        return (
            self._memory.build_system_prompt(interim_mode, primary)
            + "\n\n"
            + _SCHEMA_INSTRUCTIONS
            + "\n\n"
            + _CLASSIFIER_INSTRUCTIONS
            + (f"\n\n{self.extra_system_prompt}" if self.extra_system_prompt else "")
        )

    async def startup(self) -> None:
        """Restore the most recently active channel's history and pre-warm the LLM cache with it."""
        files = sorted(_HISTORY_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        if not files:
            return
        channel = unquote(files[-1].stem)
        try:
            history = self._history(channel)
        except Exception as exc:
            logger.error(f"failed to restore checkpoint of {channel!r} on startup: {exc}")
            return
        if history:
            logger.info(f"♻️ restored {len(history)} messages of {channel!r}, warming cache")
            await self._warm_cache(channel)
            await self._warm_reviewer_cache(channel)

    def previous_replies(self, msg: InboundMessage) -> tuple[list[str], bool]:
        """Everything said in reply to the channel's previous message, and whether that turn is
        over — the fast classifier's context, live even mid-turn. ``msg`` becomes the channel's latest.
        Before any message since startup, the newest reply in history stands in."""
        prev, self._latest[msg.channel] = self._latest.get(msg.channel), msg
        if prev is not None:
            return list(prev.replies), prev.answered
        for m in reversed(self._history(msg.channel)):
            if m.get("role") == "assistant" and not m.get("tool_calls") and isinstance(c := m.get("content"), str) and c:
                return [c], True
        return [], True

    def _history(self, channel: str) -> list[ChatCompletionMessageParam]:
        """The channel's history, read from its checkpoint on first use. Every reader and writer goes
        through here: appending to a channel not yet loaded would make the next save overwrite its file
        with just the new messages."""
        if channel not in self._histories:
            self._histories[channel] = self._restore_checkpoint(channel)
        return self._histories[channel]

    @property
    def busy(self) -> bool:
        """A foreground turn (message or cron) is queued or running."""
        return not self._foreground_idle.is_set()

    # Channel lifecycle (channels.py calls these on a handshake and a disconnect)

    def channel_connected(self, channel: str, options: dict[str, bool]) -> None:
        """A quick session starts as a fresh conversation. Every connect warms the LLM cache for the
        channel's next turn, fire and forget — except a probe's: with one LLM slot, a warm evicts the
        real conversation's cache."""
        if options["probe"]:
            return
        if options["quick_session"]:
            self._quick.add(channel)
            self._histories[channel] = []
            self._latest.pop(channel, None)
        self._warm_next = channel
        if self._connect_warm is None or self._connect_warm.done():
            self._connect_warm = asyncio.create_task(self._connect_warms(), name="warm-on-connect")

    async def _connect_warms(self) -> None:
        """One warm-up at a time; channels that connect meanwhile collapse into the newest of them
        (signal-bridge reconnects all its channels at once)."""
        while (channel := self._warm_next) is not None:
            self._warm_next = None
            await self._foreground_idle.wait()
            await self._warm_cache(channel)

    def channel_disconnected(self, channel: str, options: dict[str, bool]) -> None:
        if options["quick_session"]:
            asyncio.create_task(self._close_quick_session(channel), name="quick-session-close")

    async def _close_quick_session(self, channel: str) -> None:
        """The session's only memory extraction, after its last turn; then it is archived and dropped."""
        async with self._lock:
            pass  # a turn of this session still queued or running finishes first
        if MEMORY_ENABLED and self._histories.get(channel):
            await self._run_extract_memories(channel)
        self._archive_checkpoint(channel)
        self._histories.pop(channel, None)
        self._latest.pop(channel, None)
        self._quick.discard(channel)
        logger.info(f"⚡ quick session {channel!r} closed")

    # Public entry points

    async def handle_message(self, msg: InboundMessage, preamble: str | None = None) -> None:
        logger.info(f"🔒 acquiring session lock for {msg.channel!r}")
        self._foreground_count += 1
        self._foreground_idle.clear()
        started = False
        try:
            async with self._lock:
                started = True
                await self._process(msg, preamble)
        except asyncio.CancelledError:
            # channels.py cancels a turn on a newer message with "interrupt" (or STOP) or when a quick
            # session closes. The next turn continues from where this one landed, with no note about it.
            if started and msg.channel in self._running:
                self._keep_interrupted(msg.channel, *self._running[msg.channel])
            raise
        finally:
            self._running.pop(msg.channel, None)
            msg.answered = True
            self._foreground_count -= 1
            if self._foreground_count == 0:
                self._foreground_idle.set()

    async def record_immediate(self, msg: InboundMessage, output: str, delivered: bool = False) -> None:
        """Fast-path answer from the pre-agent classifier: deliver ``output`` to the
        channel (unless the caller already ``delivered`` it) and record the turn (user
        message + answer) into history WITHOUT invoking the main model, so the next full
        turn sees what was already done.

        Delivery happens first: if it fails, this raises before any history is written,
        letting the caller fall back to the full agent cleanly with no partial state."""
        if not delivered and msg.channel != CRON_CHANNEL:
            await self._channel_manager.send_full_msg(msg.channel, output)
        async with self._lock:
            history = self._history(msg.channel)
            user_msg = ChatCompletionUserMessageParam(role="user", content=_persist_user_content(msg))
            assistant_msg = ChatCompletionAssistantMessageParam(role="assistant", content=output)
            history.append(user_msg)
            history.append(assistant_msg)
            self._append_to_checkpoint(msg.channel, user_msg)
            self._append_to_checkpoint(msg.channel, assistant_msg)

    async def handle_cron(self, job: CronJob) -> None:
        synthetic = InboundMessage(channel=CRON_CHANNEL, text=job.message, timestamp=0)
        self._foreground_count += 1
        self._foreground_idle.clear()
        try:
            async with self._lock:
                await self._process(synthetic, build_channel_ctx(CRON_CHANNEL))
        finally:
            self._foreground_count -= 1
            if self._foreground_count == 0:
                self._foreground_idle.set()

    async def _process(self, msg: InboundMessage, preamble: str | None = None) -> None:
        """Run one full agent turn: LLM call, tool loop, checkpoint, memory extraction. A turn declined in
        reroute mode (refusal.py) then runs again, whole, on the secondary model."""
        if await self._process_inner(msg, preamble) and msg.channel != CRON_CHANNEL:
            await self._reroute(msg)

    async def _reroute(self, msg: InboundMessage) -> None:
        """The declined turn again on llm.secondary (refusal.py): all tools, until its answer, progress lines
        always on. Given up, with a short notice, after idle_timeout_s without a progress line (each one
        resets the clock; the first one has to come within it, server start and prompt reading included)."""
        ch, timeout, llm = msg.channel, self._refusal.idle_timeout_s, self._refusal.secondary_llm()
        logger.info(f"🔀 rerouting the declined turn on {ch!r} to {self._refusal.secondary_cfg.model}")
        # The declined reply's end frame stopped the typing indicator; the secondary reads the whole history
        # before its first word, so typing restarts now (an empty chunk), not at its first progress line.
        try:
            await self._channel_manager.send_chunk(ch, "")
        except Exception as exc:
            logger.warning(f"typing signal to {ch!r} failed: {exc}")

        async def run() -> None:
            if getattr(llm, "n_ctx", None) is None:
                await llm.fetch_context_window()   # waits for the server: the idle timeout bounds it
            await self._process_inner(msg, None, reroute_llm=llm)

        self._reroute_activity = time.monotonic()
        self._rerouting = True
        task = asyncio.create_task(run(), name="reroute")
        notice = ""
        try:
            while not task.done():
                idle = time.monotonic() - self._reroute_activity
                if idle >= timeout:
                    task.cancel()
                    logger.error(f"🔀 rerouted pass on {ch!r} gave no progress line for {idle:.0f} s, given up")
                    notice = "(The second model did not answer in time.)"
                    break
                await asyncio.wait({task}, timeout=timeout - idle)
            if task.done() and not task.cancelled() and (exc := task.exception()) is not None:
                logger.error(f"🔀 rerouted pass on {ch!r} failed: {exc!r}")
                notice = "(The second model is unavailable right now.)"
        except asyncio.CancelledError:
            # STOP (or an interrupting message) while the secondary works: the turn goes back to the primary,
            # whose reply, stored flagged as declined, becomes the turn's plain answer again
            for m in reversed(self._history(ch)):
                if m.get("role") == "assistant" and not m.get(REROUTED_KEY) and is_declined(m):  # type: ignore[arg-type]
                    m["content"] = unflag(str(m["content"]))
                    self._save_checkpoint(ch)
                    logger.info(f"🔀 rerouted pass on {ch!r} stopped: the turn goes back to the primary (unflagged)")
                    break
            raise
        finally:
            if not task.done():
                task.cancel()   # the user turn itself was cancelled (STOP, interrupt)
            self._rerouting = False
        if notice:
            try:
                await self._channel_manager.send_full_msg(ch, notice)
            except Exception as exc:
                logger.warning(f"🔀 notice to {ch!r} skipped: {exc}")

    async def _process_inner(
        self, msg: InboundMessage, preamble: str | None = None, reroute_llm: LLMClient | None = None
    ) -> bool:
        """One pass of a turn. -> whether it was declined and should be rerouted. reroute_llm: this is the
        rerouted pass (see _reroute): that model, secondary_view of the stored turn as context, its work
        stored flagged for its own later passes only."""
        llm = reroute_llm or self._llm
        rerouting = reroute_llm is not None
        # what the model sees of the turn's messages: never the other model's part (refusal.py)
        view = secondary_view if rerouting else primary_view
        # Assemble turn messages, starting with the system prompt
        messages: list[ChatCompletionMessageParam] = [
            ChatCompletionSystemMessageParam(
                role="system",
                content=self._build_system_prompt("on", primary=False) if rerouting else self._build_system_prompt(),
            )
        ]

        try:
            history = self._history(msg.channel)
        except Exception as exc:
            logger.warning(err := f"failed to restore checkpoint of {msg.channel!r}: {exc}")
            messages.append(
                ChatCompletionUserMessageParam(
                    role="user",
                    content=f"[{SYSERR} — running turn with empty history ({err})]",
                )
            )
            history = self._histories[msg.channel] = []
        if rerouting:
            # the declined pass stored this turn's note, request and work
            messages.extend(history)
        else:
            # The whole history, the secondary's flagged work included, so persisting messages keeps it;
            # what each model sees is filtered at the call (view, below).
            messages.extend(history)

            # Pre-message note built by the dispatch layer (main.on_message / handle_cron): channel +
            # datetime context, plus any fast-classifier error. A user note because system role isn't
            # allowed mid-conversation. It is persisted with the turn — history is built from `messages`
            # below — so past turns keep their timestamps (and any classifier error).
            if preamble:
                messages.append(ChatCompletionUserMessageParam(role="user", content=preamble))

            # Images are written to disk here and referenced by marker; raises before any history is
            # touched, so a failed write leaves no partial state.
            user_msg = ChatCompletionUserMessageParam(role="user", content=_persist_user_content(msg))
            messages.append(user_msg)

            # Archive inbound message immediately so it survives any mid-turn failure
            history.append(user_msg)
            self._append_to_checkpoint(msg.channel, user_msg)
            self._running[msg.channel] = (messages, len(messages))
        reroute_wanted = False
        media: list[dict] = []  # this pass's pictures and sounds as attachments, for send_message(attach_media)
        TURN_MEDIA.set(media)
        if rerouting:
            # right before the turn's request (its newest user message); never stored: only what follows
            # context_len is, and of that only assistant and tool messages
            last = max(i for i, m in enumerate(messages) if m.get("role") == "user"
                       and not str(m.get("content")).startswith(MEMORY_NOTE_PREFIX))
            messages.insert(last, ChatCompletionUserMessageParam(role="user", content=REROUTE_META))
        context_len = len(messages)  # what this pass adds starts here

        # Tool execution loop
        iterations = 0
        llm_ok = False
        turn_delivered = False
        typing_signaled = False
        review_rejections = 0
        review_start_idx = -1  # index in messages where first Answer was appended
        review_accepted = False
        call_counts: dict[str, int] = {}  # identical tool calls this turn — see _REPEATED_CALL_LIMIT
        tool_counts: dict[str, int] = {}  # calls per tool NAME this turn (reporting only)
        seen_interims: set[str] = set()  # interim lines already delivered this turn (dedup)
        # progress lines this turn, decided at its first tool step; always on in a rerouted pass
        interim_on: bool | None = True if rerouting else None
        reel: list[str] = []  # markers for pictures made this turn; edit_image replaces its source

        while iterations < _MAX_TOOL_ITERATIONS:
            iterations += 1

            # Phase 1: tool-capable call (no response_model/response_format — lets model call tools freely)
            logger.info(f"🤖 LLM call start (iter={iterations}, msgs={len(messages)})")
            seen = view(messages)  # type: ignore[arg-type]
            response = await llm.chat(_with_images(seen, reel), tools=self._tool_registry.definitions)
            if not rerouting:  # the context size that triggers compaction is the primary model's
                self._ctx.update(response)

            if response.finish_reason != "error":
                llm_ok = True
            if response.finish_reason == "error":
                logger.error(err := f"LLM error: {response.error or 'unknown'}")
                messages.append(
                    ChatCompletionUserMessageParam(
                        role="user", content=f"[{SYSERR} — no response generated this turn ({err})]"
                    )
                )
                break

            if response.tool_calls:
                # Build assistant message with tool_calls and append to history
                # Progress lines (tools.interim_messages): "on" delivers them, "off" never does, "auto"
                # (default) only when the model opts in with PROGRESS_MARKER at the start of the first
                # tool step of the turn; the prompt allows that only when the user asked for commentary.
                content = response.content or ""
                if interim_on is None:
                    mode = self._memory.interim_mode
                    interim_on = content.lstrip().startswith(PROGRESS_MARKER) if mode == "auto" else mode == "on"
                    logger.info(f"progress lines this turn: {interim_on} (mode {mode})")
                content = content.replace(PROGRESS_MARKER, "").strip()
                tool_content = content
                if len(tool_content) > MAX_STORED_MSG_CHARS:
                    tool_content = tool_content[:MAX_STORED_MSG_CHARS] + "… [truncated]"
                assistant_msg = ChatCompletionAssistantMessageParam(role="assistant", content=tool_content)
                tool_call_list: list[ChatCompletionMessageToolCallParam] = []
                for tc in response.tool_calls:
                    try:
                        args_json = json.dumps(tc.arguments)
                    except (TypeError, ValueError) as exc:
                        logger.error(f"failed to serialize arguments for tool {tc.name!r}: {exc}")
                        args_json = "{}"
                    tool_call_list.append(
                        ChatCompletionMessageToolCallParam(
                            id=tc.id, type="function", function={"name": tc.name, "arguments": args_json}
                        )
                    )
                assistant_msg["tool_calls"] = tool_call_list
                messages.append(assistant_msg)

                if iterations == _MAX_TOOL_ITERATIONS:
                    # Synthesize error responses so tool_calls are not orphaned in history.
                    logger.warning(f"tool iteration limit ({_MAX_TOOL_ITERATIONS}) reached — skipping final tool calls")
                    for tc in response.tool_calls:
                        messages.append(
                            ChatCompletionToolMessageParam(
                                role="tool",
                                tool_call_id=tc.id,
                                content=f"error: tool iteration limit ({_MAX_TOOL_ITERATIONS}) reached — not executed",
                            )
                        )
                    break

                # Prose the model emits alongside tool calls is addressed to the user ("checking
                # which lights are on…"), so deliver it now — before the tools run, which is the
                # only moment it is still useful. Deliberately NOT setting turn_delivered: the
                # answer is still outstanding, so the safety net below must stay armed.
                interim = content
                if interim and not _is_narration(interim):
                    logger.warning(f"🚫 interim looks like a leaked Answer, not sent: {interim[:120]!r}")
                elif interim and interim_on and msg.channel != CRON_CHANNEL:
                    preview = interim[:120] + ("…" if len(interim) > 120 else "")
                    # Every interim is a real Signal message. A flailing turn repeats the same line
                    # on each tool call, which spammed a group with four identical messages — send
                    # each distinct line at most once per turn.
                    key = " ".join(interim.split()).casefold()
                    if key in seen_interims:
                        logger.info(f"🔇 suppressed duplicate interim to {msg.channel!r}: {preview!r}")
                    else:
                        seen_interims.add(key)
                        logger.info(f"📤 delivering interim to {msg.channel!r}: {preview!r}")
                        if rerouting:
                            self._reroute_activity = time.monotonic()  # resets the idle timeout (_reroute)
                        try:
                            await self._channel_manager.send_full_msg(msg.channel, interim, interim=True)
                            msg.replies.append(interim)
                        except Exception as exc:
                            logger.warning(f"interim delivery to {msg.channel!r} skipped: {exc}")
                elif interim and msg.channel != CRON_CHANNEL:
                    logger.info(f"interim not delivered, progress lines off this turn: {interim[:120]!r}")

                if msg.channel != CRON_CHANNEL:
                    try:
                        # the model's own arguments, before they run (a voice front end tells what is checked)
                        await self._channel_manager.tool_calls(
                            msg.channel, [{"name": tc.name, "arguments": tc.arguments} for tc in response.tool_calls])
                    except Exception as exc:
                        logger.warning(f"tool calls to {msg.channel!r} not reported: {exc}")
                    try:
                        await self._channel_manager.send_chunk(msg.channel, "")
                        typing_signaled = True
                    except Exception as exc:
                        logger.warning(f"typing signal to {msg.channel!r} failed: {exc}")
                for tc in response.tool_calls:
                    def _trunc(v: object, n: int = 30) -> str:
                        s = json.dumps(v) if not isinstance(v, str) else v
                        return s if len(s) <= n else s[:n] + "..."
                    # Signature over the model's OWN arguments, taken BEFORE injection: an injected
                    # source is not a choice it made, and it necessarily differs on every chained
                    # edit because each edit replaces the reel top with its own output. Counting it
                    # made _REPEATED_CALL_LIMIT unreachable for edit_image — the same instruction
                    # ran three times and all three pictures were sent to the user.
                    sig = f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True, default=str)}"
                    if is_edit := (tc.name.rsplit("__", 1)[-1] == EDIT_IMAGE_TOOL):
                        # Overwrite unconditionally: `definitions` hides this parameter from the
                        # model, so any value present is imitation of old history rather than a
                        # choice it gets to make.
                        tc.arguments = {**(tc.arguments or {}), "image_filename": _newest_image(reel, messages)}
                    args_preview = "{" + ", ".join(f"{k}: {_trunc(v)}" for k, v in (tc.arguments or {}).items()) + "}"
                    logger.info(f"🔧 tool call: {tc.name!r} args={args_preview}")
                    call_counts[sig] = call_counts.get(sig, 0) + 1
                    tool_counts[tc.name] = tool_counts.get(tc.name, 0) + 1
                    if call_counts[sig] > _REPEATED_CALL_LIMIT:
                        # Observed live: 13 consecutive identical write_file calls creating a Python
                        # "runner" script, narrating "I'll run it" each time and never calling run_command.
                        # Repeating a call that already succeeded cannot make progress — say so.
                        logger.warning(f"🔁 blocked repeat #{call_counts[sig]} of {tc.name!r} — same arguments")
                        result = (
                            f"error: you already called {tc.name} with these exact arguments "
                            f"{call_counts[sig] - 1} time(s) this turn, so calling it again changes "
                            "nothing. If that work is done, write your answer; otherwise use a "
                            "DIFFERENT tool or different arguments."
                            # Scoped to the tool it is about. As a blanket sentence it reached every
                            # refusal — an agent told to stop re-editing a picture was lectured about
                            # `python draw_square.py`.
                            + (
                                " Note write_file only saves a file, it never executes it — running "
                                "something is run_command (e.g. `python draw_square.py`)."
                                if tc.name.rsplit("__", 1)[-1] == "write_file"
                                else ""
                            )
                        )
                    elif is_edit and not tc.arguments["image_filename"]:
                        result = (
                            "error: there is no picture to change. Draw one with generate_image, or find "
                            "one with image_search and download_image."
                        )
                    else:
                        result = await self._tool_registry.execute(tc.name, tc.arguments, msg.channel)
                        if tc.name == "send_message" and result.startswith(f"sent to {tc.arguments.get('channel')}"):
                            note = result.partition(" with ")[2]  # "N attachment(s)", when media went along
                            sent_text = tc.arguments["text"] + (f" [+{note}]" if note else "")
                            self._record_sent(tc.arguments["channel"], sent_text)
                    if _IMAGE_MARKER.match(marker := result.split("\n", 1)[0]):
                        # A tool that returns a picture returns it to the USER — there is no
                        # attachments field any more. Sending it here, on its own, is also the only
                        # sign of life during a 30-60s generate.
                        if is_edit and reel:
                            reel[-1] = marker  # the change replaces its source rather than joining it
                        else:
                            reel.append(marker)
                        del reel[:-MAX_REEL_IMAGES]  # older ones stay sent, just not in context
                        if _deliverable(marker):
                            if is_edit and media:
                                media[-1:] = _load_attachments([marker])
                            else:
                                media.extend(_load_attachments([marker]))
                        if not _deliverable(marker):
                            logger.warning(f"picture cannot be sent, context only: {marker}")
                            result += "\n(this picture could not be sent to the user)"
                        elif msg.channel == CRON_CHANNEL:
                            result += f"\n{_CRON_MEDIA_NOTE}"
                        else:
                            logger.info(f"🖼️ delivering picture to {msg.channel!r}: {marker}")
                            try:
                                await self._channel_manager.send_full_msg(msg.channel, "", _load_attachments([marker]))
                            except Exception as exc:
                                logger.warning(f"picture delivery to {msg.channel!r} skipped: {exc}")
                    elif am := _AUDIO_MARKER.match(result.split("\n", 1)[0]):
                        result = await self._deliver_sound(msg.channel, am, result.partition("\n")[2], media)
                    messages.append(ChatCompletionToolMessageParam(role="tool", tool_call_id=tc.id, content=result))
                continue

            # No tool calls — Phase 2: structured call (response_format enforced, no real tools)
            if msg.channel == CRON_CHANNEL:
                # A cron turn cannot auto-reply, so if it also never called a tool it did nothing at
                # all. That is how two scheduled pings fired on time and reached nobody, silently.
                if iterations == 1:
                    logger.warning(
                        f"⏰ scheduled turn ended without any tool call — nothing was delivered "
                        f"(note: {_request_preview(msg.text, 120)!r})"
                    )
                break

            if FINAL_ANSWER_JUSTIFICATION:
                struct_msgs: list[ChatCompletionMessageParam] = list(view(messages))  # type: ignore[arg-type]
                if response.content:
                    struct_msgs.append(ChatCompletionAssistantMessageParam(role="assistant", content=response.content))
                struct_msgs.append(
                    ChatCompletionUserMessageParam(
                        role="user",
                        content=(
                            f"The request you must answer NOW is: {_request_preview(msg.text)}\n"
                            "The conversation above is context; its earlier requests are already answered.\n"
                            "Produce your Answer as a JSON object: justification (str), message (str). "
                            "message must never be empty — every turn gets an answer. "
                            "IMPORTANT: if this task required a file edit or other tool action that has NOT yet been "
                            "performed in this turn, do NOT claim it in message — call the tool first."
                            # Without this the model writes "I cannot send pictures" in the same turn the
                            # user is already looking at one it made.
                            + (
                                f" The {len(reel)} picture(s) you made this turn have already been sent — write "
                                "the message as if the user is looking at them."
                                if reel
                                else ""
                            )
                        ),
                    )
                )
                struct_resp = await llm.chat(
                    _with_images(struct_msgs, reel), response_model=Answer, enable_thinking=_ANSWER_THINKING
                )
                initial_answer: Answer | None = struct_resp.parsed if isinstance(struct_resp.parsed, Answer) else None
            else:
                # No second call: the text of this tool-less response is the reply.
                struct_resp = response
                initial_answer = Answer(justification="", message=response.content or "")
            if initial_answer is not None:
                raw_preview = initial_answer.message[:200] + ("…" if len(initial_answer.message) > 200 else "")
                logger.info(f"🗒️ agent answer (pre-review): msg={raw_preview!r}")

            if initial_answer is None:
                logger.warning(f"parse failure on {msg.channel!r} (iter={iterations}), retrying")
                if response.content:
                    messages.append(ChatCompletionAssistantMessageParam(role="assistant", content=response.content))
                messages.append(
                    ChatCompletionUserMessageParam(
                        role="user",
                        content=f"[{SYSERR} — your response did not parse as a valid Answer. "
                        "Retry with a valid JSON object: justification (str), message (str).]",
                    )
                )
                continue

            initial_content = initial_answer.message
            if len(initial_content) > MAX_STORED_MSG_CHARS:
                logger.warning(f"response truncated ({len(initial_content)} chars)")
                initial_content = initial_content[:MAX_STORED_MSG_CHARS] + "… [truncated]"
            assistant_msg = ChatCompletionAssistantMessageParam(role="assistant", content=initial_content)

            if not typing_signaled:
                try:
                    await self._channel_manager.send_chunk(msg.channel, "")
                    typing_signaled = True
                except Exception as exc:
                    logger.warning(f"typing signal to {msg.channel!r} failed: {exc}")

            truncated = struct_resp.finish_reason == "length"
            if not initial_answer.message.strip():
                review = Review(
                    is_correct=False,
                    to_be_fixed=[
                        "message is empty. Every turn must deliver an answer — write one. If you could not "
                        "do or find what was asked, say exactly that."
                        + (" Your answer was cut off at the output token limit before message." if truncated else "")
                    ],
                )
            elif not REVIEWER_ENABLED:
                review = Review(is_correct=True, to_be_fixed=[])  # no second pass: the answer goes out as is
            else:
                # The reviewer sees the pictures too. Denied the evidence it does not abstain — it
                # falls back on "the claimed tool call is missing" and rejects correct descriptions.
                # These are already delivered, so it judges the text against them; it cannot unsend.
                review = await self._reviewer.run_review(
                    _with_images(view(messages), reel),  # type: ignore[arg-type]
                    assistant_msg,
                    initial_answer.justification,
                    attachment_parts=_expand_markers("\n".join(reel)) if reel else None,
                    current_request=msg.text,
                    called_tool_names=sorted(tool_counts.keys()) or None,
                    truncated=truncated,
                )

            if review_start_idx < 0:
                review_start_idx = len(messages)
            messages.append(assistant_msg)

            if review.is_correct:
                review_accepted = True
                just_preview = initial_answer.justification[:200] + ("…" if len(initial_answer.justification) > 200 else "")
                verdict = f"review passed (attempt {review_rejections + 1})" if REVIEWER_ENABLED else "reviewer off"
                logger.info(f"✅ {verdict} justification={just_preview!r}")
                # An empty message is rejected before review, so an accepted answer always delivers.
                # A refusal is tagged by code, not the model, here and in assistant_msg (the history entry)
                out, declined = self._refusal.tag(
                    initial_answer.message, assistant_msg, msg.channel  # type: ignore[arg-type]
                )
                preview = out[:120] + ("…" if len(out) > 120 else "")
                what = "🔀 rerouted reply" if rerouting else "📤 delivering"
                logger.info(f"{what} to {msg.channel!r}: {preview!r}")
                try:
                    # Text only: every picture went out on its own the moment the tool made it.
                    await self._channel_manager.send_full_msg(msg.channel, out)
                    msg.replies.append(out)
                    turn_delivered = True
                except Exception as exc:
                    logger.warning(f"delivery to {msg.channel!r} skipped: {exc}")
                # a rerouted pass that declines too is only flagged: one reroute per turn
                reroute_wanted = declined and self._refusal.mode == "reroute" and not rerouting
                break

            review_rejections += 1
            reviewer_content = "[REVIEW — is_correct=False]"
            if review.to_be_fixed:
                reviewer_content += "\n" + "\n".join(f"- {p}" for p in review.to_be_fixed)
            # Only demand a tool call when the rejection actually asked for one. Appending it
            # unconditionally made the model re-run the same write_file+shell on every rejection,
            # burning all four retries without ever addressing what the reviewer objected to.
            fixes_text = " ".join(review.to_be_fixed).lower()
            tool_clause = ""
            if any(t in fixes_text for t in ("edit_file", "write_file", "run_command", "tool call", "tool result")):
                tool_clause = (
                    "The rejection cites a tool: you MUST call that tool in your very next response — "
                    "do NOT reword the claim without executing the action first. "
                )
            reviewer_content += (
                "\nRetry. " + tool_clause + "Address exactly what the rejection listed; do not redo work that "
                "already succeeded. "
                + ("Both fields required: justification (str), message (str), and message MUST be "
                   if FINAL_ANSWER_JUSTIFICATION else "Your reply MUST be ")
                + "non-empty — the user is waiting for a response. Fix the specific problem and answer."
            )
            logger.info(f"❌ review rejected (attempt {review_rejections}/{MAX_NEGATIVE_REVIEWS}): {review.to_be_fixed}")
            messages.append(ChatCompletionUserMessageParam(role="user", content=reviewer_content))

            if review_rejections >= MAX_NEGATIVE_REVIEWS:
                logger.warning(f"🚫 max negative reviews ({MAX_NEGATIVE_REVIEWS}) reached, suppressing reply")
                self._reviewer.archive_trail(messages[review_start_idx:])
                fallback = await self._abstention_line(msg.text)
                logger.warning(f"sending fallback to {msg.channel!r}: {fallback!r}")
                msg.replies.append(fallback)
                try:
                    await self._channel_manager.send_full_msg(msg.channel, fallback)
                except Exception as exc:
                    logger.warning(f"fallback delivery to {msg.channel!r} skipped: {exc}")
                turn_delivered = True
                break

            continue  # reviewer rejected — agent gets full next iteration with tools available

        # Safety net: if the loop exhausted retries on parse failures, client is still waiting
        if not turn_delivered and msg.channel != CRON_CHANNEL:
            fallback = await self._abstention_line(msg.text)
            logger.warning(f"parse retries exhausted on {msg.channel!r}, sending fallback: {fallback!r}")
            msg.replies.append(fallback)
            try:
                await self._channel_manager.send_full_msg(msg.channel, fallback)
            except Exception as exc:
                logger.warning(f"parse-exhaustion fallback delivery to {msg.channel!r} skipped: {exc}")

        if rerouting:
            # Its work and answer go to history flagged, for the secondary's later passes only (primary_view
            # drops them); no compaction or memory extraction. The pass's own notes (parse retries) are dropped.
            done = [{**m, REROUTED_KEY: True} for m in messages[context_len:] if m.get("role") in ("assistant", "tool")]
            self._history(msg.channel).extend(done)  # type: ignore[arg-type]
            for m in done:
                self._append_to_checkpoint(msg.channel, m)  # type: ignore[arg-type]
            return False

        # Persist turn to session history.
        # Strip the review trial — the rejected Answer attempts and the reviewer's feedback — but
        # KEEP the work done during it. The agent typically only calls its tools after a rejection,
        # so discarding everything past the first Answer erased the tool call that the accepted
        # answer rests on: 25 pictures were produced while history remembered one. History is
        # few-shot context, so a run of answers claiming work with no tool call behind them teaches
        # both the agent and the reviewer that this is the normal, accepted shape — which is how
        # check (4) stopped firing. Tool results directly follow their assistant message, so
        # filtering by shape keeps each call paired with its results.
        ch = msg.channel
        if review_start_idx >= 0:
            pre_review = messages[1:review_start_idx] + [
                m
                for m in messages[review_start_idx:]
                if m.get("role") == "tool" or (m.get("role") == "assistant" and m.get("tool_calls"))
            ]
            if not review_accepted:
                review_outcome: list[ChatCompletionMessageParam] = [
                    ChatCompletionUserMessageParam(
                        role="user",
                        content=f"[REPLY SUPPRESSED — reviewer rejected after {review_rejections} attempt(s)]",
                    )
                ]
            else:
                final_msg = next(
                    (
                        m
                        for m in reversed(messages[review_start_idx:])
                        if m.get("role") == "assistant" and not m.get("tool_calls")
                    ),
                    None,
                )
                review_outcome = [final_msg] if final_msg else []
            self._histories[ch] = pre_review + review_outcome
        else:
            self._histories[ch] = messages[1:]
        self._save_checkpoint(ch)
        self._running.pop(ch, None)  # committed: a cancel from here on must not trim it

        # Fire-and-forget: compact history and extract memories (skip if LLM was down this turn)
        if llm_ok:
            asyncio.create_task(self._compact_session(ch), name="compact")
        if llm_ok and ch != CRON_CHANNEL:
            if self._pending_warm_reviewer and not self._pending_warm_reviewer.done():
                self._pending_warm_reviewer.cancel()
            self._pending_warm_reviewer = asyncio.create_task(self._warm_reviewer_cache(ch), name="warm-reviewer-cache")

        # Coalesce extraction tasks per channel. On cap hit, bypass the task system entirely and
        # await extraction directly — session lock is still held, so all new turns queue
        # behind us until it completes. No cancellation possible.
        if llm_ok and MEMORY_ENABLED and ch not in self._quick:  # a quick session extracts once, when it closes
            pending = self._pending_extract.pop(ch, None)
            if pending and not pending.done():
                count = self._extract_cancel_count[ch] = self._extract_cancel_count.get(ch, 0) + 1
                pending.cancel()
                if count >= _MAX_EXTRACT_CANCELS:
                    logger.info(
                        f"extract cap reached after {count} deferrals, "
                        "blocking turn release until extraction completes"
                    )
                    self._extract_cancel_count[ch] = 0
                    await self._run_extract_memories(ch, force=True)
                else:
                    logger.info(f"extract deferred (deferral #{count}), new turn took priority")
                    self._pending_extract[ch] = asyncio.create_task(self._run_extract_memories(ch), name="extract")
            else:
                self._extract_cancel_count[ch] = 0
                self._pending_extract[ch] = asyncio.create_task(self._run_extract_memories(ch), name="extract")
        return reroute_wanted

    async def _deliver_sound(self, channel: str, marker: re.Match, rest: str, media: list[dict]) -> str:
        """A tool's sound goes to the user the moment it is made, like a picture: an attachment the client
        renders if it can (signal-bridge attaches the file, a voice front end plays it). The model cannot
        hear it and a filename is transport, so the tool result it reads says only whether it was sent.
        It also joins the turn's media, for send_message(attach_media)."""
        path = IMAGES_DIR / Path(marker.group(1)).name   # basename only, as for pictures
        sent = False
        if not (path.is_file() and path.stat().st_size <= OUTBOUND_IMAGES_MAX_TOTAL_BYTES):
            return f"{rest.strip()}\n(this sound could not be sent to the user)".strip()
        attachment = {"mime": marker.group(2), "data": base64.b64encode(path.read_bytes()).decode("ascii"),
                      "name": path.name}
        media.append(attachment)
        if channel == CRON_CHANNEL:
            return f"{rest.strip()}\n{_CRON_MEDIA_NOTE}".strip()
        logger.info(f"🔊 delivering sound to {channel!r}: {path.name}")
        try:
            await self._channel_manager.send_full_msg(channel, "", [attachment])
            sent = True
        except Exception as exc:
            logger.warning(f"sound delivery to {channel!r} skipped: {exc}")
        note = "(the sound was sent to the user)" if sent else "(this sound could not be sent to the user)"
        return f"{rest.strip()}\n{note}".strip()

    def _record_sent(self, channel: str, text: str) -> None:
        """A send_message delivery belongs to the target channel's conversation: without it, a reply
        there ("done", "thanks") answers a message that channel's history never saw."""
        try:
            history = self._history(channel)
        except Exception as exc:
            logger.error(f"message sent to {channel!r} not recorded in its history: {exc}")
            return
        sent = ChatCompletionAssistantMessageParam(role="assistant", content=text)
        if self._rerouting:
            sent[REROUTED_KEY] = True  # type: ignore[typeddict-unknown-key]  # the secondary's, hidden from the primary
        history.append(sent)
        self._append_to_checkpoint(channel, sent)

    # Checkpoint

    def _keep_interrupted(self, channel: str, messages: list[ChatCompletionMessageParam], start: int) -> None:
        """An interrupted turn becomes history as far as it got: its request and the tool calls that
        returned. Drafts and the turn's own notes (parse retries, reviewer feedback) were never seen by
        the user and are dropped; so are tool calls cut off before their result."""
        done = {m["tool_call_id"] for m in messages[start:] if m.get("role") == "tool"}
        kept: list[ChatCompletionMessageParam] = []
        for m in messages[start:]:
            if m.get("role") == "tool":
                kept.append(m)
            elif m.get("role") == "assistant" and m.get("tool_calls"):
                if calls := [tc for tc in m["tool_calls"] if tc["id"] in done]:
                    kept.append({**m, "tool_calls": calls})
        self._histories[channel] = messages[1:start] + kept
        self._save_checkpoint(channel)

    def _save_checkpoint(self, channel: str) -> None:
        if channel in self._quick:
            return  # in memory only: never restored, archived when it closes
        try:
            _checkpoint_path(channel).write_text("\n".join(json.dumps(m) for m in self._histories[channel]) + "\n")
        except Exception as exc:
            logger.error(f"failed to save checkpoint of {channel!r}: {exc}")

    def _restore_checkpoint(self, channel: str) -> list[ChatCompletionMessageParam]:
        path = _checkpoint_path(channel)
        if not path.exists():
            return []
        entries = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
                content = msg.get("content")
                if isinstance(content, str) and len(content) > MAX_STORED_MSG_CHARS:
                    logger.warning(f"checkpoint: truncating oversized {msg.get('role')} message ({len(content)} chars)")
                    msg["content"] = content[:MAX_STORED_MSG_CHARS] + "… [truncated]"
                entries.append(msg)
            except json.JSONDecodeError as exc:
                logger.warning(f"skipping corrupted checkpoint line: {exc}")
        return entries

    def _append_to_checkpoint(self, channel: str, msg: ChatCompletionMessageParam) -> None:
        if channel in self._quick:
            return
        try:
            with open(_checkpoint_path(channel), "a") as f:
                f.write(json.dumps(msg) + "\n")
        except Exception as exc:
            logger.error(f"failed to append to checkpoint of {channel!r}: {exc}")

    async def _compact_session(self, channel: str) -> None:
        if not self._ctx.should_compact(len(self._histories[channel])):
            return
        async with self._lock:
            # Cancel inside the lock so no new turn can slip in and create a replacement
            # extract task between the cancellation and the start of flush_memories.
            pending = self._pending_extract.pop(channel, None)
            if pending and not pending.done():
                pending.cancel()
                self._extract_cancel_count[channel] = 0
                logger.info("🗜️ extract task cancelled: compaction flush covers it")
            self._archive_checkpoint(channel)
            # the primary's view only: rerouted work is not summarised into its history (and is dropped by it)
            self._histories[channel] = await self._ctx.compact(
                primary_view(self._histories[channel]),  # type: ignore[arg-type]
                self._llm,
                memory_flush_fn=self._memory.flush_memories,
            )
            self._save_checkpoint(channel)
        # pre-warm the LLM cache with the compacted history
        asyncio.create_task(self._warm_cache(channel), name="warm-cache")
        if self._pending_warm_reviewer and not self._pending_warm_reviewer.done():
            self._pending_warm_reviewer.cancel()
        self._pending_warm_reviewer = asyncio.create_task(self._warm_reviewer_cache(channel), name="warm-reviewer-cache")

    async def _warm_cache(self, channel: str) -> None:
        """Prefill the LLM cache with current history. Matches _process() message format."""
        try:
            messages: list[ChatCompletionMessageParam] = [
                ChatCompletionSystemMessageParam(
                    role="system",
                    content=self._build_system_prompt(),
                ),
                *primary_view(self._history(channel)),  # type: ignore[arg-type]
                ChatCompletionUserMessageParam(role="user", content="INPUT CHANNEL: warmup"),
                ChatCompletionUserMessageParam(role="user", content="."),
            ]
            logger.info(f"🔥 warming agent cache for {channel!r} ({len(messages)} msgs)")
            # must expand images too, or the warmed prefix diverges from the real turn's
            await self._llm.chat(_with_images(messages), tools=self._tool_registry.definitions, max_tokens=1)
            logger.info("✅ agent cache warmed")
        except Exception as exc:
            logger.error(f"agent cache warm-up failed: {exc}")

    async def _warm_reviewer_cache(self, channel: str) -> None:
        """Prefill the reviewer KV cache with the channel's history prefix."""
        if not REVIEWER_ENABLED:
            return  # no reviewer, nothing to warm: these were 15-20k-token prefills on the shared slot
        try:
            if not self._foreground_idle.is_set():
                logger.info("⏳ reviewer cache warm-up: waiting for foreground idle")
            await self._foreground_idle.wait()
            messages: list[ChatCompletionMessageParam] = [
                ChatCompletionSystemMessageParam(
                    role="system",
                    content=self._build_system_prompt(),
                ),
                *primary_view(self._histories[channel]),  # type: ignore[arg-type]
            ]
            logger.info(f"🔥 warming reviewer cache ({len(messages)} msgs)")
            # must match run_review's expansion, or the warmed prefix diverges
            await self._reviewer.warm_cache(_with_images(messages))
            logger.info("✅ reviewer cache warmed")
        except Exception as exc:
            logger.error(f"reviewer cache warm-up failed: {exc}")

    def _archive_checkpoint(self, channel: str) -> None:
        if not (history := self._histories[channel]):
            return
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        try:
            ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
            (ARCHIVE_DIR / f"{ts}_{quote(channel, safe='')}.jsonl").write_text(
                "\n".join(json.dumps(m) for m in history) + "\n"
            )
        except Exception as exc:
            logger.error(f"failed to archive checkpoint of {channel!r}: {exc}")

    async def _run_extract_memories(self, channel: str, *, force: bool = False) -> None:
        if not force:
            try:
                await self._foreground_idle.wait()
            except asyncio.CancelledError:
                logger.info("❌ extract task cancelled while waiting for foreground idle")
                raise
            logger.info("🧠 extract triggered: foreground idle")
        else:
            logger.info("🧠 extract triggered: forced inline (cap reached)")
        try:
            ops = await self._memory.extract_memories(primary_view(self._histories[channel]))  # type: ignore[arg-type]
            if ops:
                self._append_to_checkpoint(
                    channel,
                    ChatCompletionUserMessageParam(
                        role="user",
                        content=MEMORY_NOTE_PREFIX + "\n" + "\n".join(f"- {op.slug} ({op.type})" for op in ops),
                    ),
                )
        except Exception as exc:
            logger.error(err := f"memory extraction failed: {exc}")
            self._append_to_checkpoint(
                channel,
                ChatCompletionUserMessageParam(
                    role="user",
                    content=f"[{SYSERR} — memory was NOT saved: ({err})]",
                ),
            )
