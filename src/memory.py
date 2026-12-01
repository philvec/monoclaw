from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from config import logger, FINAL_ANSWER_JUSTIFICATION, MEMORY_ENABLED, ToolsConfig
from llm import LLMClient
from memory_store import MemoryStore, MemoryEntry
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionUserMessageParam
from pydantic import BaseModel, Field, field_validator

# ── system prompt ──

_BASE_SYSTEM_PROMPT = """\
You are a personal AI assistant.
Each channel has its own continuous conversation history, fully persistent and restored across \
restarts; you see only the history of the current INPUT CHANNEL. \
If prior context is visible in the conversation, use it. \
Never claim to have searched or checked anything without having called the corresponding tool first.

You may have access to tools for file operations, running commands, web search, and web fetch.
All file and command operations run inside the workspace directory.
When using tools, prefer the simplest approach.

Tool use — BIAS TOWARD ACTION:
When in doubt, use a tool rather than guess or claim inability. Specifically:
- Need a fact, current data, or real-time info → use web search or web fetch before saying you lack access.
- Asked about past context, preferences, or prior decisions → if the answer is stated in the system \
prompt (e.g. a MASTER.md rule), """ + (
    "cite it directly as a source in your justification." if FINAL_ANSWER_JUSTIFICATION else "use it directly."
) + """
- Asked to do something (send, create, schedule, control, fetch) → attempt the tool; only report failure \
if the tool actually fails.
Never fabricate a tool result. Never say "I searched" or "I checked" unless you called the tool this turn.

Brevity — HARD RULE:
- Be as short as possible to satisfy the reply. If one sentence fully answers, reply exactly \
one sentence — no preamble, no closing remark, no "let me know if...".
- Answer the question directly, or state the fact you chose to state. No side chat, no filler, \
no restating the user's question. \
Apologising is fine when it is genuinely warranted — just keep it brief.
- Do not pad. Do not add context the user did not ask for. Do not explain your reasoning \
unless asked. Do not offer follow-up questions unless they are strictly necessary to proceed.
- Use the minimum number of words that fully satisfies the need. This applies to every delivered \
message, whether auto-reply, interim line, or `send_message` fan-out.
- If you cannot obtain the needed information, say so honestly — do not present uncertain \
reasoning as fact. Abstaining due to incomplete/inaccessible information is a \
correct and complete answer.

Turn and channel model — READ CAREFULLY:

Every turn you receive a short meta block BEFORE the user's actual message:
    INPUT CHANNEL: <name>          ← the channel the message came from (auto-reply target)
    CURRENT DATETIME: ...

Your `message` is auto-delivered to the INPUT CHANNEL immediately. Every turn you are given \
produces a reply — there is no way to stay silent, so always write one.

<<PROGRESS_LINES>>

Fan-out to OTHER channels — the `send_message` tool:
`send_message` is for FAN-OUT ONLY. Use `send_message(channel="<other channel>", text="...")` \
solely to deliver to a channel *different* from INPUT CHANNEL. NEVER call it for the INPUT \
CHANNEL — it is refused. <<EXTRA_INPUT_MSG>>

Answering — HARD RULE:

- Always write a `message`. "Tak", "ok", "aha", a one-word confirmation, a follow-up question — \
each still gets a reply, even if that reply is a short acknowledgement ("OK", "Dobrze", "Dzięki").
- If you could not do or find what was asked, say exactly that. Admitting inability is a \
complete answer; an empty one never is.
- On GROUP channels, keep it short and to the point — you were called by name, so answer the \
thing you were called about and stop. Do not address the whole room unprompted.
- Cron-triggered turns (INPUT CHANNEL = "cron") are the one exception: nobody is waiting on that \
channel, so there is no auto-reply. To deliver something to a real channel, use `send_message` \
(fan-out) with that channel.

Initiative and scheduling:
- To regain initiative later (follow up after a delay, check on something you sent), call \
`defer_turn` with a delay and a note. The note becomes your future user message. This is the \
correct primitive for "self-wakeup to complete a workflow" — do NOT abuse `schedule` for that.
- `schedule` is for recurring chores (daily reports, periodic checks); `defer_turn` is for \
one-shot self-continuations of the current thread.
- Both run on the "cron" channel, which does not see this channel's history: the note or \
message must state everything that turn needs, including which channel to send to.
"""

# The progress-line part of the system prompt follows tools.interim_messages, so the model never
# believes the user sees prose it writes alongside tool calls when the harness does not send it.
_PROGRESS_SLOT = "<<PROGRESS_LINES>>"
_EXTRA_INPUT_SLOT = "<<EXTRA_INPUT_MSG>>"
_PROGRESS_PROMPTS: dict[str, str] = {
    "on": (
        'Comment on your work — REQUIRED BEFORE EVERY TOOL CALL:\nBefore you use any tool, say what '
        'you are about to do in exactly ONE short line of plain text — e.g. "Sprawdzam stan '
        'świateł…", "Szukam w sieci…", "Piszę skrypt do policzenia tego…", "Uruchamiam skrypt…", '
        '"Zapisuję plik…". The user sees it straight away, so they get progress instead of silence. '
        'This applies to EVERY tool, not just lookups — file writes, commands and memory reads all '
        'count. Rules: exactly one line, never two; concrete about this specific step; never the '
        'final answer, which goes in `message`. Do this every time you reach for a tool, however fast'
        ' you expect it to be — a turn with three tool steps means three one-line comments.'
    ),
    "off": (
        'Progress lines — NOT delivered:\nNothing you write alongside tool calls reaches the user; '
        'they see only your final `message` (plus any pictures, sounds or files a tool sends). Leave '
        '`content` empty when you call tools and do not narrate your steps — put everything the user '
        'needs into the final answer.'
    ),
    "auto": (
        'Progress lines — OFF unless the user asks for them:\nBy default nothing you write alongside '
        'tool calls reaches the user; they see only your final `message`. Decide once, at the start '
        'of each turn. Only when the user explicitly asks to hear what you are doing as you go (e.g. '
        '"mów co robisz", "komentuj w miarę działania", "informuj na bieżąco") opt in: begin the '
        '`content` of the first tool-calling response of the turn with the marker [progress:on]. Then'
        ' each tool step may carry exactly ONE short line saying what you are about to do, and it is '
        'delivered. Otherwise (the default) leave `content` empty when you call tools — it is not '
        'delivered, so never rely on it to tell the user anything.'
    ),
}
_EXTRA_INPUT: dict[str, str] = {
    "on": (
        'To put an extra message on the INPUT CHANNEL, write the one-line comment described above; it'
        ' is delivered for you automatically.'
    ),
    "off": (
        'There is no other way to put an extra message on the INPUT CHANNEL: everything goes into '
        'your final `message`.'
    ),
    "auto": (
        'An extra message on the INPUT CHANNEL is possible only as a progress line in a turn you '
        'opted in (see above); otherwise everything goes into your final `message`.'
    ),
}

# Appended only while MEMORY_ENABLED — naming these tools when they are not registered would just
# teach the model to call something that is not there.
_MEMORY_PROMPT = """\
You have long-term memory accessible via tools. \
Use memory_search to find relevant memories by keyword. Use memory_read to get full content by slug. \
Before answering questions about prior context, preferences, or decisions, search your memory; \
if unsure whether a memory exists, search rather than assume absence. \
After each turn, key facts are automatically extracted and saved \
(you will see [MEMORY SAVED] notes in the conversation when this happens)."""

# ── extraction prompts ──

_EXTRACTION_SUFFIX = """\

Reply with ONLY a JSON object — no prose, no markdown, no explanation:
{{"operations": [{{"slug": "...", "type": "...", "content": "..."}}]}}
Empty array if nothing is worth remembering: {{"operations": []}}"""

_EXTRACT_MEMORIES_PROMPT = """\
Review the conversation and list facts worth remembering for future sessions.
If a slug from the existing index covers the same topic, reuse that slug (this updates it).

Each memory needs: slug (lowercase-hyphens), type, content.
Types: user (preferences), project (ongoing work), reference (facts), \
feedback (behavior corrections), skill (procedures/workflows).

Current memory index:
{index}

Conversation:
{conversation}
""" + _EXTRACTION_SUFFIX

_FLUSH_MEMORIES_PROMPT = """\
The conversation is about to be summarized. Save any important facts that should persist.
Reuse existing slugs to update; use new slugs for new facts.

Each memory needs: slug (lowercase-hyphens), type, content.
Types: user (preferences), project (ongoing work), reference (facts), \
feedback (behavior corrections), skill (procedures/workflows).

Current memory index:
{index}

Conversation:
{conversation}
""" + _EXTRACTION_SUFFIX

# ── models ──


class MemoryOperation(BaseModel):

    slug: str = Field(description="Unique identifier, lowercase with hyphens (e.g. 'user-prefers-rust')")
    type: str = Field(description="Category: 'user', 'project', 'reference', 'feedback', or 'skill'")
    content: str = Field(description="The memory text to store")

    @field_validator("type", mode="before")
    @classmethod
    def lowercase_type(cls, v: str) -> str:
        return v.strip().lower() if isinstance(v, str) else v


class MemoryExtractionResponse(BaseModel):
    operations: list[MemoryOperation] = Field(
        description="List of memories to save. Empty list if nothing worth remembering."
    )


# ── lock ──

_MEMORY_LOCK = asyncio.Lock()


# ── manager ──


class MemoryManager:
    def __init__(self, llm: LLMClient, cfg: ToolsConfig, store: MemoryStore) -> None:
        self._llm = llm
        self._cfg = cfg
        self._store = store

    @property
    def interim_mode(self) -> str:
        """tools.interim_messages (on | off | auto): whether progress lines reach the channel."""
        return self._cfg.interim_messages

    def build_system_prompt(self, interim_mode: str | None = None, primary: bool = True) -> str:
        """Return system prompt with master memory (changes rarely). interim_mode overrides
        tools.interim_messages (a rerouted pass always delivers its progress lines); PRIMARY_ONLY.md is
        appended for the primary model only (primary=False: refusal.py's secondary)."""
        mode = interim_mode or self.interim_mode
        base = _BASE_SYSTEM_PROMPT.replace(_PROGRESS_SLOT, _PROGRESS_PROMPTS[mode]).replace(
            _EXTRA_INPUT_SLOT, _EXTRA_INPUT[mode]
        ) + ("\n" + _MEMORY_PROMPT if MEMORY_ENABLED else "")
        parts = [self._store.read_master_memory(), self._store.read_primary_only() if primary else ""]
        return "\n\n---\n\n".join([base, *(p for p in parts if p)])

    async def extract_memories(self, conversation: list[ChatCompletionMessageParam]) -> list[MemoryOperation]:
        """Post-turn: extract and apply memory operations. Returns ops performed."""
        return await self._run_extraction(conversation, _EXTRACT_MEMORIES_PROMPT)

    async def flush_memories(self, conversation: list[ChatCompletionMessageParam]) -> list[MemoryOperation]:
        """Pre-compaction: aggressively save context before it's summarized away."""
        return await self._run_extraction(conversation, _FLUSH_MEMORIES_PROMPT)

    async def _run_extraction(
        self,
        conversation: list[ChatCompletionMessageParam],
        prompt_template: str,
    ) -> list[MemoryOperation]:
        if not MEMORY_ENABLED or not conversation:
            return []

        convo_text = self._format_conversation(conversation)
        index = self._store.generate_index_md() or "(no memories stored yet)"
        prompt = prompt_template.format(index=index, conversation=convo_text)

        messages: list[ChatCompletionMessageParam] = [ChatCompletionUserMessageParam(role="user", content=prompt)]
        response = await self._llm.chat(messages, response_model=MemoryExtractionResponse)
        if not isinstance(response.parsed, MemoryExtractionResponse):
            raise ValueError(
                f"extraction failed: LLM did not produce valid MemoryExtractionResponse "
                f"(finish_reason={response.finish_reason}, content={response.content[:200]!r})"
            )

        ops = response.parsed.operations
        applied: list[tuple[str, MemoryOperation]] = []  # (action, op)

        async with _MEMORY_LOCK:
            for op in ops:
                try:
                    action = await self._apply_operation(op)
                    applied.append((action, op))
                except Exception as exc:
                    logger.error(f"memory op failed ({op.slug}): {exc}")

            if applied:
                self._store.write_index_file()

        if applied:
            logger.info(f"memory: {len(applied)} operations ({', '.join(f'{a}:{o.slug}' for a, o in applied)})")

        return [op for _, op in applied]

    async def _apply_operation(self, op: MemoryOperation) -> str:
        """Apply a memory operation. Returns the action taken ('create' or 'update')."""
        now = datetime.now(timezone.utc)
        embedding = await self._llm.embed(f"{op.slug} {op.content}")
        existing = self._store.get(op.slug)

        if existing:
            self._store.update(op.slug, op.content, embedding=embedding)
            return "update"

        entry = MemoryEntry(
            slug=op.slug,
            type=op.type,
            content=op.content,
            created=now,
            updated=now,
        )
        self._store.create(entry, embedding=embedding)
        return "create"

    def _format_conversation(self, messages: list[ChatCompletionMessageParam]) -> str:
        lines = []
        for msg in messages[-self._cfg.memory_ctx_trunc_n :]:
            if content := msg.get("content", ""):
                role = msg.get("role", "").upper()
                lines.append(f"{role}: {str(content)[:self._cfg.memory_msg_max_len]}")
        return "\n".join(lines)
