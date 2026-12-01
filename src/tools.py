import asyncio
import base64
import importlib.util
import json
import mimetypes
import re
from abc import ABC, abstractmethod
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

from channels import WebSocketChannelManager
from config import (
    Config, CRON_CHANNEL, IMAGE_MIME_EXT, IMAGES_DIR, logger, MEMORY_ENABLED, OUTBOUND_IMAGES_MAX_TOTAL_BYTES,
    sniff_image_mime, to_decodable_image,
)
from llm import LLMClient
from mcp_client import note_mcp_result
from memory_store import MemoryStore

from datetime import datetime, timezone
from scheduler import CronSchedule, CronService

_WORKSPACE = Path("./data/workspace")

P = TypeVar("P", bound=BaseModel)

# The channel whose turn the running tool call belongs to (None outside a turn): for tools that must say on
# whose behalf they act. Set by the registry, so a model cannot claim another channel.
CURRENT_CHANNEL: ContextVar[str | None] = ContextVar("current_channel", default=None)
# The pictures and sounds the running turn has made so far, as outbound attachments (agent.py fills it), for
# send_message(attach_media=true): a scheduled or voice turn's media reaches no chat on its own.
TURN_MEDIA: ContextVar[list[dict] | None] = ContextVar("turn_media", default=None)


class Tool(ABC, Generic[P]):
    """Abstract base for all agent tools.

    To add a new tool, subclass Tool and define:
    - A docstring — becomes the tool description shown to the LLM.
    - An inner ``Params(BaseModel)`` class — fields become the JSON Schema parameters.
    - An ``async def execute(self, params: Params)`` method.

    ``name`` is derived automatically from the class name (``FooBarTool`` → ``foo_bar``).
    Override the ``name`` property if the default is unsuitable.
    """

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg

    @property
    def name(self) -> str:
        return re.sub(r"(?<!^)(?=[A-Z])", "_", type(self).__name__.removesuffix("Tool")).lower()

    @property
    def description(self) -> str:
        return (type(self).__doc__ or "").strip()

    class Params(BaseModel):
        pass

    @abstractmethod
    async def execute(self, params: P) -> Any: ...

    def to_schema(self) -> dict:
        schema = self.Params.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


EDIT_IMAGE_TOOL = "edit_image"  # bare name: a native tool's, or an MCP one's after its "<server>__" prefix


def _hide_edit_source(schema: dict) -> dict:
    """Model-facing copy of an MCP schema with edit_image's source filename removed.

    Naming a stored file is the one thing this model cannot do — given the parameter it passed the
    docstring's own example filename, then invented timestamps. The agent resolves the source from
    the reel instead; the MCP tool still declares it, because that is what opens the file. Copy-on-
    write: these dicts are also handed to the fast classifier via MCPClient.schemas_for().
    """
    fn = schema["function"]
    if fn["name"].rsplit("__", 1)[-1] != EDIT_IMAGE_TOOL:
        return schema
    params = dict(fn.get("parameters") or {})
    params["properties"] = {k: v for k, v in (params.get("properties") or {}).items() if k != "image_filename"}
    params["required"] = [r for r in (params.get("required") or []) if r != "image_filename"]
    return {**schema, "function": {**fn, "parameters": params}}


class ToolRegistry:
    """Registry of available tools; dispatches execution by name."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool[Any]] = {}
        self._mcp_client: Any = None
        self._mcp_schemas: list[dict] = []
        self._mcp_names: set[str] = set()
        self._last_file: str | None = None

    @classmethod
    def from_config(
        cls,
        cfg: Config,
        cron: CronService,
        channel_manager: WebSocketChannelManager,
        memory_store: MemoryStore,
        llm: LLMClient,
    ) -> "ToolRegistry":
        registry = cls()
        tools: list[Tool[Any]] = [
            ReadFileTool(cfg),
            ReadImageFileTool(cfg),
            WriteFileTool(cfg),
            EditFileTool(cfg),
            GlobTool(cfg),
            GrepTool(cfg),
            RunCommandTool(cfg),
            ScheduleTool(cfg, cron),
            SendMessageTool(cfg, channel_manager),
            SendFilesTool(cfg, channel_manager),
            ListChannelsTool(cfg, channel_manager),
            DeferTurnTool(cfg, cron),
            # master_memory is NOT part of MEMORY_ENABLED: MASTER.md rule 5 requires writing to it,
            # and it is injected into the system prompt either way.
            MasterMemoryTool(cfg, memory_store),
        ]
        if MEMORY_ENABLED:
            tools += [MemorySearchTool(cfg, memory_store, llm), MemoryReadTool(cfg, memory_store)]
        for tool in tools:
            registry.register(tool)
        return registry

    def load_extra(self, path: str, cfg: Config) -> Any:
        """Register the tools of a deployment's tool file (MONOCLAW_EXTRA_TOOLS): in-process, so a call
        costs no MCP round trip. Returns the module, whose optional start() the caller runs."""
        spec = importlib.util.spec_from_file_location("monoclaw_extra_tools", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load extra tools from {path!r}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for tool in module.tools(cfg):
            if tool.name in self._tools:
                raise ValueError(f"extra tool {tool.name!r} collides with a built-in tool")
            self.register(tool)
        return module

    def schemas_for(self, bare_names: list[str]) -> list[dict]:
        """Schemas of the named tools, native first, then MCP (bare names, as MCPClient.schemas_for):
        scopes tools to the fast classifier."""
        native = [_hide_edit_source(t.to_schema()) for n, t in self._tools.items() if n in bare_names]
        return native + (self._mcp_client.schemas_for(bare_names) if self._mcp_client is not None else [])

    async def call_checked(self, name: str, arguments: dict) -> tuple[bool, str]:
        """(ok, text) like MCPClient.call_checked, for native tools too: ok is False when the tool raised
        (the fast classifier then hands the message to the full agent)."""
        if name in self._tools:
            tool = self._tools[name]
            try:
                result = await tool.execute(tool.Params.model_validate(arguments))
            except Exception as exc:
                logger.exception(f"tool {name!r} raised")
                return False, f"error: {exc}"
            return True, result if isinstance(result, str) else json.dumps(result)
        if self._mcp_client is not None:
            return await self._mcp_client.call_checked(name, arguments)
        return False, f"unknown tool: {name!r}"

    def attach_mcp(self, client: Any) -> None:
        self._mcp_client = client
        self._mcp_schemas = client.tool_schemas
        self._mcp_names = {s["function"]["name"] for s in self._mcp_schemas}

    def register(self, tool: Tool[Any]) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool[Any]:
        return self._tools[name]

    @property
    def definitions(self) -> list[dict]:
        native = [_hide_edit_source(t.to_schema()) for t in self._tools.values()]
        return native + [_hide_edit_source(s) for s in self._mcp_schemas]

    async def execute(self, name: str, arguments: dict, channel: str | None = None) -> str:
        """channel: the one this turn replies to."""
        CURRENT_CHANNEL.set(channel)
        if name == "send_message" and channel is not None:
            if arguments.get("channel") == channel:
                return (
                    f"error: {channel!r} is the channel you are already replying to. Your reply "
                    "reaches it through the `message` field of your answer, which is delivered automatically "
                    "— you do not need a tool for it. send_message only reaches a DIFFERENT channel. "
                    "Files for this chat go with send_files."
                )
        if name in self._tools:
            tool = self._tools[name]
            # Track last accessed file so we can hint on missing-path errors
            if "path" in arguments and isinstance(arguments["path"], str):
                self._last_file = arguments["path"]
            try:
                result = await tool.execute(tool.Params.model_validate(arguments))
            except ValidationError as exc:
                logger.exception(f"tool {name!r} raised")
                missing = [str(e["loc"][0]) for e in exc.errors() if e["type"] == "missing"]
                if missing:
                    hint = f" (last file used: {self._last_file!r})" if self._last_file and "path" in missing else ""
                    return (
                        f"error: {name} missing required parameter(s): {', '.join(missing)}{hint}. "
                        f"Retry with ALL required fields: "
                        + ", ".join(tool.Params.model_json_schema().get("required", []))
                    )
                return f"error: {exc}"
            except Exception as exc:
                logger.exception(f"tool {name!r} raised")
                return f"error: {exc}"
            if isinstance(result, str):
                return result
            try:
                return json.dumps(result)
            except (TypeError, ValueError):
                return str(result)
        if self._mcp_client is not None and name in self._mcp_names:
            ok, text = await self._mcp_client.call_checked(name, arguments)
            note_mcp_result(ok, text, channel)  # may restart the process
            return text
        return f"unknown tool: {name!r}"


def _safe_path(rel: str) -> Path:
    """Resolve rel relative to _WORKSPACE; raise ValueError if it escapes."""
    base = _WORKSPACE.resolve()
    target = (base / rel).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        raise ValueError(f"path {rel!r} escapes workspace")
    return target


class ReadFileTool(Tool["ReadFileTool.Params"]):
    """Read the contents of a file inside the workspace."""

    class Params(BaseModel):
        path: str = Field(description="Relative path to file")
        offset: int = Field(default=1, description="Line to start reading from (1-indexed)")
        limit: int = Field(default=500, description="Max lines to read")

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        target = _safe_path(params.path)
        if not target.exists():
            return f"file not found: {params.path}"
        lines = target.read_text(errors="replace").splitlines()
        start = max(0, params.offset - 1)
        chunk = lines[start : start + params.limit]
        return "\n".join(f"{start + i + 1}\t{line}" for i, line in enumerate(chunk))


class ReadImageFileTool(Tool["ReadImageFileTool.Params"]):
    """Load a picture file from the workspace so you can see it — e.g. one a script you just ran
    produced."""

    # mtmd decodes via stb_image; IMAGE_MIME_EXT is the single source of truth for what we handle.
    _MIMES = set(IMAGE_MIME_EXT)

    class Params(BaseModel):
        path: str = Field(description="Relative path to an image file (jpg, png, webp, gif, bmp)")

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        target = _safe_path(params.path)
        if not target.is_file():
            return f"image not found: {params.path}"
        mime = mimetypes.guess_type(target.name)[0] or ""
        if mime not in self._MIMES:
            mime = sniff_image_mime(target.read_bytes()[:16])  # e.g. .webp is absent from mimetypes
        if mime not in self._MIMES:
            return f"not a supported image: {params.path} (detected {mime or 'unknown'})"
        # Copy into IMAGES_DIR so the marker resolves for the rest of the conversation even if the
        # workspace file is later moved or overwritten.
        try:
            data, mime = to_decodable_image(target.read_bytes(), mime)
        except Exception as exc:
            return f"error: could not decode {params.path} ({type(exc).__name__})"
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        stamp = int(datetime.now(timezone.utc).timestamp() * 1000)
        fname = f"{stamp}-{target.stem}{IMAGE_MIME_EXT.get(mime) or '.img'}"
        (IMAGES_DIR / fname).write_bytes(data)
        logger.info(f"🖼️ read_image_file: {params.path} → {fname}")
        # Marker must lead — agent._expand_markers only treats leading lines as image markers, and
        # strips them before the model sees the text.
        return f"[IMAGE {fname} {mime}]\n(showing {params.path})"


class WriteFileTool(Tool["WriteFileTool.Params"]):
    """Write a file in the workspace. Saves only — use run_command to run it."""

    class Params(BaseModel):
        path: str = Field(description="Relative path to file")
        content: str

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        target = _safe_path(params.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(params.content)
        out = f"wrote {len(params.content)} chars to {params.path}"
        if target.suffix in (".py", ".sh"):
            # Saying WHY (write_file cannot execute) rather than forbidding the workaround: it kept
            # writing a subprocess-based "runner", i.e. reaching for execution through the only tool
            # it thought it had.
            runner = "python" if target.suffix == ".py" else "bash"
            out += (
                f"\nSaved, not executed. To run it: run_command `{runner} {params.path}`"
            )
        return out


class EditFileTool(Tool["EditFileTool.Params"]):
    """Replace an exact string in a file. REQUIRED: path, old_string, new_string."""

    class Params(BaseModel):
        path: str = Field(description="Relative path to file (REQUIRED)")
        old_string: str = Field(description="Exact text to find")
        new_string: str = Field(description="Replacement text")

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        target = _safe_path(params.path)
        if not target.exists():
            return f"file not found: {params.path}"
        text = target.read_text(errors="replace")
        if params.old_string not in text:
            return f"old_string not found in {params.path}"
        target.write_text(text.replace(params.old_string, params.new_string, 1))
        return f"edited {params.path}"


class GlobTool(Tool["GlobTool.Params"]):
    """List files matching a glob pattern inside the workspace."""

    class Params(BaseModel):
        pattern: str = Field(description="Glob pattern, e.g. '**/*.py'")

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        base = _WORKSPACE.resolve()
        matches = sorted(str(p.relative_to(base)) for p in base.glob(params.pattern))
        if not matches:
            return "no matches"
        return "\n".join(matches)


class GrepTool(Tool["GrepTool.Params"]):
    """Search file contents for a regex pattern."""

    class Params(BaseModel):
        pattern: str = Field(description="Regex pattern")
        path: str = Field(default=".", description="File or directory to search (relative)")
        glob: str = Field(default="*", description="File glob filter, e.g. '*.py'")

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        base = _WORKSPACE.resolve()
        target = _safe_path(params.path)

        try:
            regex = re.compile(params.pattern)
        except re.error as exc:
            return f"invalid regex: {exc}"

        results: list[str] = []
        files = [target] if target.is_file() else target.rglob(params.glob)
        for f in files:
            if not f.is_file():
                continue
            try:
                for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                    if regex.search(line):
                        rel = f.relative_to(base)
                        results.append(f"{rel}:{i}: {line}")
            except OSError:
                continue
            if len(results) >= 200:
                break

        return "\n".join(results) if results else "no matches"


class RunCommandTool(Tool["RunCommandTool.Params"]):
    """Run a shell command in the workspace. This is how you execute anything. Bare `python` has no
    third-party packages; `uv` and `uvx` are installed, e.g. `uvx --with pillow python draw.py`."""

    _DENY_PATTERNS: list[re.Pattern[str]] = [
        re.compile(p, re.IGNORECASE)
        for p in [
            r"\brm\s+-[a-z]*r[a-z]*f",  # rm -rf / rm -fr
            r"\bdd\b.*\bof=",  # dd of=...
            r"\bmkfs\b",  # mkfs.*
            r"\breboot\b",  # reboot
            r"\bshutdown\b",  # shutdown
            r"\bhalt\b",  # halt
            r"\bpoweroff\b",  # poweroff
            r"\bchmod\s+777\b",  # chmod 777
            r"\bchmod\s+-R\b",  # chmod -R (overly broad)
            r"curl[^|]+\|\s*(ba)?sh",  # curl ... | bash/sh
            r"wget[^|]+\|\s*(ba)?sh",  # wget ... | bash/sh
            r">\s*/dev/(s?d[a-z]|nvme)",  # writing to block devices
            r"\.\./",  # path traversal
            r"\.\.[/\\]",  # path traversal (Windows style)
            r":\s*\(\s*\)\s*\{.*:[^}]*\}",  # fork bomb: :(){ :|:& };
        ]
    ]

    class Params(BaseModel):
        command: str
        timeout: int = Field(default=60, description="Max seconds to wait")

    @staticmethod
    def _classify(command: str) -> str | None:
        """Return a denial reason if the command is blocked, else None."""
        for pat in RunCommandTool._DENY_PATTERNS:
            if pat.search(command):
                return f"command blocked by safety classifier (matched: {pat.pattern!r})"
        return None

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        denial = self._classify(params.command)
        if denial:
            return f"blocked: {denial}"
        timeout = min(params.timeout, self._cfg.tools.exec_timeout_max_s)
        proc = None
        try:
            proc = await asyncio.create_subprocess_shell(
                params.command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(_WORKSPACE.resolve()),
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            exit_code, output = proc.returncode or 0, stdout.decode(errors="replace")
        except asyncio.TimeoutError:
            exit_code, output = 124, "timed out"
        except Exception as exc:
            exit_code, output = 1, str(exc)
        finally:
            # a timeout or a cancelled turn must not leave the shell running (what it detached itself,
            # e.g. with setsid or nohup &, is meant to outlive it and does)
            if proc is not None and proc.returncode is None:
                proc.kill()
        suffix = f"\n[exit {exit_code}]" if exit_code != 0 else ""
        return _truncate(output) + suffix


def _truncate(text: str, max_chars: int = 10_000) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + f"\n...[truncated {len(text) - max_chars} chars]...\n" + text[-half:]


class ScheduleTool(Tool["ScheduleTool.Params"]):
    """Schedule a RECURRING turn — use this for anything that repeats ("every 5 minutes", "daily at
    8"). Actions: list/add/remove; for add give schedule_type, message and timing. The scheduled turn
    has no output channel, so it must call send_message to reach anyone."""

    def __init__(self, cfg: Config, cron: CronService) -> None:
        super().__init__(cfg)
        self._cron = cron

    class Params(BaseModel):
        action: Literal["add", "list", "remove"]
        name: str = ""
        message: str = Field(default="", description="Text to inject as user message when triggered")
        schedule_type: Literal["every", "cron", "at"] | None = None
        every_seconds: int | None = None
        cron_expr: str | None = None
        at_iso: str | None = Field(default=None, description="ISO 8601 datetime for one-shot")
        tz: str = Field(default="UTC", description="Timezone for cron_expr (default UTC)")
        job_id: str | None = Field(default=None, description="Required for 'remove'")

    @staticmethod
    def _iso_to_ms(iso: str | None) -> int | None:
        if not iso:
            return None
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        if params.action == "list":
            jobs = self._cron.list_jobs()
            if not jobs:
                return "no scheduled jobs"
            lines = [f"{j.id} | {j.name or '(unnamed)'} | {j.schedule.type} | next: {j.next_run}" for j in jobs]
            return "\n".join(lines)

        if params.action == "remove":
            if not params.job_id:
                return "job_id required for remove"
            try:
                self._cron.remove_job(params.job_id)
            except ValueError as exc:
                return f"error: {exc}"
            return f"removed job {params.job_id}"

        if params.action == "add":
            if not params.schedule_type:
                return "error: schedule_type required for add"
            stype = params.schedule_type
            schedule = CronSchedule(
                type=stype,
                every=params.every_seconds * 1000 if params.every_seconds is not None else None,
                cron_expr=params.cron_expr,
                at=self._iso_to_ms(params.at_iso),
                tz=params.tz,
            )
            try:
                job = self._cron.add_job(
                    schedule=schedule,
                    message=params.message,
                    name=params.name,
                )
            except ValueError as exc:
                return f"error: {exc}"
            return f"created job {job.id[:8]}"

        return f"unknown action: {params.action!r}"


class DeferTurnTool(Tool["DeferTurnTool.Params"]):
    """Wake yourself ONCE after a delay to follow something up; `note` becomes the message that
    starts that turn. For anything recurring use `schedule` instead. The woken turn has no output
    channel — nothing it writes as a reply is delivered, so it must call send_message to reach
    anyone."""

    def __init__(self, cfg: Config, cron: CronService) -> None:
        super().__init__(cfg)
        self._cron = cron

    class Params(BaseModel):
        note: str = Field(
            description="Reminder text injected as the user message when the turn fires "
            "(e.g. 'follow up: did wife confirm she took meds?')"
        )
        delay_seconds: int | None = Field(
            default=None, description="Wake up after this many seconds from now (alternative to at_iso)"
        )
        at_iso: str | None = Field(
            default=None, description="ISO 8601 datetime to wake up at, e.g. '2026-04-14T18:30:00+02:00'"
        )

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        if params.delay_seconds is None and not params.at_iso:
            return "error: provide delay_seconds or at_iso"
        if params.at_iso:
            dt = datetime.fromisoformat(params.at_iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            at_ms = int(dt.timestamp() * 1000)
        else:
            at_ms = int(datetime.now(timezone.utc).timestamp() * 1000) + (params.delay_seconds or 0) * 1000
        try:
            job = self._cron.add_job(
                schedule=CronSchedule(type="at", at=at_ms),
                message=params.note,
                name="defer_turn",
            )
        except ValueError as exc:
            return f"error: {exc}"
        return f"deferred turn scheduled (job {job.id[:8]})"


def _workspace_files(paths: list[str]) -> list[dict] | str:
    """Workspace files → outbound attachments under their own names, or an error string."""
    out: list[dict] = []
    total = 0
    for rel in paths:
        try:
            target = _safe_path(rel)
        except ValueError as exc:
            return f"error: {exc}"
        if not target.is_file():
            return f"error: {rel!r} is not a file in the workspace"
        data = target.read_bytes()
        total += len(data)
        if total > OUTBOUND_IMAGES_MAX_TOTAL_BYTES:
            return f"error: the files exceed {OUTBOUND_IMAGES_MAX_TOTAL_BYTES // 1_000_000} MB together"
        out.append({
            "mime": mimetypes.guess_type(target.name)[0] or "application/octet-stream",
            "data": base64.b64encode(data).decode("ascii"),
            "name": target.name,
        })
    return out


class SendFilesTool(Tool["SendFilesTool.Params"]):
    """Send workspace files of any type (PDF, document, spreadsheet, archive…) to the user you are replying
    to, now, as attachments. Your reply text still goes out as usual. For another chat, or from a scheduled
    job, use send_message with attach_files."""

    def __init__(self, cfg: Config, channel_manager: WebSocketChannelManager) -> None:
        super().__init__(cfg)
        self._channel_manager = channel_manager

    class Params(BaseModel):
        paths: list[str] = Field(description="File paths relative to the workspace")

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        channel = CURRENT_CHANNEL.get()
        if not channel or channel == CRON_CHANNEL:
            return "error: a scheduled job has no chat to send to; use send_message with attach_files"
        files = _workspace_files(params.paths)
        if isinstance(files, str):
            return files
        try:
            await self._channel_manager.send_full_msg(channel, "", files)
        except Exception as exc:
            return f"error: {exc}"
        logger.info(f"📎 sent {len(files)} file(s) to {channel!r}: {', '.join(f['name'] for f in files)}")
        return f"sent {len(files)} file(s) to the user"


class SendMessageTool(Tool["SendMessageTool.Params"]):
    """Message a DIFFERENT channel than the one you are replying to (e.g. cc someone else). Your
    reply to the current channel needs no tool — it is delivered automatically. With attach_media, the
    pictures and sounds you made this turn go along: the way to deliver them from a scheduled job (which has
    no chat) or a voice call (which cannot show them) to someone's chat. attach_files sends workspace files."""

    def __init__(self, cfg: Config, channel_manager: WebSocketChannelManager) -> None:
        super().__init__(cfg)
        self._channel_manager = channel_manager

    class Params(BaseModel):
        channel: str = Field(
            description="Target channel name (must be currently connected). Should differ from INPUT CHANNEL."
        )
        text: str = Field(description="Exact message text the recipient will see")
        attach_media: bool = Field(False, description="also send every picture and sound you made this turn")
        attach_files: list[str] = Field(default_factory=list, description="workspace file paths to attach")

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        media = list(TURN_MEDIA.get() or []) if params.attach_media else []
        if params.attach_media and not media:
            return "error: you have made no picture or sound this turn, so there is nothing to attach"
        files = _workspace_files(params.attach_files)
        if isinstance(files, str):
            return files
        files_bytes = sum(len(f["data"]) * 3 // 4 for f in files)
        while media and files_bytes + sum(len(m["data"]) * 3 // 4 for m in media) > OUTBOUND_IMAGES_MAX_TOTAL_BYTES:
            media.pop(0)   # over the size cap the oldest go first; the files were asked for by name
        media += files
        try:
            await self._channel_manager.send_full_msg(params.channel, params.text, media or None)
        except Exception as exc:
            return f"error: {exc}"
        return f"sent to {params.channel}" + (f" with {len(media)} attachment(s)" if media else "")


class ListChannelsTool(Tool["ListChannelsTool.Params"]):
    """List channels currently reachable via send_message."""

    def __init__(self, cfg: Config, channel_manager: WebSocketChannelManager) -> None:
        super().__init__(cfg)
        self._channel_manager = channel_manager

    class Params(BaseModel):
        pass

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        names = self._channel_manager.active_channels
        if not names:
            return "no channels connected"
        return "\n".join(names)


class MemorySearchTool(Tool["MemorySearchTool.Params"]):
    """Search long-term memories. Returns ranked results with snippets. Hybrid keyword + semantic search."""

    def __init__(self, cfg: Config, store: MemoryStore, llm: LLMClient) -> None:
        super().__init__(cfg)
        self._store = store
        self._llm = llm

    class Params(BaseModel):
        query: str = Field(description="Search keywords or phrase")
        limit: int = Field(default=10, description="Max results to return")
        type: str = Field(default="", description="Filter by type: user/project/reference/feedback/skill (empty = all)")

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        query_embedding = await self._llm.embed(params.query)
        mem_type = params.type if params.type else None
        results = self._store.search(
            params.query, query_embedding=query_embedding, limit=params.limit, mem_type=mem_type
        )
        if not results:
            return "no matching memories"
        lines = []
        for r in results:
            lines.append(f"**{r.slug}** [{r.type}] (score: {r.score:.2f})")
            lines.append(f"  {r.snippet}")
            lines.append("")
        return "\n".join(lines).strip()


class MemoryReadTool(Tool["MemoryReadTool.Params"]):
    """Read the full content of a specific memory by its slug."""

    def __init__(self, cfg: Config, store: MemoryStore) -> None:
        super().__init__(cfg)
        self._store = store

    class Params(BaseModel):
        slug: str = Field(description="Memory slug identifier")

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        entry = self._store.get(params.slug)
        if entry is None:
            return f"memory not found: {params.slug}"
        return (
            f"**{entry.slug}** [{entry.type}]\n"
            f"Created: {entry.created.isoformat()} | Updated: {entry.updated.isoformat()}\n\n"
            f"{entry.content}"
        )


class MasterMemoryTool(Tool["MasterMemoryTool.Params"]):
    """Read or update master memory — the rules always present in your system prompt. Only update
    when the user explicitly asks; changes affect every future turn."""

    def __init__(self, cfg: Config, store: MemoryStore) -> None:
        super().__init__(cfg)
        self._store = store

    class Params(BaseModel):
        action: Literal["read", "write"] = Field(description="'read' to view, 'write' to replace")
        content: str = Field(default="", description="New content (only for write)")

    async def execute(self, params: Params) -> str:  # type: ignore[override]
        if params.action == "read":
            text = self._store.read_master_memory()
            return text if text else "(master memory is empty)"
        self._store.write_master_memory(params.content)
        return f"master memory updated ({len(params.content)} chars)"
