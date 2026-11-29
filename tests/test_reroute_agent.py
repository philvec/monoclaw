"""A declined turn in reroute mode, through the real AgentLoop: the secondary runs the whole turn with tools,
progress lines forced on, sees the history without [Declined] replies, and nothing of it is stored."""
import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ["REVIEWER_ENABLED"] = "false"
os.environ["FINAL_ANSWER_JUSTIFICATION"] = "false"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from agent import AgentLoop  # noqa: E402
from channels import InboundMessage  # noqa: E402
from llm import LLMResponse, ToolCall  # noqa: E402
from refusal import DECLINED_PREFIX, RefusalHandler  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "draw", "description": "draw", "parameters": {}}}]


class FakeLLM:
    def __init__(self, script):
        self.script, self.seen = list(script), []

    def set_schema_tools(self, tools):
        pass

    async def chat(self, messages, tools=None, response_model=None, max_tokens=None, enable_thinking=None):
        self.seen.append([dict(m) for m in messages])
        return self.script.pop(0)


class FakeRegistry:
    definitions = TOOLS

    def __init__(self):
        self.calls = []

    async def execute(self, name, arguments, channel=None):
        self.calls.append(name)
        return "drawn"


class FakeChannels:
    def __init__(self):
        self.sent = []

    async def send_full_msg(self, channel, text, images=None, interim=False):
        self.sent.append((text, interim))

    async def send_chunk(self, channel, text, images=None):
        pass

    async def tool_calls(self, channel, calls):
        pass


def _agent(tmp_path, monkeypatch, primary, secondary):
    monkeypatch.chdir(tmp_path)
    memory = SimpleNamespace(build_system_prompt=lambda: "SYSTEM", interim_mode="off",
                             extract_memories=lambda *a, **k: asyncio.sleep(0, []), flush_memories=None)
    ctx = SimpleNamespace(update=lambda r: None, compact=lambda *a, **k: asyncio.sleep(0, []),
                          needs_compaction=lambda *a, **k: False)
    channels, registry = FakeChannels(), FakeRegistry()
    refusal = RefusalHandler("reroute", SimpleNamespace(base_url="http://x", model="qwen"), "🔀 rerouting")

    async def secondary_llm():
        if isinstance(secondary, Exception):
            raise secondary
        return secondary
    refusal.secondary_llm = secondary_llm
    agent = AgentLoop(primary, registry, memory, ctx, channels, refusal)  # type: ignore[arg-type]
    return agent, channels, registry


def _turn(agent):
    msg = InboundMessage(channel="signal/x", text="narysuj to", timestamp=0)
    asyncio.run(agent._process(msg, "INPUT CHANNEL: signal/x"))
    return msg


def test_reroute_runs_whole_turn_with_tools_and_stores_only_the_primary(tmp_path, monkeypatch):
    primary = FakeLLM([LLMResponse(content="Tego nie narysuję.", finish_reason="stop")])
    secondary = FakeLLM([
        LLMResponse(content="Rysuję…", finish_reason="tool_calls", tool_calls=[ToolCall(id="1", name="draw",
                                                                                        arguments={})]),
        LLMResponse(content="Narysowane.", finish_reason="stop"),
    ])
    agent, channels, registry = _agent(tmp_path, monkeypatch, primary, secondary)
    _turn(agent)
    texts = [t for t, _ in channels.sent]
    assert texts[0] == DECLINED_PREFIX + "Tego nie narysuję."
    assert ("🔀 rerouting", True) in channels.sent                  # forced progress line
    assert ("Rysuję…", True) in channels.sent                       # interim on in the rerouted pass (mode off)
    assert texts[-1] == "Narysowane." and registry.calls == ["draw"]  # tools used, to the end
    # the secondary saw the turn's request but not the declined reply
    first = secondary.seen[0]
    assert any(m.get("content") == "narysuj to" for m in first)
    assert not any(str(m.get("content", "")).startswith(DECLINED_PREFIX) for m in first)
    # history: the primary's [Declined] reply only
    hist = agent._history("signal/x")
    assert [m.get("content") for m in hist if m["role"] == "assistant"] == [DECLINED_PREFIX + "Tego nie narysuję."]
    assert not any("Narysowane" in str(m.get("content")) for m in hist)


def test_unreachable_secondary_is_a_notice(tmp_path, monkeypatch):
    primary = FakeLLM([LLMResponse(content="Tego nie narysuję.", finish_reason="stop")])
    agent, channels, _ = _agent(tmp_path, monkeypatch, primary, ConnectionError("refused"))
    _turn(agent)
    assert channels.sent[1] == ("🔀 rerouting", True)
    assert "unavailable" in channels.sent[2][0]


def test_not_declined_is_not_rerouted(tmp_path, monkeypatch):
    primary = FakeLLM([LLMResponse(content="Proszę, kot.", finish_reason="stop")])
    secondary = FakeLLM([])
    agent, channels, _ = _agent(tmp_path, monkeypatch, primary, secondary)
    _turn(agent)
    assert channels.sent == [("Proszę, kot.", False)] and secondary.seen == []


def test_secondary_declining_again_is_only_flagged(tmp_path, monkeypatch):
    primary = FakeLLM([LLMResponse(content="Tego nie narysuję.", finish_reason="stop")])
    secondary = FakeLLM([LLMResponse(content="Ja też tego nie narysuję.", finish_reason="stop")])
    agent, channels, _ = _agent(tmp_path, monkeypatch, primary, secondary)
    _turn(agent)
    assert channels.sent[-1][0] == DECLINED_PREFIX + "Ja też tego nie narysuję." and len(secondary.seen) == 1
