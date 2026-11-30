"""Reroute mode through the real AgentLoop: the secondary runs the whole declined turn with tools and progress
lines, its work is stored flagged, the primary never sees it, the secondary does on its next pass."""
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
from refusal import REROUTE_META, REROUTED_KEY, RefusalHandler  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "draw", "description": "draw", "parameters": {}}}]
NO = "Tego nie narysuję."


def say(text):
    return LLMResponse(content=text, finish_reason="stop")


def step(line):
    call = ToolCall(id="1", name="draw", arguments={})
    return LLMResponse(content=line, finish_reason="tool_calls", tool_calls=[call])


class FakeLLM:
    n_ctx = 65536

    def __init__(self, script, delay=0.0, fail=None):
        self.script, self.delay, self.fail, self.seen = list(script), delay, fail, []

    def set_schema_tools(self, tools):
        pass

    async def fetch_context_window(self):
        raise AssertionError("n_ctx is set")

    async def chat(self, messages, tools=None, response_model=None, max_tokens=None, enable_thinking=None):
        if self.fail:
            raise self.fail
        self.seen.append([dict(m) for m in messages])
        await asyncio.sleep(self.delay)
        return self.script.pop(0)


class FakeChannels:
    def __init__(self):
        self.sent, self.log, self.media_sends = [], [], []

    async def send_full_msg(self, channel, text, images=None, interim=False):
        self.sent.append((text, interim))
        self.log.append(("msg", text))
        self.media_sends.append((channel, text, len(images or [])))

    async def send_chunk(self, channel, text, images=None):
        self.log.append(("chunk", text))

    async def tool_calls(self, channel, calls):
        pass


class FakeRegistry:
    definitions = TOOLS

    async def execute(self, name, arguments, channel=None):
        return "drawn"


def agent_with(tmp_path, monkeypatch, primary, secondary, idle_timeout_s=60.0):
    monkeypatch.chdir(tmp_path)
    prompts = []

    def build_system_prompt(interim_mode=None, primary=True):
        prompts.append((interim_mode, primary))
        return "SYSTEM"
    memory = SimpleNamespace(build_system_prompt=build_system_prompt, interim_mode="off",
                             extract_memories=lambda *a, **k: asyncio.sleep(0, []), flush_memories=None)
    ctx = SimpleNamespace(update=lambda r: None, should_compact=lambda n: False)
    channels = FakeChannels()
    refusal = RefusalHandler("reroute", SimpleNamespace(base_url="http://x", model="qwen", enable_thinking=False,
                                                        idle_timeout_s=idle_timeout_s))
    refusal.secondary_llm = lambda: secondary
    agent = AgentLoop(primary, FakeRegistry(), memory, ctx, channels, refusal)  # type: ignore[arg-type]
    return agent, channels, prompts


def turn(agent, text="narysuj to"):
    asyncio.run(agent._process(InboundMessage(channel="signal/x", text=text, timestamp=0), "INPUT CHANNEL: signal/x"))


def contents(msgs):
    return [str(m.get("content")) for m in msgs]


def test_secondary_runs_the_whole_turn_with_tools_and_progress_lines(tmp_path, monkeypatch):
    primary = FakeLLM([say(NO)])
    secondary = FakeLLM([step("Rysuję…"), say("Narysowane.")])
    agent, channels, prompts = agent_with(tmp_path, monkeypatch, primary, secondary)
    turn(agent)
    assert channels.sent == [("[🚫🔀] " + NO, False), ("Rysuję…", True), ("Narysowane.", False)]  # no notice
    assert prompts == [(None, True), ("on", False)]      # the secondary's prompt has progress lines on
    assert "narysuj to" in contents(secondary.seen[0]) and "[🚫🔀] " + NO not in contents(secondary.seen[0])
    hist = agent._history("signal/x")
    assert ("[🚫🔀] " + NO) in contents(hist)
    flagged = [m for m in hist if m.get(REROUTED_KEY)]
    assert contents(flagged)[-1] == "Narysowane." and {m["role"] for m in flagged} == {"assistant", "tool"}


def test_primary_never_sees_the_secondarys_work_and_keeps_it_stored(tmp_path, monkeypatch):
    primary = FakeLLM([say(NO), say("Proszę, kot.")])
    secondary = FakeLLM([step("Rysuję…"), say("Narysowane.")])
    agent, _, _ = agent_with(tmp_path, monkeypatch, primary, secondary)
    turn(agent)
    turn(agent, "a teraz kota")
    seen = contents(primary.seen[-1])
    assert "Narysowane." not in seen and "Rysuję…" not in seen and "drawn" not in seen
    assert ("[🚫🔀] " + NO) in seen                                   # its own refusal it does see
    reloaded = agent._restore_checkpoint("signal/x")                   # the normal turn kept the flagged work
    assert "Narysowane." in contents(reloaded) and "Proszę, kot." in contents(reloaded)


def test_secondary_sees_its_earlier_work_on_its_next_pass(tmp_path, monkeypatch):
    primary = FakeLLM([say(NO), say("Tego też nie narysuję.")])
    secondary = FakeLLM([say("Narysowane."), say("I to też.")])
    agent, channels, _ = agent_with(tmp_path, monkeypatch, primary, secondary)
    turn(agent)
    turn(agent, "jeszcze raz")
    seen = contents(secondary.seen[-1])
    assert "Narysowane." in seen and not any(c.startswith("[🚫") for c in seen)
    assert channels.sent[-1] == ("I to też.", False)


def test_progress_lines_reset_the_idle_timeout(tmp_path, monkeypatch):
    primary = FakeLLM([say(NO)])
    # three steps of 0.15 s each: 0.45 s in all, but never 0.3 s without a progress line
    secondary = FakeLLM([step("Krok 1"), step("Krok 2"), step("Krok 3"), say("Gotowe.")], delay=0.15)
    agent, channels, _ = agent_with(tmp_path, monkeypatch, primary, secondary, idle_timeout_s=0.3)
    turn(agent)
    assert channels.sent[-1] == ("Gotowe.", False)


def test_silent_secondary_is_given_up_with_a_notice(tmp_path, monkeypatch):
    primary = FakeLLM([say(NO)])
    secondary = FakeLLM([say("za późno")], delay=1.0)
    agent, channels, _ = agent_with(tmp_path, monkeypatch, primary, secondary, idle_timeout_s=0.2)
    turn(agent)
    assert "in time" in channels.sent[-1][0] and "za późno" not in contents(agent._history("signal/x"))


def test_unreachable_secondary_is_a_notice(tmp_path, monkeypatch):
    primary = FakeLLM([say(NO)])
    agent, channels, _ = agent_with(tmp_path, monkeypatch, primary, FakeLLM([], fail=ConnectionError("refused")))
    turn(agent)
    assert channels.sent[0] == ("[🚫🔀] " + NO, False) and len(channels.sent) == 2
    assert channels.sent[1][1] is False


def test_not_declined_is_not_rerouted(tmp_path, monkeypatch):
    secondary = FakeLLM([])
    agent, channels, _ = agent_with(tmp_path, monkeypatch, FakeLLM([say("Proszę, kot.")]), secondary)
    turn(agent)
    assert channels.sent == [("Proszę, kot.", False)] and secondary.seen == []


def test_secondary_declining_again_is_only_flagged(tmp_path, monkeypatch):
    secondary = FakeLLM([say("Ja też tego nie narysuję.")])
    agent, channels, _ = agent_with(tmp_path, monkeypatch, FakeLLM([say(NO)]), secondary)
    turn(agent)
    assert channels.sent[-1][0] == "[🚫🔀] Ja też tego nie narysuję." and len(secondary.seen) == 1


def test_typing_restarts_as_soon_as_the_reroute_begins(tmp_path, monkeypatch):
    seen_log_at_first_call = []
    secondary = FakeLLM([say("Narysowane.")])
    agent, channels, _ = agent_with(tmp_path, monkeypatch, FakeLLM([say(NO)]), secondary)
    chat = secondary.chat

    async def spy(*a, **k):
        seen_log_at_first_call.append(list(channels.log))
        return await chat(*a, **k)
    secondary.chat = spy
    turn(agent)
    log = seen_log_at_first_call[0]
    declined_at = log.index(("msg", "[🚫🔀] " + NO))
    assert ("chunk", "") in log[declined_at + 1:]     # typing on again before the secondary even starts


def test_the_secondary_gets_the_same_system_prompt_with_nothing_added(tmp_path, monkeypatch):
    primary, secondary = FakeLLM([say(NO)]), FakeLLM([say("Narysowane.")])
    agent, _, prompts = agent_with(tmp_path, monkeypatch, primary, secondary)
    turn(agent)
    assert prompts == [(None, True), ("on", False)]      # progress lines on, no primary-only rules
    assert secondary.seen[0][0]["content"] == primary.seen[0][0]["content"]


def test_meta_line_sits_right_before_the_request_and_is_never_stored(tmp_path, monkeypatch):
    primary, secondary = FakeLLM([say(NO)]), FakeLLM([say("Narysowane.")])
    agent, _, _ = agent_with(tmp_path, monkeypatch, primary, secondary)
    turn(agent)
    seen = contents(secondary.seen[0])
    assert seen[seen.index("narysuj to") - 1] == REROUTE_META
    assert REROUTE_META not in contents(primary.seen[0])
    assert REROUTE_META not in contents(agent._restore_checkpoint("signal/x"))


def test_primary_only_rules_go_to_the_primary_only(tmp_path, monkeypatch):
    primary, secondary = FakeLLM([say(NO)]), FakeLLM([say("Narysowane.")])
    agent, _, prompts = agent_with(tmp_path, monkeypatch, primary, secondary)
    turn(agent)
    assert prompts == [(None, True), ("on", False)]


def test_stop_during_the_reroute_hands_the_turn_back_to_the_primary(tmp_path, monkeypatch):
    primary = FakeLLM([say(NO)])
    secondary = FakeLLM([say("za późno")], delay=5.0)
    agent, channels, _ = agent_with(tmp_path, monkeypatch, primary, secondary)

    async def run_and_stop():
        t = asyncio.create_task(agent._process(InboundMessage(channel="signal/x", text="narysuj to", timestamp=0),
                                               "INPUT CHANNEL: signal/x"))
        await asyncio.sleep(0.3)               # the secondary is working
        t.cancel()                             # STOP: channels.py cancels the turn
        try:
            await t
        except asyncio.CancelledError:
            pass
    asyncio.run(run_and_stop())
    hist = contents(agent._restore_checkpoint("signal/x"))
    assert NO in hist and ("[🚫🔀] " + NO) not in hist      # the primary's reply is the turn's plain answer again
    assert "za późno" not in hist and channels.sent[-1] == ("[🚫🔀] " + NO, False)   # nothing more was sent


# ── media from turns with no chat of their own (cron, voice) ──

class MediaRegistry(FakeRegistry):
    """draw makes a picture; send_message is the real tool's media logic, recorded."""

    def __init__(self, channels):
        self.channels = channels

    async def execute(self, name, arguments, channel=None):
        if name == "draw":
            return "[IMAGE a.png image/png]\nDrew it."
        from tools import SendMessageTool
        tool = SendMessageTool.__new__(SendMessageTool)
        tool._channel_manager = self.channels
        return await tool.execute(SendMessageTool.Params(**arguments))


def test_cron_picture_goes_out_only_through_send_message_with_attach_media(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "images").mkdir(parents=True)
    (tmp_path / "data" / "images" / "a.png").write_bytes(b"\x89PNG fake")
    send = ToolCall(id="2", name="send_message",
                    arguments={"channel": "signal/filip", "text": "Dzienny obrazek", "attach_media": True})
    primary = FakeLLM([step("Rysuję…"), LLMResponse(content="", finish_reason="tool_calls", tool_calls=[send]),
                       say("Wysłane.")])
    agent, channels, _ = agent_with(tmp_path, monkeypatch, primary, FakeLLM([]))
    agent._tool_registry = MediaRegistry(channels)
    asyncio.run(agent._process(InboundMessage(channel="cron", text="daily picture", timestamp=0), None))
    tool_results = [m["content"] for m in primary.seen[1] if m["role"] == "tool"]
    assert "attach_media" in str(tool_results[-1])                # the cron picture's result says how to send it
    sends = [e for e in channels.media_sends if e[0] == "signal/filip"]
    assert sends == [("signal/filip", "Dzienny obrazek", 1)]      # text plus the picture, to the target chat
    assert not any(c == "cron" for c, _, _ in channels.media_sends)
