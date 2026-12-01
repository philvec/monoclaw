"""Workspace files go out as attachments: send_files to the current chat, send_message(attach_files) elsewhere."""
import asyncio
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import tools  # noqa: E402
from config import CRON_CHANNEL  # noqa: E402


class FakeChannels:
    def __init__(self):
        self.sent = []

    async def send_full_msg(self, channel, text, images=None, interim=False):
        self.sent.append((channel, text, images))


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_WORKSPACE", tmp_path)
    (tmp_path / "raport.pdf").write_bytes(b"%PDF-1.4 data")
    (tmp_path / "dane.csv").write_text("a,b\n1,2\n")
    return FakeChannels()


def _run(tool, **params):
    return asyncio.run(tool.execute(tool.Params(**params)))


def test_send_files_to_current_chat(tmp_path, monkeypatch):
    ch = _setup(tmp_path, monkeypatch)
    tools.CURRENT_CHANNEL.set("signal/u1")
    result = _run(tools.SendFilesTool(None, ch), paths=["raport.pdf", "dane.csv"])
    assert result == "sent 2 file(s) to the user"
    channel, text, files = ch.sent[0]
    assert channel == "signal/u1" and text == ""
    assert [(f["name"], f["mime"]) for f in files] == [("raport.pdf", "application/pdf"), ("dane.csv", "text/csv")]
    assert base64.b64decode(files[0]["data"]) == b"%PDF-1.4 data"


def test_send_files_refuses_cron_escape_missing_and_oversize(tmp_path, monkeypatch):
    ch = _setup(tmp_path, monkeypatch)
    tool = tools.SendFilesTool(None, ch)
    tools.CURRENT_CHANNEL.set(CRON_CHANNEL)
    assert "send_message" in _run(tool, paths=["raport.pdf"])
    tools.CURRENT_CHANNEL.set("signal/u1")
    assert "escapes workspace" in _run(tool, paths=["../secret"])
    assert "not a file" in _run(tool, paths=["nope.txt"])
    monkeypatch.setattr(tools, "OUTBOUND_IMAGES_MAX_TOTAL_BYTES", 10)
    assert "MB together" in _run(tool, paths=["raport.pdf"])
    assert ch.sent == []


def test_send_message_attach_files(tmp_path, monkeypatch):
    ch = _setup(tmp_path, monkeypatch)
    tools.TURN_MEDIA.set(None)
    result = _run(tools.SendMessageTool(None, ch), channel="signal/group.x", text="proszę", attach_files=["dane.csv"])
    assert result == "sent to signal/group.x with 1 attachment(s)"
    assert ch.sent[0][2][0]["name"] == "dane.csv"
