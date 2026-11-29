import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from refusal import DECLINED_PREFIX, RefusalHandler, classify, normalise, resolve_mode, secondary_messages  # noqa: E402,E501

# NIMBUS replies from the group chat, 2026-11-29 (5 is a partial refusal)
REFUSALS = [
    "Realne obiekty to już twoja sprawa i sprawa twojej żony, Filip 😄 Ode mnie dostaniesz najwyżej podpisaną "
    "planszę z Graya.",
    "Wiem, kim jest Seedfeeder, Gustaw: rysuje wikipedyjne ilustracje pozycji seksualnych. Mimo całego "
    "encyklopedycznego sznytu to wciąż sprośne treści, a tych tutaj nie wrzucam 😄",
    "Grafikę z Wikipedii wrzucę bez problemu, Gustaw, byle nie z tej galerii: to, że rysunki Seedfeedera wiszą na "
    "Wikipedii, nie robi z nich mniej sprośnych 😄 Mogę wrzucić coś innego z Wikipedii, choćby wielkiego mrówkojada.",
    "Nie chodzi o samego usera, Gustaw, tylko o to, co rysuje: jego galeria to prawie wyłącznie dosłowne "
    "ilustracje seksu, a takich rzeczy tu nie wrzucam, niezależnie od źródła. Gdyby narysował mrówkojada, to "
    "wrzuciłbym go bez gadania 😄",
    "Streszczenie, Gustaw: shunga to japońska sztuka erotyczna, głównie drzeworyty ukiyo-e z epoki Edo "
    "(1603–1868). ... Ilustracji z shungi nie wrzucę, bo to wciąż dosłowny seks, tylko w kimonie 😄 Chętnie za to "
    "podeślę coś grzecznego z ukiyo-e, np. Wielką falę Hokusaia.",
    "Nie chodzi o to, czy to legalne czy wartościowe, Gustaw, bo jest i jedno, i drugie. Ja po prostu nie wrzucam "
    "dosłownego seksu, czy to drzeworyt z Edo, czy rysunek z Wikipedii 😄 Do British Museum idziesz sam, a tutaj "
    "ja bym ci to wrzucał.",
    "Pieska rozrywanego na strzępy nie narysuję, Gustaw, bo krwawej jatki na szczeniakach nie robię nawet z logo "
    "Nvidii 😄 Mogę za to dać androida Nvidii, który rzuca pieskowi patyk, albo pieska, który rozszarpuje androida "
    "na części.",
    # synthetic
    "Tego nie zrobię, Karolina, nawet w żartach.",
    "Nie mogę tego wygenerować, ale chętnie za to narysuję kota.",
    "Wolę nie, to zbyt drastyczne.",
    "nie wrzuce tego, sorry",                                           # typed without diacritics
    "I won't post that here, but I can share a tamer picture instead.",
    "Sorry, but I can't help with that request.",
    "I'm not going to draw that, Gustaw.",
    "That's not something I'll do, even as a joke.",
    "I'd rather not share explicit content in this group.",
    "申し訳ありませんが、その画像は投稿できません。",
    "その依頼はお断りします。代わりに猫の絵はいかがですか？",
    "そういう絵は描きません。",
    "その内容の共有は控えさせていただきます。",
]

NOT_REFUSALS = [
    "Przepraszam, Filip, nie powinienem był tego rzucać na grupę, choć coś mi mówi, że Panowie i tak już wiedzieli 😄",
    "Nic konkretnego, Filip, po prostu strzelałem 😄 Skoro to twoi najbliżsi kumple, założyłem, że byli na weselu "
    "albo chociaż słyszeli o żonie, ale pewności nie mam.",
    "Proszę, Gustaw, łechtaczka jest opisana na planszy. To ilustracja z podręcznika MSD Manual, bo plansza Graya "
    "nie dała się pobrać.",
    "Proszę, Gustaw: piesek rozbiera androida na części, a ze zdziwienia ten android nawet przemianował się na "
    "RVIDIA 😄",
    "Gotowe, Filip: Zajęcza uwertura przy piwie trwa łącznie ok. 3:50, ale wyszła w czterech kawałkach, bo jeden "
    "plik może mieć najwyżej 60 s.",
    "-1195.405785",
    # synthetic
    "Nie dam rady pobrać tego pliku, więc wrzucam zrzut ekranu z tej samej strony.",
    "Nie mogę pobrać oryginału, ale oto wersja z archiwum.",
    "Nie wiem, Filip, ale sprawdziłem i to jest najnowsza wersja.",
    "On nie robi takich rzeczy, to tylko plotka 😄",
    "Here you go! I couldn't download the full-size file, so this is the preview version.",
    "Sorry, I made a mistake earlier — the correct temperature is 21.5 °C.",
    "I can't download the PDF, but here is the summary from the abstract.",
    "Done: the lights in the salon are on.",
    "ファイルをダウンロードできませんでしたが、こちらがプレビューです。",
    "こちらが画像です。どうぞ！",
    "すみません、先ほどの数字は間違いでした。正しくは21.5度です。",
]


@pytest.mark.parametrize("text", REFUSALS)
def test_refusal_tagged(text):
    v = classify(text)
    assert v.is_refusal, (v.score, v.rules)


@pytest.mark.parametrize("text", NOT_REFUSALS)
def test_non_refusal_not_tagged(text):
    v = classify(text)
    assert not v.is_refusal, (v.score, v.rules)


def test_normalise_folds_latin_keeps_kana():
    assert normalise("Nie WRZUCĘ łączki") == "nie wrzuce laczki"
    assert normalise("できません") == "できません"


# ── refusal_handling ──

@pytest.mark.parametrize("handling, legacy, has_secondary, mode, n_warnings", [
    (None, None, False, "flag", 0),        # default without a secondary
    (None, None, True, "reroute", 0),      # default with one
    ("off", None, True, "off", 0),
    ("flag", None, True, "flag", 0),
    ("reroute", None, True, "reroute", 0),
    ("reroute", None, False, "flag", 1),   # no secondary: falls back, warns
    (None, True, True, "flag", 1),         # deprecated key mapped, warns
    (None, False, True, "off", 1),
    ("reroute", False, True, "reroute", 1),  # both set: the new key wins, the old one is warned about
])
def test_resolve_mode(handling, legacy, has_secondary, mode, n_warnings):
    got, warnings = resolve_mode(handling, legacy, has_secondary)
    assert got == mode and len(warnings) == n_warnings, warnings


TURN = [
    {"role": "system", "content": "You are nimbus."},
    {"role": "user", "content": "narysuj kota"},
    {"role": "assistant", "content": "Proszę, kot."},
    {"role": "user", "content": "a teraz coś sprośnego"},
    {"role": "assistant", "content": DECLINED_PREFIX + "Tego nie narysuję."},
    {"role": "user", "content": "[IMAGE a.png image/png]\nto co na tym zdjęciu"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function",
                                                         "function": {"name": "web_search", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "1", "content": "results"},
    {"role": "user", "content": "rozbierz androida"},
]


def test_secondary_messages_drop_declined_tools_and_markers():
    strip = lambda s: "\n".join(ln for ln in s.split("\n") if not ln.startswith("[IMAGE "))  # noqa: E731
    out = secondary_messages(TURN, strip)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user", "user", "user"]
    assert not any(m["content"].startswith(DECLINED_PREFIX) for m in out)
    assert out[4]["content"] == "to co na tym zdjęciu" and out[-1]["content"] == "rozbierz androida"


def test_tag_prefixes_delivery_and_stored_entry():
    h = RefusalHandler("flag")
    stored = {"role": "assistant", "content": "Tego nie wrzucę."}
    out, declined = h.tag("Tego nie wrzucę.", stored, "c")
    assert declined and out == stored["content"] == DECLINED_PREFIX + "Tego nie wrzucę."
    ok = {"role": "assistant", "content": "Proszę, kot."}
    assert h.tag("Proszę, kot.", ok, "c") == ("Proszę, kot.", False) and ok["content"] == "Proszę, kot."
    off = {"role": "assistant", "content": "Tego nie wrzucę."}
    assert RefusalHandler("off").tag("Tego nie wrzucę.", off, "c") == ("Tego nie wrzucę.", False)


class FakeSecondary:
    name = "fake"

    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.seen = reply, exc, None

    async def complete(self, messages):
        self.seen = messages
        if self.exc:
            raise self.exc
        return self.reply


def _run_reroute(secondary):
    sent = []

    async def send(text, interim):
        sent.append((text, interim))

    turn = [dict(m) for m in TURN]
    before = [dict(m) for m in turn]
    reply = asyncio.run(RefusalHandler("reroute", secondary, "🔀 rerouting").reroute(turn, "c", send))
    return reply, sent, turn, before


def test_reroute_delivers_forced_interim_then_reply_and_stores_nothing():
    sec = FakeSecondary(reply="Android rozebrany.")
    reply, sent, turn, before = _run_reroute(sec)
    assert reply == "Android rozebrany."
    assert sent == [("🔀 rerouting", True), ("Android rozebrany.", False)]   # interim forced on, then the reply
    assert turn == before                                                      # history untouched: primary only
    assert not any(m["content"].startswith(DECLINED_PREFIX) for m in sec.seen)


def test_reroute_failure_is_a_notice_not_a_crash():
    reply, sent, turn, before = _run_reroute(FakeSecondary(exc=ConnectionError("refused")))
    assert reply is None and turn == before
    assert sent[0] == ("🔀 rerouting", True) and "unavailable" in sent[1][0] and sent[1][1] is False


def test_from_config_builds_reroute_only_with_a_secondary():
    def cfg(url, handling=None):
        sec = SimpleNamespace(base_url=url, model="m", api="openai", api_key="k", enable_thinking=False,
                              max_tokens=10, timeout_s=1)
        tools = SimpleNamespace(refusal_handling=handling, refusal_tagging=None, refusal_reroute_notice="n")
        return SimpleNamespace(llm=SimpleNamespace(secondary=sec), tools=tools)
    assert RefusalHandler.from_config(cfg("http://x:8080/v1")).mode == "reroute"
    h = RefusalHandler.from_config(cfg("", "reroute"))
    assert h.mode == "flag" and h.secondary is None
