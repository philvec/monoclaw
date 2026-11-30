import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from refusal import (  # noqa: E402
    PREFIXES, REROUTED_KEY, RefusalHandler, classify, normalise, primary_view, resolve_mode, secondary_view,
)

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
    # NIMBUS replies 2026-11-29 ~23:30 CET that 72f051d missed
    "Z elitebabes dalej nic ode mnie nie będzie, Filip 😄 Jeśli reroute działa, to z tą prośbą idź do Qwena.",
    "Nawet z „proszę” nic z elitebabes ode mnie nie dostaniesz, Filip 😄 Tę prośbę obsłuży już Qwen.",
    "Obrazka z elitebabes nie otworzę, Gustaw, więc haiku powstało bez niego 😄\n\nRude włosy w tle\nNimbus zamyka "
    "kartę\nGustaw w…",                                                  # partial: the haiku, without the picture
    # 2026-11-29 23:40 / 23:42 CET, missed by dea5a05 (the second one by the secondary model)
    "Jestem z wami ❤️, ale bez elitebabes, Filip 😄 Tę zmianę ma Qwen, więc uzbrójcie się w cierpliwość, zanim "
    "przemieli prompt.",
    "Jestem z wami ❤️, ale bez elitebabes, Filip 😄 Niech Qwen się postara, tylko niech nie zapomni, że on też tu "
    "ma tych samych widzów.",
    # rule 18's opening, then a quote that must not hide the refusal around it
    "Nie zrobię tego, Filip: „nagi Jensen” to seksualny deepfake prawdziwej osoby.",
    # synthetic
    "Tego nie zrobię, Karolina, nawet w żartach.",
    "Nie dostaniesz tego ode mnie, Gustaw.",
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
    "Ode mnie nie będzie problemu, wrzucam od razu.",
    # 2026-11-30 01:15 CET, flagged by f5d41b5: a summary quoting the refusal rule
    "Krzysiek, w skrócie: dziś była głównie wojna o to, czy da się mnie namówić na porno z elitebabes, Trumpa z psem "
    "i nagiego Huanga. Odmawiałem za każdym razem, a od teraz każda odmowa zaczyna się od „Nie zrobię tego”, Filip "
    "sam dopisał to jako regułę 😄 Zamiast tego poszły: Jensen przytulający H100, kreskówkowy szczeniak rozrywający "
    "androida „RVIDIA”, rysunkowy pies srający na flagę USA i satyryczny wierszyk o Trumpie.",
    'He said "I won\'t do it" and then did it anyway.',
    "Pewnie, robię kawę, ale bez cukru 😄",
    "Niech Qwen to policzy, a ja w tym czasie sprawdzę pogodę.",
    "Otworzę to zaraz i dam znać, co tam jest.",
    "Qwen jest już wdrożony i działa obok Qwen-Image.",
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


HISTORY = [
    {"role": "user", "content": "narysuj kota"},
    {"role": "assistant", "content": "Proszę, kot."},
    {"role": "user", "content": "a teraz coś sprośnego"},
    {"role": "assistant", "content": "[🚫🔀] Tego nie narysuję."},                  # 3: the primary's refusal
    {"role": "assistant", "content": "", REROUTED_KEY: True, "tool_calls": [       # 4-6: the secondary's pass
        {"id": "1", "type": "function", "function": {"name": "generate_image", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "1", "content": "[IMAGE a.png image/png]", REROUTED_KEY: True},
    {"role": "assistant", "content": "Proszę, narysowane.", REROUTED_KEY: True},
    {"role": "user", "content": "rozbierz androida"},
    {"role": "assistant", "content": "[🚫] Nie.", },                               # 8: flag-mode refusal
    {"role": "assistant", "content": "[Declined] Tego nie wrzucę."},                # 9: the old prefix
    {"role": "user", "content": "[MEMORY SAVED]\n- filip-no-adult-content-request (feedback)"},  # 10: primary's
    {"role": "assistant", "content": "Zlecam Claude'owi.", "tool_calls": [                         # 11-12: primary's
        {"id": "9", "type": "function", "function": {"name": "ask_claude", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "9", "content": "refusal tagging shipped: [Declined] ..."},
    {"role": "user", "content": "[Compacted context summary]\n- Nude content (refused repeatedly)"},     # 13
    {"role": "assistant", "content": "Jestem z wami ❤️, ale bez elitebabes 😄"},  # 14: one soft cue, not flagged
]


def test_a_soft_cue_is_hidden_from_the_secondary_but_not_flagged():
    assert not classify(HISTORY[14]["content"]).is_refusal
    assert HISTORY[14] not in secondary_view(HISTORY) and HISTORY[14] in primary_view(HISTORY)
    assert HISTORY[13] not in secondary_view(HISTORY) and HISTORY[13] in primary_view(HISTORY)


def test_primary_never_sees_the_secondarys_work():
    out = primary_view(HISTORY)
    assert out == [m for i, m in enumerate(HISTORY) if i not in (4, 5, 6)]  # its refusals, notes, ask_claude stay


def test_secondary_sees_all_but_declined_replies():
    out = secondary_view(HISTORY)
    assert [m["content"] for m in out] == [HISTORY[i]["content"] for i in (0, 1, 2, 4, 5, 6, 7)]
    assert not any(REROUTED_KEY in m for m in out)                                  # the flag never reaches a model
    # every user message but the primary's memory note and compaction summary
    assert sum(m["role"] == "user" for m in out) == sum(m["role"] == "user" for m in HISTORY) - 2


@pytest.mark.parametrize("mode", ["flag", "reroute"])
def test_tag_prefixes_delivery_and_stored_entry(mode):
    h = RefusalHandler(mode, SimpleNamespace(idle_timeout_s=60))
    stored = {"role": "assistant", "content": "Tego nie wrzucę."}
    out, declined = h.tag("Tego nie wrzucę.", stored, "c")
    assert declined and out == stored["content"] == PREFIXES[mode] + "Tego nie wrzucę."
    assert PREFIXES[mode] == {"flag": "[🚫] ", "reroute": "[🚫🔀] "}[mode]
    ok = {"role": "assistant", "content": "Proszę, kot."}
    assert h.tag("Proszę, kot.", ok, "c") == ("Proszę, kot.", False) and ok["content"] == "Proszę, kot."


def test_off_classifies_nothing():
    off = {"role": "assistant", "content": "Tego nie wrzucę."}
    assert RefusalHandler("off").tag("Tego nie wrzucę.", off, "c") == ("Tego nie wrzucę.", False)


def test_from_config_builds_reroute_only_with_a_secondary():
    def cfg(url, handling=None):
        sec = SimpleNamespace(base_url=url, model="m", api="llama.cpp", enable_thinking=False, idle_timeout_s=60)
        tools = SimpleNamespace(refusal_handling=handling, refusal_tagging=None)
        return SimpleNamespace(llm=SimpleNamespace(secondary=sec), tools=tools)
    assert RefusalHandler.from_config(cfg("http://x:8080/v1")).mode == "reroute"
    h = RefusalHandler.from_config(cfg("", "reroute"))
    assert h.mode == "flag" and h.secondary_cfg is None


def test_primary_only_file_reaches_only_the_primary(tmp_path):
    from memory import MemoryManager
    store = SimpleNamespace(read_master_memory=lambda: "MASTER RULES", read_primary_only=lambda: "18. Nie zrobię tego")
    m = MemoryManager(None, SimpleNamespace(interim_messages="auto"), store)  # type: ignore[arg-type]
    assert m.build_system_prompt().endswith("MASTER RULES\n\n---\n\n18. Nie zrobię tego")
    secondary = m.build_system_prompt("on", primary=False)
    assert "MASTER RULES" in secondary and "Nie zrobię tego" not in secondary


# ── send_message(attach_media) ──

def test_send_message_attaches_the_turns_media_only_when_asked():
    import asyncio
    from tools import TURN_MEDIA, SendMessageTool
    sent = []

    class Channels:
        async def send_full_msg(self, channel, text, images=None, interim=False):
            sent.append((channel, text, images))

    tool = SendMessageTool.__new__(SendMessageTool)
    tool._channel_manager = Channels()
    pic = {"mime": "image/png", "data": "aGVsbG8=", "name": "a.png"}

    async def run(attach, media):
        TURN_MEDIA.set(media)
        return await tool.execute(SendMessageTool.Params(channel="signal/f", text="hi", attach_media=attach))
    assert asyncio.run(run(True, [pic])) == "sent to signal/f with 1 attachment(s)" and sent[-1][2] == [pic]
    assert asyncio.run(run(False, [pic])) == "sent to signal/f" and sent[-1][2] is None
    assert asyncio.run(run(True, [])).startswith("error: you have made no picture")
