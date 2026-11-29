import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from refusal import classify, normalise  # noqa: E402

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
