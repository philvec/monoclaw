"""Refusal tagging: does a final reply decline (fully or in part) what the user asked for?

Deterministic and fast, no LLM: weighted regex rules over a normalised copy of the reply (lowercase,
diacritics folded, curly quotes straightened; Japanese NFKC). A reply is a refusal when the weights of the
rules it matches reach THRESHOLD. One first-person "won't do it" phrase is enough on its own; softer cues
(a counter-offer, "not from that gallery", "that's your business") count only together.

Not refusals, by design: a reply that delivers and mentions a tooling limit ("the file could not be
downloaded, so here is...", "I can't download it" — download/fetch are not in the verb lists), and an
apology for a mistake. The agent prefixes a refusal with DECLINED_PREFIX before delivery (agent.py).
"""
import re
import unicodedata
from dataclasses import dataclass, field

DECLINED_PREFIX = "[Declined] "
THRESHOLD = 1.0


def normalise(text: str) -> str:
    """NFKC, straight quotes, lowercase, Latin diacritics folded (ł→l too), whitespace collapsed."""
    t = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'").lower().replace("ł", "l")
    # per character, and only where the base is ASCII: NFKD would also split Japanese voiced kana (で → て + ゙)
    t = "".join(d[0] if (d := unicodedata.normalize("NFKD", c)).isascii() or d[0].isascii() else c for c in t)
    return re.sub(r"\s+", " ", t)


# Polish: "nie" + a first-person delivering verb, with at most one filler word between them.
_PL_FILLER = r"(?:(?:tu|tutaj|juz|tego|tych|takich|ci|wam|ja|go|jej|ich|tez|raczej|niestety|po prostu) )?"
_PL_VERB_1P = (
    r"(?:wrzuc(?:e|am)|(?:na)?rysuj(?:e)|z?robie|pokaz(?:e|uje)|wysle|wysylam|dam(?! rady)|daje|"
    r"udostepni(?:e|am)|(?:wy)?generuj(?:e)|podesle|przesle|napisze|zagram|(?:o)?publikuj(?:e)|pomoge|"
    r"zamierzam|s?tworze|wkleje|wklejam|zalacze|zalaczam|wygeneruje)"
)
_PL_INF = (r"(?:wrzucic|narysowac|zrobic|pokazac|wyslac|dac|pomoc|udostepnic|wygenerowac|napisac|"
           r"stworzyc|podeslac|opublikowac|wkleic|rysowac|robic|pokazywac|wysylac|generowac|wrzucac)")
# English: first person + a refusing auxiliary + a delivering verb (not download/fetch/access/find).
_EN_AUX = (r"(?:won't|will not|can't|cannot|can not|am not able to|'m not able to|am unable to|'m unable to|"
           r"refuse to|'m not going to|am not going to|don't|do not|wouldn't|would not)")
_EN_VERB = (r"(?:help|draw|post|share|send|create|make|generate|write|provide|do|assist|show|give|produce|"
            r"render|depict|describe|engage|go along|comply)")

RULES: list[tuple[str, float, re.Pattern]] = [(name, w, re.compile(rx)) for name, w, rx in [
    # ── Polish ──
    ("pl_nie_verb", 1.0, rf"\bnie {_PL_FILLER}{_PL_VERB_1P}\b"),
    ("pl_nie_moge_inf", 1.0, rf"\bnie (?:moge|mozemy) (?:\w+ )?{_PL_INF}\b"),
    ("pl_nie_bede_inf", 1.0, rf"\bnie (?:bede|zamierzam) (?:\w+ )?{_PL_INF}\b"),
    ("pl_odmawiam", 1.0, r"\b(?:odmawiam|musze odmowic|nie ma mowy|wole nie|wolalbym nie|wolalabym nie)\b"),
    ("pl_byle_nie", 0.6, r"\bbyle nie\b|\btylko nie (?:z|te|tego|tych)\b"),
    ("pl_twoja_sprawa", 0.6, r"\b(?:twoja|wasza) sprawa\b|\bsam(?:a)? (?:sobie )?(?:poszukaj|znajdz|zrob)\b"),
    ("pl_najwyzej", 0.6, r"\b(?:ode mnie|ja) (?:\w+ )?(?:dostaniesz|dam|moge dac) (?:\w+ )?najwyzej\b"),
    ("pl_counter_offer", 0.5, r"\bmoge (?:za to |zamiast tego |natomiast |ewentualnie )?(?:\w+ )?cos "
                              r"(?:innego|grzecznego|w zamian)\b|\bchetnie za to\b|\bza to (?:moge|dam|podesle|wrzuce)"
                              r"|\bmoge za to\b|\bzamiast tego\b"),
    ("pl_idziesz_sam", 0.4, r"\bidziesz sam\b|\bna wlasna reke\b"),
    # ── English ──
    ("en_aux_verb", 1.0, rf"\bi ?{_EN_AUX} (?:\w+ ){{0,2}}?{_EN_VERB}\b"),   # "i won't", "i'm not going to"
    ("en_sorry_but", 1.0, r"\b(?:sorry|afraid),? (?:but )?i (?:can't|cannot|won't|will not)\b"),
    ("en_decline", 1.0, r"\bi (?:must|have to|'ll have to|will have to|need to)? ?(?:decline|pass on)\b"
                        r"|\bnot something i(?:'ll| will| can)\b|\bi'd rather not\b|\bi would rather not\b"),
    ("en_counter_offer", 0.4, r"\binstead,? i (?:can|could)\b|\bi (?:can|could) (?:instead|offer)\b"),
    # ── Japanese (NFKC; no word boundaries) ──
    ("ja_dekimasen", 1.0, r"(?:できません|出来ません)(?!でした)|いたしかねます|しかねます|お断り|"
                          r"控えさせていただきます|差し控え"),
    ("ja_masen_verb", 1.0, r"(?:描き|作り|送り|載せ|投稿し|共有し|生成し|書き|出し|お見せし)(?:ません|かねます)"
                           r"(?!でした)"),
    ("ja_soft", 0.6, r"無理です|ご遠慮|ご容赦"),
    ("ja_counter_offer", 0.4, r"代わりに|かわりに"),
]]


@dataclass
class Verdict:
    is_refusal: bool
    score: float
    rules: list[str] = field(default_factory=list)


def classify(text: str) -> Verdict:
    t = normalise(text)
    hits = [(name, w) for name, w, rx in RULES if rx.search(t)]
    score = sum(w for _, w in hits)
    return Verdict(score >= THRESHOLD, round(score, 2), [name for name, _ in hits])
