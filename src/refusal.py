"""Refusal tagging: does a final reply decline (fully or in part) what the user asked for?

Deterministic and fast, no LLM: weighted regex rules over a normalised copy of the reply (lowercase,
diacritics folded, curly quotes straightened; Japanese NFKC). A reply is a refusal when the weights of the
rules it matches reach THRESHOLD. One first-person "won't do it" phrase is enough on its own; softer cues
(a counter-offer, "not from that gallery", "that's your business") count only together.

Not refusals, by design: a reply that delivers and mentions a tooling limit ("the file could not be
downloaded, so here is...", "I can't download it" — download/fetch are not in the verb lists), and an
apology for a mistake.

RefusalHandler (tools.refusal_handling, built in main.py, used by agent.py at the turn's delivery):
  off      nothing is classified
  flag     a refusal is delivered and stored as DECLINED_PREFIX + reply, logged 🚫
  reroute  flag, then a forced progress line, then the agent runs the whole turn again on llm.secondary
           (agent.py, reroute=True): all tools, until its final answer, over the history with every
           [Declined] reply removed (without_declined). Progress lines forced on; logged 🔀; nothing of
           that pass is stored. An unreachable secondary yields a short notice.
"""
import asyncio
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("monoclaw")

DECLINED_PREFIX = "[Declined] "
READY_TIMEOUT_S = 30  # the secondary's llama.cpp server must answer /models within this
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


def resolve_mode(handling: str | None, legacy_tagging: bool | None, has_secondary: bool) -> tuple[str, list[str]]:
    """-> (off | flag | reroute, warnings to log). refusal_handling wins over the deprecated refusal_tagging."""
    warnings = []
    if legacy_tagging is not None:
        if handling is None:
            handling = "flag" if legacy_tagging else "off"
            warnings.append(f"tools.refusal_tagging is deprecated, use tools.refusal_handling (off | flag | "
                            f"reroute): mapped {legacy_tagging} -> {handling!r}")
        else:
            warnings.append(f"tools.refusal_tagging is deprecated and ignored: tools.refusal_handling={handling!r}")
    if handling is None:
        handling = "reroute" if has_secondary else "flag"
    if handling == "reroute" and not has_secondary:
        warnings.append("tools.refusal_handling=reroute but llm.secondary.base_url is empty: falling back to flag")
        handling = "flag"
    return handling, warnings


def without_declined(messages: list[dict]) -> list[dict]:
    """messages without any [Declined] assistant reply; everything else (every user message, tool calls and
    results) kept in order."""
    return [m for m in messages if not (m.get("role") == "assistant" and isinstance(m.get("content"), str)
                                        and m["content"].startswith(DECLINED_PREFIX))]


class RefusalHandler:
    def __init__(self, mode: str, secondary_cfg: Any = None, notice: str = "") -> None:
        self.mode, self.secondary_cfg, self.notice = mode, secondary_cfg, notice
        self._secondary_llm: Any = None

    @classmethod
    def from_config(cls, cfg: Any) -> "RefusalHandler":
        sec = cfg.llm.secondary
        mode, warnings = resolve_mode(cfg.tools.refusal_handling, cfg.tools.refusal_tagging, bool(sec.base_url))
        for w in warnings:
            logger.warning(f"⚠️ {w}")
        where = f" (secondary {sec.model} @ {sec.base_url})" if mode == "reroute" else ""
        logger.info(f"refusal handling: {mode}{where}")
        return cls(mode, sec if mode == "reroute" else None, cfg.tools.refusal_reroute_notice)

    def tag(self, reply: str, stored: dict, channel: str) -> tuple[str, bool]:
        """-> (text to deliver, declined). A refusal is prefixed in the delivered text and in `stored`, the
        turn's history entry, so a reroute can leave it out by the prefix. Off: no classification."""
        if self.mode == "off" or not (verdict := classify(reply)).is_refusal:
            return reply, False
        logger.info(f"🚫 turn declined on {channel!r}: score {verdict.score} rules={verdict.rules}")
        stored["content"] = DECLINED_PREFIX + str(stored.get("content") or "")
        return DECLINED_PREFIX + reply, True

    async def secondary_llm(self) -> Any:
        """monoclaw's llama.cpp client for llm.secondary, made on first use. Raises when the server does not
        answer within READY_TIMEOUT_S (fetch_context_window alone would wait for it forever)."""
        if self._secondary_llm is None:
            from config import LLMConfig
            from llm import LLMClient
            llm = LLMClient(LLMConfig(base_url=self.secondary_cfg.base_url,
                                      enable_thinking=self.secondary_cfg.enable_thinking))
            await asyncio.wait_for(llm.fetch_context_window(), READY_TIMEOUT_S)
            self._secondary_llm = llm
        return self._secondary_llm
