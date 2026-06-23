"""
OCR 品質閘門（quality gate）。

目的：誠實標錯，不美化。判斷一段 OCR 文字是否「可讀」，
不可讀者標為 OCR_ERROR，後續不直接翻譯。

兩層判斷（取較嚴格者，寧可多標也不要把錯誤當正確）：
  1. 啟發式（heuristic）：簡中雜字比例、單字重複、信心值、可讀字元比例。
     —— 完全離線、無需模型，Ollama 不在線時仍可運作。
  2. LLM sanity check（選填）：用 Ollama 判讀是否為連貫繁中。
     —— 只做「分類」，不改寫、不腦補。

注意：本模組只負責「標記」，不修改原文。任何「修正」都可能腦補，故不做。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from .config import Settings
from .utils import log

# 常見「簡體專用字」集合（繁體寫法不同者）。出現這些字幾乎可確定是 OCR 誤判，
# 因為來源是繁體舊書。刻意不收 與繁體同形/兩可 的字（如 内、与）以降低誤判。
_SIMPLIFIED = set(
    "务创业党济员园际发这国时实现学应经过关门问间见观计论设语读译个们书长东车"
    "马鸟龙凤风飞师团处备复众会体礼区医厂广战历县习乡写农边达迁运远连进适选还"
    "银钱铁钟开关单双丰丽举么义乌乐乔习乡书买乱争亏亚产亩亲仅从仑仓仪们价众"
    "优伙会伞伟传伤伦伪体余佣侠侣侥侦侧侨侩侪侬俣俦俨俩俪俭债倾偬偻偾傥傧储"
    "兰关兴兹养兽冁内冈册写军农冯冲决况冻净准凉减凑凛凯击凼凿刍刘则刚创删别"
    "刬刭刽刿剀剐剑剥剧劝办务劢动励劲劳势勋勐勚匦匮医华协单卖卢卫却厂厅历厉"
    "压厌厍厐厕厢厣县参叆叇双发变叙叠叶号叹叽吓吕吗吣吨听启吴呐呒呓呕呖呗员"
)


@dataclass
class Assessment:
    """單段文字的品質判定結果。"""

    ok: bool                # True=可讀（可翻譯）；False=判為 OCR 錯誤
    reason: str = ""        # 為何被標（給人看的說明）
    method: str = ""        # heuristic / llm / heuristic+llm
    simplified_ratio: float = 0.0
    repeat_ratio: float = 0.0


# ---------- 啟發式 ----------

_CJK_RE = re.compile(r"[㐀-鿿]")
_PUNCT_RE = re.compile(r"[，。！？；：「」『』、（）()　]")


def _cjk_chars(text: str) -> str:
    return "".join(_CJK_RE.findall(text))


def simplified_ratio(text: str) -> float:
    cjk = _cjk_chars(text)
    if not cjk:
        return 0.0
    n = sum(1 for c in cjk if c in _SIMPLIFIED)
    return n / len(cjk)


def repeat_ratio(text: str) -> float:
    """最常出現字元的占比（越高代表越像重複雜訊，如『务务务务』）。"""
    cjk = _cjk_chars(text)
    if len(cjk) < 4:
        return 0.0
    from collections import Counter

    most = Counter(cjk).most_common(1)[0][1]
    return most / len(cjk)


def _short_plausible_fragment(text: str) -> bool:
    """
    短碎片可能是上一欄的續字，不能只因低信心就判死。

    例：`巴。` 可能是 `批判而已。` 的殘段；若沒有簡字污染、
    重複雜訊等其他訊號，先保留給排序/人工校對流程處理。
    """
    stripped = re.sub(r"\s+", "", text)
    cjk = _cjk_chars(stripped)
    return 0 < len(cjk) <= 3 and len(stripped) <= 4


def heuristic_assess(
    text: str,
    confidence: float,
    simp_threshold: float = 0.12,
    repeat_threshold: float = 0.30,
    conf_threshold: float = 0.80,
) -> Assessment:
    """純離線判斷。任何一項命中即判為不可讀。"""
    sr = simplified_ratio(text)
    rr = repeat_ratio(text)
    reasons = []
    if sr >= simp_threshold:
        reasons.append(f"簡中雜字比例高({sr:.0%})")
    if rr >= repeat_threshold:
        reasons.append(f"單字重複比例高({rr:.0%})")
    if confidence and confidence < conf_threshold and not _short_plausible_fragment(text):
        reasons.append(f"OCR 信心低({confidence:.2f})")
    # 幾乎沒有可讀 CJK 字
    cjk = _cjk_chars(text)
    if text.strip() and len(cjk) / max(len(text.strip()), 1) < 0.4:
        reasons.append("可讀漢字比例過低")
    ok = len(reasons) == 0
    return Assessment(
        ok=ok,
        reason="；".join(reasons),
        method="heuristic",
        simplified_ratio=sr,
        repeat_ratio=rr,
    )


# ---------- LLM sanity check（Ollama，選填）----------

_SANITY_PROMPT = (
    "You are checking ONE line of OCR output from an OLD Traditional Chinese book "
    "(vertical text, classical/literary style). Decide if it is READABLE, coherent "
    "Traditional Chinese, or GARBLED OCR noise (random/incoherent characters, "
    "simplified-character contamination, nonsense). Classical/literary wording is "
    "still READABLE. Do NOT rewrite. Reply STRICT JSON only:\n"
    '{"readable": true or false, "reason": "<=10 words"}'
)


def llm_sanity_check(text: str, settings: Settings) -> Optional[Assessment]:
    """
    用 Ollama 判讀單段是否可讀。回傳 Assessment；Ollama 不可用回傳 None。
    只分類、不改寫。
    """
    try:
        import requests
    except ImportError:
        return None
    host = settings.ollama_host.rstrip("/")
    try:
        requests.get(f"{host}/api/tags", timeout=3)
    except Exception:
        return None
    try:
        resp = requests.post(
            f"{host}/api/chat",
            json={
                "model": settings.ollama_text_model,
                "messages": [
                    {"role": "system", "content": _SANITY_PROMPT},
                    {"role": "user", "content": text},
                ],
                "stream": False,
                "think": False,
                "options": {"temperature": 0.0},
            },
            timeout=120,
        )
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "")
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            return None
        data = json.loads(m.group(0))
        readable = bool(data.get("readable", True))
        return Assessment(
            ok=readable,
            reason=("LLM:" + str(data.get("reason", ""))) if not readable else "",
            method="llm",
        )
    except Exception:
        return None


# ---------- 組合 ----------


# OCR 信心高於此值時，視為辨識可靠，不讓（可能不準的）LLM 否決，
# 以免把罕用字／文言古文誤殺。實測小模型(9b)會把可讀古文誤判為亂碼。
_LLM_VETO_MAX_CONF = 0.92


def assess_segment(
    text: str, confidence: float, settings: Settings, use_llm: bool = True
) -> Assessment:
    """
    綜合判定：

    - 啟發式（簡中雜字 / 單字重複 / 低信心 / 低可讀字比例）一旦命中即標記，
      這是最可靠的離線訊號。
    - LLM sanity check 只能在「OCR 信心未達 _LLM_VETO_MAX_CONF」時才有否決權；
      高信心欄位以 OCR 為準，避免小模型把文言古文誤判成亂碼（實測有此問題）。
    """
    h = heuristic_assess(text, confidence)
    if not use_llm:
        return h
    if not h.ok:
        # 啟發式已判不可讀，無需再問 LLM
        return h
    llm = llm_sanity_check(text, settings)
    if llm is None:
        return h  # LLM 不可用，退回啟發式
    if llm.ok:
        return h  # LLM 也認為可讀
    # LLM 認為不可讀：僅在信心不夠高時採信
    if confidence and confidence >= _LLM_VETO_MAX_CONF:
        return Assessment(
            ok=True,
            reason="",
            method="heuristic+llm(高信心，忽略LLM否決)",
            simplified_ratio=h.simplified_ratio,
            repeat_ratio=h.repeat_ratio,
        )
    return Assessment(
        ok=False,
        reason=llm.reason or "LLM:判為不可讀",
        method="heuristic+llm",
        simplified_ratio=h.simplified_ratio,
        repeat_ratio=h.repeat_ratio,
    )
