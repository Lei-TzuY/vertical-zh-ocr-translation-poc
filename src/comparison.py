"""Comparison helpers for PaddleOCR, Surya, Qwen-VL, and gold references."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .gold_reference import GoldReference, load_gold_reference
from .pipeline_models import EnginePageResult


def normalize_for_compare(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def page_text(page: Optional[EnginePageResult]) -> str:
    if page is None:
        return ""
    return normalize_for_compare(page.cleaned_ocr or page.raw_ocr)


@dataclass
class PageComparison:
    page_index: int
    source: str
    gold: Optional[GoldReference] = None
    order_notes: List[str] = field(default_factory=list)
    paddle_errors_fixed_elsewhere: List[str] = field(default_factory=list)
    qwen_possible_hallucinations: List[str] = field(default_factory=list)
    manual_review_items: List[str] = field(default_factory=list)
    recommendation: str = ""


def _ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(a=a, b=b).ratio()


def _first_excerpt(text: str, n: int = 12) -> str:
    return normalize_for_compare(text)[:n]


def _diff_excerpts(a: str, b: str, limit: int = 12) -> List[tuple[str, str]]:
    """Return short differing excerpts from a->b."""
    out: List[tuple[str, str]] = []
    sm = difflib.SequenceMatcher(a=a, b=b)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        got = a[i1:i2]
        expected = b[j1:j2]
        if got or expected:
            out.append((got[:limit], expected[:limit]))
        if len(out) >= 8:
            break
    return out


def _find_page(pages: List[EnginePageResult], source: str) -> Optional[EnginePageResult]:
    for page in pages:
        if page.source == source:
            return page
    return None


def compare_pages(
    engine_results: Dict[str, List[EnginePageResult]],
    sources: List[str],
) -> List[PageComparison]:
    comparisons: List[PageComparison] = []
    for idx, source in enumerate(sources, start=1):
        comp = PageComparison(page_index=idx, source=source, gold=load_gold_reference(source))
        pages = {
            name: _find_page(results, source) for name, results in engine_results.items()
        }
        texts = {name: page_text(page) for name, page in pages.items()}
        gold_text = normalize_for_compare(comp.gold.text) if comp.gold else ""

        if comp.gold:
            expected_start = _first_excerpt(comp.gold.text)
            for name, text in texts.items():
                page = pages[name]
                if not page or page.error:
                    if name == "surya":
                        comp.order_notes.append("surya: not available；本次不列入有效比較。")
                    else:
                        comp.order_notes.append(f"{name}: 無可用結果，無法判斷順序。")
                elif expected_start and expected_start in text[: max(40, len(expected_start) * 3)]:
                    comp.order_notes.append(f"{name}: 開頭接近 gold，閱讀順序初步正確。")
                else:
                    comp.order_notes.append(f"{name}: 開頭未對上 gold，需檢查直排欄序。")

            paddle_text = texts.get("paddle", "")
            surya_text = texts.get("surya", "")
            qwen_text = texts.get("qwen-vl", "")
            for got, expected in _diff_excerpts(paddle_text, gold_text):
                fixed_by = []
                if expected and expected in surya_text:
                    fixed_by.append("Surya")
                if expected and expected in qwen_text:
                    fixed_by.append("Qwen-VL")
                if fixed_by:
                    comp.paddle_errors_fixed_elsewhere.append(
                        f"Paddle `{got or '∅'}` -> gold `{expected}`；{', '.join(fixed_by)} 含 gold 片段。"
                    )

            for got, expected in _diff_excerpts(qwen_text, gold_text):
                if got and got not in paddle_text and got not in surya_text:
                    comp.qwen_possible_hallucinations.append(
                        f"Qwen-VL 多出/替換 `{got}`；gold 對應 `{expected or '∅'}`。"
                    )
        else:
            comp.order_notes.append("無 gold reference；只能用 engine 間差異做人工檢查。")

        for name, page in pages.items():
            if page is None:
                comp.manual_review_items.append(f"{name}: 未執行。")
                continue
            if page.error:
                comp.manual_review_items.append(f"{name}: {page.error}")
            for seg in page.segments:
                if not seg.ok or "[uncertain]" in seg.cleaned:
                    comp.manual_review_items.append(
                        f"{name} 第 {seg.index} 段/欄需校對：{seg.reason or seg.cleaned[:24]}"
                    )

        scored = []
        if gold_text:
            for name, text in texts.items():
                scored.append((name, _ratio(text, gold_text)))
            scored.sort(key=lambda item: item[1], reverse=True)
            if scored:
                best, score = scored[0]
                if best == "qwen-vl":
                    comp.recommendation = (
                        f"Qwen-VL 與 gold 相似度最高({score:.0%})，在本樣本最適合作為"
                        " readable OCR 與直排順序主流程；Paddle 保留作 bounding boxes、"
                        "confidence 與可疑區域定位輔助。"
                    )
                else:
                    comp.recommendation = (
                        f"{best} 與 gold 相似度最高({score:.0%})；但依目前實測策略，"
                        "仍以 Qwen-VL 作主文字來源，Paddle 作定位與交叉比對。"
                    )
        else:
            comp.recommendation = "無 gold reference；預設 Qwen-VL 作主文字來源，PaddleOCR 作定位與交叉比對。"

        comparisons.append(comp)
    return comparisons
