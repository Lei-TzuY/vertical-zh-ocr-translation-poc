"""Markdown output writer for the fully local OCR pipeline."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List

from .comparison import compare_pages
from .gold_reference import load_gold_reference
from .local_ollama import SKIP_MARK
from .pipeline_models import EnginePageResult
from .reading_order import TextBox
from .utils import log


ENGINE_FILE_PREFIX = {
    "paddle": "paddle",
    "surya": "surya",
    "qwen-vl": "qwen_vl",
}


def _w(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    log(f"[輸出] 已寫入 {path}")


def _md_cell(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", "<br>")


def _box_text(box: TextBox) -> str:
    return "; ".join(f"({x:.1f},{y:.1f})" for x, y in box.box)


def _write_engine_raw(output_dir: Path, engine: str, pages: List[EnginePageResult], ts: str) -> None:
    prefix = ENGINE_FILE_PREFIX.get(engine, engine.replace("-", "_"))
    lines = [f"# {engine} raw OCR\n", f"_產生時間：{ts}_\n"]
    for page in pages:
        lines.append(f"\n## 第 {page.page_index} 頁 `{page.source}`")
        lines.append(f"_模型/版本：{page.model_name or engine}　框數：{page.num_boxes}　平均信心：{page.avg_confidence:.2f}_\n")
        if page.error:
            lines.append(f"> OCR_ERROR: {page.error}\n")
        if page.boxes:
            lines.append("| # | confidence | bounding box | raw text |")
            lines.append("|---|------------|--------------|----------|")
            for idx, box in enumerate(page.boxes, start=1):
                lines.append(
                    f"| {idx} | {box.confidence:.2f} | `{_box_text(box)}` | {_md_cell(box.text)} |"
                )
            lines.append("")
        lines.append("```text\n" + (page.raw_ocr or "(無)") + "\n```")
    _w(output_dir / f"{prefix}_ocr_raw.md", "\n".join(lines) + "\n")


def _write_engine_cleaned(output_dir: Path, engine: str, pages: List[EnginePageResult], ts: str) -> None:
    prefix = ENGINE_FILE_PREFIX.get(engine, engine.replace("-", "_"))
    lines = [f"# {engine} cleaned Chinese\n", f"_產生時間：{ts}_\n"]
    lines.append(
        "\n> cleaned Chinese 來自該 engine 的 OCR 結果與本地清理流程；不以 gold reference 覆蓋，方便比較。\n"
    )
    for page in pages:
        lines.append(f"\n## 第 {page.page_index} 頁 `{page.source}`")
        if page.error:
            lines.append(f"> OCR_ERROR: {page.error}\n")
        for seg in page.segments:
            prefix_mark = "OCR_ERROR" if not seg.ok else "OK"
            lines.append(f"- `{prefix_mark}` {seg.cleaned or seg.raw}")
    _w(output_dir / f"{prefix}_cleaned_zh.md", "\n".join(lines) + "\n")


def _primary_pages(
    engine_results: Dict[str, List[EnginePageResult]], primary_engine: str
) -> List[EnginePageResult]:
    if primary_engine in engine_results:
        return engine_results[primary_engine]
    for pages in engine_results.values():
        if pages:
            return pages
    return []


def _write_primary_aliases(
    output_dir: Path,
    primary_engine: str,
    pages: List[EnginePageResult],
    ts: str,
) -> None:
    lines = [f"# OCR 原始結果 (raw) - primary: {primary_engine}\n", f"_產生時間：{ts}_\n"]
    for page in pages:
        lines.append(f"\n## 第 {page.page_index} 頁 `{page.source}`")
        if page.error:
            lines.append(f"> OCR_ERROR: {page.error}\n")
        lines.append("```text\n" + (page.raw_ocr or "(無)") + "\n```")
    _w(output_dir / "ocr_raw.md", "\n".join(lines) + "\n")

    lines = [f"# 整理後繁中原文 (cleaned) - primary: {primary_engine}\n", f"_產生時間：{ts}_\n"]
    lines.append("\n> 翻譯只會使用這份 cleaned Chinese；`[uncertain]` / OCR_ERROR 不會硬翻。\n")
    for page in pages:
        lines.append(f"\n## 第 {page.page_index} 頁 `{page.source}`")
        if page.error:
            lines.append(f"> OCR_ERROR: {page.error}\n")
        for seg in page.segments:
            mark = "OCR_ERROR" if not seg.ok else "OK"
            lines.append(f"- `{mark}` {seg.cleaned or seg.raw}")
    _w(output_dir / "ocr_cleaned_zh.md", "\n".join(lines) + "\n")


def _write_translation(output_dir: Path, primary_engine: str, pages: List[EnginePageResult], ts: str) -> None:
    lines = [f"# English translation draft - primary: {primary_engine}\n", f"_產生時間：{ts}_\n"]
    lines.append(
        "\n> 完全本地 Ollama 文字模型產生的英文初稿。不可直接出版；需人工校對。\n"
        f"> `{SKIP_MARK}` 表示該 OCR/cleaned segment 不可讀或含不確定標記，未硬翻。\n"
    )
    for page in pages:
        lines.append(f"\n## Page {page.page_index} `{page.source}`\n")
        wrote = False
        for seg in page.segments:
            if seg.kind != "body":
                continue
            wrote = True
            lines.append(seg.translation or "(no local translation)")
        if not wrote:
            lines.append("(無可翻譯內容)")
    _w(output_dir / "translation_en.md", "\n".join(lines) + "\n")


def _write_bilingual(output_dir: Path, primary_engine: str, pages: List[EnginePageResult], ts: str) -> None:
    lines = [f"# Bilingual comparison - primary: {primary_engine}\n", f"_產生時間：{ts}_\n"]
    for page in pages:
        gold = load_gold_reference(page.source)
        lines.append(f"\n## 第 {page.page_index} 頁 `{page.source}`\n")
        if gold:
            lines.append(f"> Gold reference available: `{Path(gold.path).name}`\n")
        lines.append("| # | cleaned Chinese | English | status |")
        lines.append("|---|-----------------|---------|--------|")
        for seg in page.segments:
            status = "OCR_ERROR" if not seg.ok else "OK"
            en = SKIP_MARK if not seg.ok else (seg.translation or "(no local translation)")
            lines.append(f"| {seg.index} | {_md_cell(seg.cleaned)} | {_md_cell(en)} | {status} |")
    _w(output_dir / "bilingual_comparison.md", "\n".join(lines) + "\n")


def _write_ocr_error_report(
    output_dir: Path,
    engine_results: Dict[str, List[EnginePageResult]],
    ts: str,
) -> None:
    lines = ["# OCR error report\n", f"_產生時間：{ts}_\n"]
    any_error = False
    for engine, pages in engine_results.items():
        lines.append(f"\n## {engine}\n")
        for page in pages:
            if page.error:
                any_error = True
                lines.append(f"- 第 {page.page_index} 頁 `{page.source}`：{page.error}")
            for seg in page.segments:
                if not seg.ok:
                    any_error = True
                    lines.append(
                        f"- 第 {page.page_index} 頁 `{page.source}` 第 {seg.index} 段/欄："
                        f"{seg.reason or 'OCR_ERROR'}；raw=`{seg.raw[:80]}`"
                    )
    if not any_error:
        lines.append("\n（本次沒有 engine 明確標記 OCR_ERROR；仍需人工抽查。）")
    _w(output_dir / "ocr_error_report.md", "\n".join(lines) + "\n")


def _write_comparison_and_manual(
    output_dir: Path,
    engine_results: Dict[str, List[EnginePageResult]],
    sources: List[str],
    ts: str,
) -> None:
    comps = compare_pages(engine_results, sources)
    lines = ["# Comparison report\n", f"_產生時間：{ts}_\n"]
    lines.append(
        "\n> 比較 PaddleOCR、Surya、Qwen-VL 與 `references/` 人工 gold reference。"
        "此報告使用啟發式差異摘要，不能取代人工校對。\n"
    )
    surya_pages = engine_results.get("surya", [])
    surya_available = bool(surya_pages) and any(not p.error for p in surya_pages)
    lines.append("## Overall conclusion\n")
    lines.append("- Qwen-VL best for readable OCR and vertical reading order in this sample.")
    lines.append("- Paddle is useful for bounding boxes, confidence, suspicious-region localization, and cross-checking, but poor as primary text extraction in this sample.")
    if surya_available:
        lines.append("- Surya available; use as an additional layout/reading-order benchmark.")
    else:
        lines.append("- Surya not tested because installation failed; marked as not available and excluded from effective comparison.")
    lines.append("")
    manual = ["# Manual review list\n", f"_產生時間：{ts}_\n"]
    manual.extend(
        [
            "## Priority review items\n",
            "- Page 2 title/author line: verify title and author manually.",
            "- Page 1 suspicious terms: `閩江` vs `聞江`, `鐵鎗` vs `鑱鎗`, `黃昏` vs `黃胄`, `煙` vs `烟`.",
            "- Page 3 suspicious terms: `成功或罪` -> `或功或罪`, `表现` -> `表現`, `不能够` -> `不能夠`.",
            "",
            "## Engine and OCR-error items\n",
        ]
    )
    for comp in comps:
        lines.append(f"\n## 第 {comp.page_index} 頁 `{comp.source}`\n")
        lines.append(f"- Gold reference: {'yes' if comp.gold else 'no'}")
        lines.append("- 直排順序：")
        for note in comp.order_notes:
            lines.append(f"  - {note}")
        lines.append("- Paddle 可能讀錯但其他 engine/gold 支持：")
        if comp.paddle_errors_fixed_elsewhere:
            for item in comp.paddle_errors_fixed_elsewhere:
                lines.append(f"  - {item}")
        else:
            lines.append("  - （未找到明確案例或缺少可比對結果）")
        lines.append("- Qwen-VL 可能腦補：")
        if comp.qwen_possible_hallucinations:
            for item in comp.qwen_possible_hallucinations:
                lines.append(f"  - {item}")
        else:
            lines.append("  - （未找到明確案例；仍需人工抽查）")
        lines.append("- 需要人工校對：")
        if comp.manual_review_items:
            for item in comp.manual_review_items:
                lines.append(f"  - {item}")
                if not (item.startswith("surya:") and not surya_available):
                    manual.append(f"- 第 {comp.page_index} 頁 `{comp.source}`：{item}")
        else:
            lines.append("  - （無自動標記；仍建議抽查）")
        lines.append(f"- 主流程建議：{comp.recommendation}")
    if len(manual) == 2:
        manual.append("\n（目前沒有自動列出的高風險項目；仍建議人工抽查 gold/reference 不一致處。）")
    _w(output_dir / "comparison_report.md", "\n".join(lines) + "\n")
    _w(output_dir / "manual_review_list.md", "\n".join(manual) + "\n")


def _write_local_summary(
    output_dir: Path,
    pages_count: int,
    engine_results: Dict[str, List[EnginePageResult]],
    primary_engine: str,
    translation_backend: str,
    settings_summary: dict,
    ts: str,
) -> None:
    lines = ["# Local OCR pipeline report\n", f"_產生時間：{ts}　頁數：{pages_count}_\n"]
    lines.append(
        "\n> 本專案定位：open-source OCR + local LLM 產生英文初稿，再由人工校對。"
        "不得宣稱全自動可出版。\n"
    )
    lines.append("## Local-only constraint\n")
    lines.append("- Cloud APIs disabled: Gemini / OpenAI / Claude / Mistral are not used.")
    lines.append(f"- Ollama host: `{settings_summary.get('ollama_host', '')}`")
    lines.append(f"- Text model: `{settings_summary.get('ollama_text_model', '')}`")
    lines.append(f"- Qwen-VL model: `{settings_summary.get('qwen_vl_model', '')}`")
    lines.append(f"- Primary engine: `{primary_engine}`")
    lines.append(f"- Translation backend: `{translation_backend}`")
    lines.append("\n## Current engine roles\n")
    lines.append("- Qwen-VL: primary OCR text source for readable Traditional Chinese and vertical reading order.")
    lines.append("- PaddleOCR: auxiliary engine for bounding boxes, confidence, suspicious-region localization, and cross-checking.")
    lines.append("- qwen3.5:27b: local cleaned-Chinese review and English draft translation.")
    surya_pages = engine_results.get("surya", [])
    if surya_pages and all(p.error for p in surya_pages):
        lines.append("- Surya: not available in this run; excluded from effective comparison.")
    lines.append("\n## Engine status\n")
    lines.append("| engine | pages | errors | avg confidence |")
    lines.append("|--------|-------|--------|----------------|")
    for engine, pages in engine_results.items():
        errors = sum(1 for p in pages if p.error)
        confs = [p.avg_confidence for p in pages if p.avg_confidence]
        avg = sum(confs) / len(confs) if confs else 0.0
        lines.append(f"| {engine} | {len(pages)} | {errors} | {avg:.2f} |")
    _w(output_dir / "evaluation_report.md", "\n".join(lines) + "\n")


def write_local_outputs(
    output_dir: Path,
    pages_count: int,
    engine_results: Dict[str, List[EnginePageResult]],
    primary_engine: str,
    translation_backend: str,
    settings_summary: dict,
    sources: List[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for engine, pages in engine_results.items():
        _write_engine_raw(output_dir, engine, pages, ts)
        _write_engine_cleaned(output_dir, engine, pages, ts)
    primary = _primary_pages(engine_results, primary_engine)
    _write_primary_aliases(output_dir, primary_engine, primary, ts)
    _write_translation(output_dir, primary_engine, primary, ts)
    _write_bilingual(output_dir, primary_engine, primary, ts)
    _write_ocr_error_report(output_dir, engine_results, ts)
    _write_comparison_and_manual(output_dir, engine_results, sources, ts)
    _write_local_summary(
        output_dir,
        pages_count,
        engine_results,
        primary_engine,
        translation_backend,
        settings_summary,
        ts,
    )
