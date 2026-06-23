"""Local Qwen-VL OCR benchmark through Ollama vision support."""
from __future__ import annotations

from pathlib import Path
from typing import List

from .config import Settings
from .local_ollama import qwen_vl_ocr_image
from .pipeline_models import EnginePageResult, Segment
from .utils import basic_clean_cjk, split_paragraphs, log


def _segments_from_vlm_text(text: str) -> List[Segment]:
    paragraphs = split_paragraphs(text)
    if not paragraphs and text.strip():
        paragraphs = [line.strip() for line in text.splitlines() if line.strip()]
    segments: List[Segment] = []
    for idx, para in enumerate(paragraphs, start=1):
        cleaned = basic_clean_cjk(para)
        uncertain = "[uncertain]" in cleaned
        segments.append(
            Segment(
                index=idx,
                raw=para,
                confidence=0.0,
                ok=not uncertain,
                reason="[uncertain] marker from Qwen-VL" if uncertain else "",
                cleaned=cleaned,
            )
        )
    return segments


def run_qwen_vl(
    pages: List[Path],
    output_dir: Path,
    settings: Settings,
) -> List[EnginePageResult]:
    """Run local Qwen-VL. Does not call any cloud endpoint."""
    del output_dir
    results: List[EnginePageResult] = []
    for i, page in enumerate(pages, start=1):
        log(f"[Qwen-VL] 處理第 {i}/{len(pages)} 頁：{page.name}")
        text = qwen_vl_ocr_image(page, settings)
        if not text:
            results.append(
                EnginePageResult(
                    page_index=i,
                    source=page.name,
                    engine="qwen-vl",
                    model_name=settings.qwen_vl_model,
                    error=(
                        f"本地 Qwen-VL 未產生結果；請確認 Ollama 已啟動且已 "
                        f"`ollama pull {settings.qwen_vl_model}`。"
                    ),
                )
            )
            continue
        segments = _segments_from_vlm_text(text)
        results.append(
            EnginePageResult(
                page_index=i,
                source=page.name,
                engine="qwen-vl",
                model_name=settings.qwen_vl_model,
                raw_ocr=text,
                segments=segments,
                num_boxes=0,
                avg_confidence=0.0,
                used_layout_order=False,
            )
        )
    return results
