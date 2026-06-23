"""Surya OCR/layout benchmark pipeline."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, List, Optional

from PIL import Image

from .config import Settings
from .pipeline_models import EnginePageResult, Segment
from .quality import assess_segment
from .reading_order import TextBox
from .utils import basic_clean_cjk, log


def _value(obj: Any, name: str, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _strip_html(text: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", text or "", flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    return text.strip()


def _bbox_to_polygon(bbox) -> list[tuple[float, float]]:
    if not bbox or len(bbox) < 4:
        return [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _polygon(poly, bbox=None) -> list[tuple[float, float]]:
    if poly:
        try:
            return [(float(p[0]), float(p[1])) for p in poly]
        except Exception:
            pass
    return _bbox_to_polygon(bbox)


def _blocks_to_result(
    blocks: list[Any],
    page_index: int,
    source: str,
    settings: Settings,
) -> EnginePageResult:
    boxes: List[TextBox] = []
    segments: List[Segment] = []
    raw_lines: List[str] = []
    ordered = sorted(
        blocks,
        key=lambda b: (
            _value(b, "position", 10**9),
            _value(b, "reading_order", 10**9),
        ),
    )
    for idx, block in enumerate(ordered, start=1):
        text = (
            _value(block, "text", "")
            or _strip_html(_value(block, "html", ""))
            or _value(block, "content", "")
        ).strip()
        if not text:
            continue
        conf = float(_value(block, "confidence", 0.0) or 0.0)
        polygon = _polygon(_value(block, "polygon", None), _value(block, "bbox", None))
        raw_lines.append(text)
        boxes.append(TextBox(text=text, box=polygon, confidence=conf))
        assessment = assess_segment(text, conf, settings, use_llm=False)
        cleaned = basic_clean_cjk(text) if assessment.ok else f"[uncertain: {text}]"
        segments.append(
            Segment(
                index=len(segments) + 1,
                raw=text,
                confidence=conf,
                ok=assessment.ok,
                reason=assessment.reason,
                cleaned=cleaned,
            )
        )
    avg = sum(b.confidence for b in boxes) / len(boxes) if boxes else 0.0
    return EnginePageResult(
        page_index=page_index,
        source=source,
        engine="surya",
        raw_ocr="\n".join(raw_lines),
        segments=segments,
        boxes=boxes,
        avg_confidence=avg,
        num_boxes=len(boxes),
        used_layout_order=True,
        model_name="surya",
    )


def run_surya(
    pages: List[Path],
    output_dir: Path,
    settings: Settings,
) -> List[EnginePageResult]:
    """Run local Surya OCR/layout. Fails soft when Surya/backends are unavailable."""
    del output_dir
    try:
        from surya.inference import SuryaInferenceManager
        from surya.layout import LayoutPredictor
        from surya.recognition import RecognitionPredictor
    except Exception as e:
        msg = (
            "Surya 未安裝或無法匯入。請安裝 `pip install surya-ocr`，並依 Surya "
            "文件準備本地 vllm 或 llama.cpp 後端。"
        )
        log(f"[Surya] {msg} ({e})")
        return [
            EnginePageResult(
                page_index=i,
                source=p.name,
                engine="surya",
                error=msg,
            )
            for i, p in enumerate(pages, start=1)
        ]

    results: List[EnginePageResult] = []
    try:
        manager = SuryaInferenceManager()
        layout_predictor = LayoutPredictor(manager)
        recognition_predictor = RecognitionPredictor(manager)
    except Exception as e:
        msg = f"Surya 本地 inference backend 無法啟動：{e}"
        log(f"[Surya] {msg}")
        return [
            EnginePageResult(page_index=i, source=p.name, engine="surya", error=msg)
            for i, p in enumerate(pages, start=1)
        ]

    for i, page in enumerate(pages, start=1):
        log(f"[Surya] 處理第 {i}/{len(pages)} 頁：{page.name}")
        try:
            image = Image.open(page).convert("RGB")
            layouts = layout_predictor([image])
            predictions = recognition_predictor([image], layouts)
            pred = predictions[0] if predictions else None
            blocks = _value(pred, "blocks", []) if pred is not None else []
            if not blocks:
                # Some Surya objects expose layout bboxes but not OCR text on failure.
                layout = layouts[0] if layouts else None
                blocks = _value(layout, "bboxes", []) if layout is not None else []
            res = _blocks_to_result(blocks, i, page.name, settings)
            if not res.segments:
                res.error = "Surya 未產生可用 OCR 文字。"
            results.append(res)
        except Exception as e:
            results.append(
                EnginePageResult(
                    page_index=i,
                    source=page.name,
                    engine="surya",
                    error=f"Surya OCR/layout 失敗：{e}",
                )
            )
    return results
