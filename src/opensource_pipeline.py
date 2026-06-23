"""
PaddleOCR 主流程。

步驟：
  1. 影像前處理（去陰影/去斜/灰階/對比/去噪/裁邊）。
  2. OCR：
       - 使用 PaddleOCR（lang='chinese_cht' 繁中，預設要求 PP-OCRv5）。
  3. 直排閱讀順序重建（右到左欄、欄內上到下）。
  4. 輸出 raw OCR 與 cleaned OCR 兩版。

每一步都儘量「失敗不中斷整體」，並回報該頁的狀態與信心值，
讓評估報告能誠實呈現效果。
"""
from __future__ import annotations

import os
import re

# --- PaddlePaddle 3.3.x 相容性設定（必須在 import paddle 之前）---
# 3.3.1 的新 IR(PIR)+oneDNN 路徑對部分 OCR 模型會丟
#   NotImplementedError: ConvertPirAttribute2RuntimeAttribute ...
# 關閉 PIR 即可正常推論。若未來換版本可移除這兩行。
os.environ.setdefault("FLAGS_enable_pir_api", "0")
# 已安裝/快取模型後允許離線執行，避免每次檢查遠端模型來源。
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import Settings
from .pipeline_models import EnginePageResult, Segment
from .preprocess import PreprocessOptions, preprocess_image
from .quality import Assessment, assess_segment
from .reading_order import TextBox, group_vertical_rtl
from .utils import basic_clean_cjk, log

OpenSourcePageResult = EnginePageResult


# ---------- PaddleOCR ----------

_PADDLE_CACHE = {}


def _get_paddle(lang: str = "chinese_cht", ocr_version: str = "PP-OCRv5"):
    """延遲初始化 PaddleOCR 3.x（首次會下載模型，需要網路）。"""
    cache_key = (lang, ocr_version)
    if cache_key in _PADDLE_CACHE:
        return _PADDLE_CACHE[cache_key]
    try:
        from paddleocr import PaddleOCR
    except ImportError:
        raise ImportError(
            "未安裝 PaddleOCR。請安裝：pip install paddlepaddle paddleocr\n"
            "（若安裝 paddlepaddle 失敗，請見 README『PaddleOCR 安裝』段落）"
        )
    log(f"[PaddleOCR] 初始化模型（lang={lang}, ocr_version={ocr_version}），首次執行需下載模型...")
    # PaddleOCR 3.x 參數：
    #   use_textline_orientation  取代舊版 use_angle_cls（處理直/橫排與旋轉字）
    #   use_doc_orientation_classify / use_doc_unwarping  關閉以加速（舊書頁已前處理）
    #   enable_mkldnn=False  搭配 FLAGS_enable_pir_api=0 規避 3.3.1 oneDNN bug
    kwargs = dict(
        lang=lang,
        use_textline_orientation=True,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        enable_mkldnn=False,
    )
    if ocr_version:
        kwargs["ocr_version"] = ocr_version
    try:
        ocr = PaddleOCR(**kwargs)
    except TypeError:
        kwargs.pop("ocr_version", None)
        log("[PaddleOCR] 目前版本不支援 ocr_version 參數，改用套件預設模型。")
        ocr = PaddleOCR(**kwargs)
    _PADDLE_CACHE[cache_key] = ocr
    return ocr


def _ocr_paddle(
    image: np.ndarray, lang: str = "chinese_cht", ocr_version: str = "PP-OCRv5"
) -> List[TextBox]:
    ocr = _get_paddle(lang, ocr_version)
    # PaddleOCR 預期 3 通道影像；前處理後的灰階(2D)需轉回 BGR
    if image.ndim == 2:
        import cv2

        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    # PaddleOCR 3.x 用 predict()，回傳含 rec_texts / rec_scores / rec_polys 的結果物件
    result = ocr.predict(image)
    boxes: List[TextBox] = []
    if not result:
        return boxes
    r = result[0]
    texts = r.get("rec_texts", []) or []
    scores = r.get("rec_scores", []) or []
    polys = r.get("rec_polys", None)
    if polys is None:
        polys = r.get("dt_polys", None)
    for i, text in enumerate(texts):
        try:
            conf = float(scores[i]) if i < len(scores) else 0.0
            poly = polys[i] if polys is not None and i < len(polys) else None
            if poly is not None:
                box = [(float(p[0]), float(p[1])) for p in np.array(poly)]
            else:
                box = [(0.0, float(i)), (1.0, float(i)), (1.0, float(i) + 1), (0.0, float(i) + 1)]
            boxes.append(TextBox(text=text, box=box, confidence=conf))
        except Exception:
            continue
    return boxes


def _avg_conf(boxes: List[TextBox]) -> float:
    return sum(b.confidence for b in boxes) / len(boxes) if boxes else 0.0


def _ocr_paddle_adaptive(
    image: np.ndarray,
    lang: str = "chinese_cht",
    ocr_version: str = "PP-OCRv5",
    conf_threshold: float = 0.85,
) -> List[TextBox]:
    """
    自適應放大：先用原圖 OCR，若平均信心偏低（常見於小字、密排的舊書頁），
    自動放大 2 倍重試，並保留信心較高的結果。

    實測：密排小字頁原圖平均信心 ~0.49，放大 2x 後可達 ~0.93。
    """
    import cv2

    boxes = _ocr_paddle(image, lang, ocr_version)
    avg = _avg_conf(boxes)
    # 圖不過大時才放大（避免記憶體爆掉）；門檻以下才重試
    if avg < conf_threshold and max(image.shape[:2]) < 3000:
        log(f"      平均信心 {avg:.2f} 偏低，放大 2x 重試...")
        up = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        boxes_up = _ocr_paddle(up, lang, ocr_version)
        if _avg_conf(boxes_up) > avg:
            # 座標縮回原尺度（不影響閱讀順序，僅為一致性）
            for b in boxes_up:
                b.box = [(p[0] / 2.0, p[1] / 2.0) for p in b.box]
            log(f"      放大後信心 {_avg_conf(boxes_up):.2f}，採用放大結果。")
            return boxes_up
    return boxes


# ---------- Tesseract（備援）----------


def _ocr_tesseract(
    image: np.ndarray, vertical: bool = True, tesseract_cmd: str = ""
) -> List[TextBox]:
    try:
        import pytesseract
    except ImportError:
        raise ImportError(
            "未安裝 pytesseract。請安裝：pip install pytesseract\n"
            "並另外安裝 Tesseract 程式本體與 chi_tra 語言包（見 README）。"
        )
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    # 直排優先用 chi_tra_vert；若語言包沒裝，退回 chi_tra
    lang = "chi_tra_vert" if vertical else "chi_tra"
    # psm 5 = 假設單一直排文字區塊
    config = "--psm 5" if vertical else "--psm 3"
    try:
        from PIL import Image

        pil = Image.fromarray(image)
        data = pytesseract.image_to_data(
            pil, lang=lang, config=config,
            output_type=pytesseract.Output.DICT,
        )
    except pytesseract.TesseractError:
        # 語言包缺失：退回 chi_tra
        log("[Tesseract] chi_tra_vert 不可用，退回 chi_tra。")
        from PIL import Image

        pil = Image.fromarray(image)
        data = pytesseract.image_to_data(
            pil, lang="chi_tra", config="--psm 5",
            output_type=pytesseract.Output.DICT,
        )

    boxes: List[TextBox] = []
    n = len(data["text"])
    for i in range(n):
        text = data["text"][i].strip()
        if not text:
            continue
        x, y, w, h = (
            data["left"][i], data["top"][i],
            data["width"][i], data["height"][i],
        )
        conf = float(data["conf"][i]) / 100.0 if data["conf"][i] not in ("-1", -1) else 0.0
        box = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        boxes.append(TextBox(text=text, box=box, confidence=max(conf, 0.0)))
    return boxes


# ---------- 主流程 ----------


def _options_for_level(level: str, engine: str) -> PreprocessOptions:
    """
    依前處理強度產生選項。

    重要實測心得：PaddleOCR 自帶前處理，對「原始彩色圖」效果最好；
    若再套用灰階/去噪/去斜等步驟，反而會大幅降低辨識率（產生大量雜字）。
    因此 paddle 預設用 'none'（原圖直送），tesseract 則需要灰階/二值化才好。

    level:
      - none   原圖直送（PaddleOCR 建議）
      - light  灰階 + 去斜 + 裁邊
      - full   全部步驟（去陰影/對比/去噪/去斜/裁邊；舊書嚴重髒污時可試）
      - auto   paddle->none，tesseract->light
    """
    if level == "auto":
        level = "none" if engine == "paddle" else "light"
    if level == "none":
        return PreprocessOptions(
            grayscale=False, remove_shadow=False, enhance_contrast=False,
            denoise=False, deskew=False, crop_border=False, binarize=False,
        )
    if level == "light":
        return PreprocessOptions(
            grayscale=True, remove_shadow=False, enhance_contrast=False,
            denoise=False, deskew=True, crop_border=True,
            binarize=(engine == "tesseract"),
        )
    # full
    return PreprocessOptions(
        grayscale=True, remove_shadow=True, enhance_contrast=True,
        denoise=True, deskew=True, crop_border=True,
        binarize=(engine == "tesseract"),
    )


_PAGENUM_RE = re.compile(r"^[\s\d〇一二三四五六七八九十百]+$")
_CJK_RE = re.compile(r"[㐀-鿿]")
_SENTENCE_END = tuple("。！？；!?」』）)]")
_FRAGMENT_END = tuple("。！？；，、,.!?」』")


def _is_page_number(text: str) -> bool:
    """孤立的頁碼：純數字（阿拉伯或中文數字）且很短。"""
    t = text.strip()
    return len(t) <= 4 and bool(_PAGENUM_RE.match(t))


def _weighted_confidence(boxes: List[TextBox]) -> float:
    total = 0
    weighted = 0.0
    for b in boxes:
        n = max(len(b.text.strip()), 1)
        total += n
        weighted += b.confidence * n
    return weighted / total if total else 0.0


def _combined_box(boxes: List[TextBox]) -> List[tuple[float, float]]:
    points = [p for b in boxes for p in b.box]
    if not points:
        return [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [
        (min(xs), min(ys)),
        (max(xs), min(ys)),
        (max(xs), max(ys)),
        (min(xs), max(ys)),
    ]


def _column_to_box(column: List[TextBox]) -> Optional[TextBox]:
    boxes = [b for b in column if b.text.strip()]
    if not boxes:
        return None
    text = "".join(b.text.strip() for b in boxes)
    return TextBox(
        text=text,
        box=_combined_box(boxes),
        confidence=_weighted_confidence(boxes),
    )


def _is_orphan_fragment(box: TextBox) -> bool:
    """
    判斷是否為疑似續字碎片。

    短碎片（如 `巴。`）常是上一欄或上一句末尾的殘段；先合併到前一
    個未完結 segment，再交給 cleaned/gold/人工校對處理。
    """
    text = re.sub(r"\s+", "", box.text.strip())
    if not text or _is_page_number(text):
        return False
    cjk_len = len(_CJK_RE.findall(text))
    if cjk_len == 0 or cjk_len > 3 or len(text) > 4:
        return False
    return box.confidence < 0.86 or text.endswith(_FRAGMENT_END)


def _merge_orphan_fragments(boxes: List[TextBox]) -> List[TextBox]:
    merged: List[TextBox] = []
    for box in boxes:
        text = box.text.strip()
        if (
            merged
            and _is_orphan_fragment(box)
            and not _is_page_number(merged[-1].text)
            and not merged[-1].text.rstrip().endswith(_SENTENCE_END)
        ):
            prev = merged[-1]
            prev_len = max(len(prev.text), 1)
            frag_len = max(len(text), 1)
            prev.text = prev.text.rstrip() + text
            prev.confidence = (
                (prev.confidence * prev_len) + (box.confidence * frag_len)
            ) / (prev_len + frag_len)
            continue
        merged.append(box)
    return merged


def _ordered_segment_boxes(boxes: List[TextBox]) -> List[TextBox]:
    columns = group_vertical_rtl(boxes)
    column_boxes = []
    for col in columns:
        combined = _column_to_box(col)
        if combined is not None:
            column_boxes.append(combined)
    return _merge_orphan_fragments(column_boxes)


def _build_segments(
    boxes: List[TextBox], settings: Settings, use_llm: bool
) -> List[Segment]:
    """
    把 OCR 文字框轉成「逐欄、已排序、已過品質閘門」的 segment 清單。

    - 直排閱讀順序：右到左欄、欄內上到下（每欄已是一整段文字）。
    - 頁碼獨立成 kind='page_number'，不與正文混在一起、不送翻譯。
    - 正文每欄過品質閘門：壞欄 ok=False，cleaned 標 [uncertain: 原文]。
    """
    ordered = _ordered_segment_boxes(boxes)
    segments: List[Segment] = []
    for idx, b in enumerate(ordered, start=1):
        raw = b.text.strip()
        if not raw:
            continue
        seg = Segment(index=idx, raw=raw, confidence=b.confidence)
        if _is_page_number(raw):
            seg.kind = "page_number"
            seg.ok = True
            seg.cleaned = f"[頁碼: {raw}]"
            segments.append(seg)
            continue
        # 正文：過品質閘門
        a: Assessment = assess_segment(raw, b.confidence, settings, use_llm=use_llm)
        seg.ok = a.ok
        seg.reason = a.reason
        if a.ok:
            # 只做保守清理，不腦補修字
            seg.cleaned = basic_clean_cjk(raw)
        else:
            # 不可讀：誠實標記，保留原始 OCR 文字供人工判讀
            seg.cleaned = f"[uncertain: {raw}]"
        segments.append(seg)
    return segments


def run_opensource(
    pages: List[Path],
    output_dir: Path,
    settings: Settings,
    ocr_engine: str = "paddle",
    tesseract_cmd: str = "",
    preprocess_level: str = "auto",
    save_preprocessed: bool = True,
    use_llm_gate: bool = True,
) -> List[OpenSourcePageResult]:
    """
    對每頁執行 PaddleOCR + 品質閘門。ocr_engine 保留相容參數，但主流程使用 paddle。
    preprocess_level: 'auto' | 'none' | 'light' | 'full'（見 _options_for_level）。
    use_llm_gate: 是否額外用 Ollama 做 sanity check（Ollama 不在線會自動退回啟發式）。
    回傳每頁結果（即使某頁失敗也會回報，不中斷整體）。
    """
    opts = _options_for_level(preprocess_level, ocr_engine)
    debug_dir = output_dir / "preprocessed"
    results: List[OpenSourcePageResult] = []

    for i, page in enumerate(pages, start=1):
        log(f"[PaddleOCR] 處理第 {i}/{len(pages)} 頁：{page.name}")
        res = OpenSourcePageResult(page_index=i, source=page.name, engine="paddle")
        try:
            save_to = (debug_dir / f"page_{i:03d}_pre.png") if save_preprocessed else None
            image = preprocess_image(page, opts=opts, save_to=save_to)

            if ocr_engine == "tesseract":
                boxes = _ocr_tesseract(image, vertical=True, tesseract_cmd=tesseract_cmd)
            else:
                boxes = _ocr_paddle_adaptive(
                    image,
                    lang=settings.paddle_lang,
                    ocr_version=settings.paddle_ocr_version,
                )

            res.num_boxes = len(boxes)
            res.boxes = boxes
            res.model_name = settings.paddle_ocr_version
            if boxes:
                res.avg_confidence = sum(b.confidence for b in boxes) / len(boxes)
                # raw：依 OCR 原順序（未重排）
                res.raw_ocr = "\n".join(b.text for b in boxes)
                # 逐欄重排 + 品質閘門
                res.segments = _build_segments(boxes, settings, use_llm_gate)
            else:
                res.error = "OCR 未偵測到文字（可能影像品質太差或前處理過頭）"
        except ImportError as e:
            res.error = str(e)
            log(f"      {res.error}")
        except Exception as e:
            res.error = f"OCR 失敗：{e}"
            log(f"      {res.error}")
        log(
            f"      偵測 {res.num_boxes} 欄，平均信心 {res.avg_confidence:.2f}，"
            f"cleaned {len(res.segments)} 欄，標記不可讀 {res.num_flagged} 欄"
        )
        results.append(res)
    return results


def run_paddle(
    pages: List[Path],
    output_dir: Path,
    settings: Settings,
    preprocess_level: str = "auto",
    save_preprocessed: bool = True,
    use_llm_gate: bool = False,
) -> List[OpenSourcePageResult]:
    return run_opensource(
        pages=pages,
        output_dir=output_dir,
        settings=settings,
        ocr_engine="paddle",
        preprocess_level=preprocess_level,
        save_preprocessed=save_preprocessed,
        use_llm_gate=use_llm_gate,
    )
