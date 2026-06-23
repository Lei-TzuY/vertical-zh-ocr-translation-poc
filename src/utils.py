"""通用工具：載入輸入頁、PDF 轉圖、簡易日誌、文字清理。"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List

# 支援的影像副檔名
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def log(msg: str) -> None:
    """統一印訊息到 stderr，避免污染可能被導向檔案的 stdout。"""
    print(msg, file=sys.stderr, flush=True)


def die(msg: str, hint: str = "") -> "NoReturn":  # type: ignore[name-defined]
    """印出清楚的錯誤訊息（含解法）後結束程式。"""
    log(f"\n[錯誤] {msg}")
    if hint:
        log(f"[解法] {hint}")
    sys.exit(1)


def load_pages(input_path: str, dpi: int = 300) -> List[Path]:
    """
    把使用者輸入轉成一串「頁面圖片」的路徑清單。

    - 輸入是圖片  -> 直接回傳該圖片。
    - 輸入是 PDF  -> 用 PyMuPDF 逐頁渲染成 PNG，存到 PDF 同層的暫存資料夾。
    - 輸入是資料夾 -> 收集裡面所有圖片（排序後）。

    回傳：頁面圖片 Path 清單（依頁序）。
    """
    p = Path(input_path)
    if not p.exists():
        die(
            f"找不到輸入路徑：{input_path}",
            "請確認檔名與路徑正確，或把檔案放進 input/ 資料夾。",
        )

    # 資料夾：收集所有圖片
    if p.is_dir():
        pages = sorted(
            [f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS]
        )
        if not pages:
            die(
                f"資料夾 {input_path} 內沒有支援的圖片。",
                f"支援副檔名：{', '.join(sorted(IMAGE_EXTS))}",
            )
        return pages

    # 單一圖片
    if p.suffix.lower() in IMAGE_EXTS:
        return [p]

    # PDF
    if p.suffix.lower() == ".pdf":
        return _pdf_to_images(p, dpi=dpi)

    die(
        f"不支援的輸入格式：{p.suffix}",
        "請提供 PDF，或 PNG/JPG 等圖片，或裝有圖片的資料夾。",
    )
    return []  # 不會執行到，純為型別檢查


def _pdf_to_images(pdf_path: Path, dpi: int = 300) -> List[Path]:
    """用 PyMuPDF 把 PDF 每頁轉成 PNG。"""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        die(
            "需要 PyMuPDF 才能讀取 PDF，但尚未安裝。",
            "請執行：pip install PyMuPDF",
        )

    out_dir = pdf_path.parent / f"_{pdf_path.stem}_pages"
    out_dir.mkdir(exist_ok=True)

    log(f"[PDF] 轉換 {pdf_path.name} -> 圖片（{dpi} dpi）...")
    zoom = dpi / 72.0  # PDF 預設 72 dpi，放大倍率
    matrix = fitz.Matrix(zoom, zoom)

    pages: List[Path] = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=matrix)
            out_file = out_dir / f"page_{i:03d}.png"
            pix.save(str(out_file))
            pages.append(out_file)
            log(f"      第 {i} 頁 -> {out_file.name}")
    return pages


# ---------- 文字清理（不需 LLM 的基本整理）----------

# 全形/半形標點對照已交由 LLM 處理；這裡只做最保守、無語意風險的清理。
_CJK = r"一-鿿㐀-䶿"


def basic_clean_cjk(text: str) -> str:
    """
    最保守的繁中 OCR 後處理（不改語意，只清版面雜訊）：
    - 移除 CJK 字元之間被 OCR 插入的空白
    - 合併多個連續空白
    - 去除每行首尾空白與整段多餘空行
    """
    if not text:
        return ""
    # 移除兩個 CJK 字元之間的空白（OCR 常誤插）
    text = re.sub(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])", "", text)
    # 多個空白 -> 單一空白
    text = re.sub(r"[ \t]+", " ", text)
    # 整理空行
    lines = [ln.strip() for ln in text.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def split_paragraphs(text: str) -> List[str]:
    """以空行切段，回傳非空段落清單。"""
    parts = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in parts if p.strip()]
