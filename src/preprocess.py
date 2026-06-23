"""
影像前處理（流程 B 用）。

針對舊書掃描常見問題：陰影、傾斜、解析度不均、對比不足。
每個步驟都可單獨關閉，方便比較對 OCR 的影響。

回傳的是 OpenCV (numpy) 灰階/二值影像。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import cv2
except ImportError:  # 由呼叫端負責給出友善錯誤
    cv2 = None  # type: ignore


@dataclass
class PreprocessOptions:
    grayscale: bool = True
    remove_shadow: bool = True      # 去陰影／背景不均
    enhance_contrast: bool = True   # CLAHE 對比增強
    denoise: bool = True            # 去噪點
    deskew: bool = True             # 自動去斜
    crop_border: bool = True        # 嘗試裁切頁面邊界
    binarize: bool = False          # 二值化（Tesseract 較吃，PaddleOCR 通常不需要）


def _require_cv2() -> None:
    if cv2 is None:
        raise ImportError(
            "需要 opencv-python 才能做影像前處理。請執行：pip install opencv-python"
        )


def remove_shadow(gray: np.ndarray) -> np.ndarray:
    """
    用形態學估計背景再相除，移除掃描/拍照常見的陰影與不均勻打光。
    """
    dilated = cv2.dilate(gray, np.ones((7, 7), np.uint8))
    bg = cv2.medianBlur(dilated, 21)
    # 前景 / 背景，避免除以 0
    diff = 255 - cv2.absdiff(gray, bg)
    norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
    return norm.astype(np.uint8)


def deskew(gray: np.ndarray) -> np.ndarray:
    """
    以前景像素的最小外接矩形估計傾斜角度並旋正。
    對輕微傾斜（±15 度內）效果好；嚴重旋轉建議人工先轉正。
    """
    inv = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if coords.size == 0:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    # OpenCV 角度規則修正
    if angle < -45:
        angle = 90 + angle
    if abs(angle) < 0.5 or abs(angle) > 15:
        # 太小不必轉；太大可能是誤判（直排頁不該大幅旋轉）
        return gray
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def crop_border(gray: np.ndarray) -> np.ndarray:
    """偵測最大文字/內容區塊，裁掉外圍黑邊或大片留白。失敗則原樣回傳。"""
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return gray
    x, y, w, h = cv2.boundingRect(coords)
    # 加一點邊距，避免切到字
    pad = 10
    H, W = gray.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    # 若裁切過頭（小於原圖 30%），視為誤判不裁
    if (x1 - x0) * (y1 - y0) < 0.3 * W * H:
        return gray
    return gray[y0:y1, x0:x1]


def preprocess_image(
    image_path: Path,
    opts: Optional[PreprocessOptions] = None,
    save_to: Optional[Path] = None,
) -> np.ndarray:
    """
    對單張圖片套用前處理管線，回傳處理後影像（numpy）。
    若提供 save_to，會把結果存檔（方便人工檢視 OCR 吃到的影像）。
    """
    _require_cv2()
    opts = opts or PreprocessOptions()

    img = cv2.imdecode(
        np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR
    )  # 用 imdecode 以支援中文路徑
    if img is None:
        raise ValueError(f"無法讀取影像：{image_path}")

    out = img
    if opts.grayscale:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)

    if opts.remove_shadow and out.ndim == 2:
        out = remove_shadow(out)

    if opts.enhance_contrast and out.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        out = clahe.apply(out)

    if opts.denoise:
        out = cv2.fastNlMeansDenoising(out, h=10) if out.ndim == 2 else out

    if opts.deskew and out.ndim == 2:
        out = deskew(out)

    if opts.crop_border and out.ndim == 2:
        out = crop_border(out)

    if opts.binarize and out.ndim == 2:
        out = cv2.adaptiveThreshold(
            out, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 15,
        )

    if save_to is not None:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        # imencode 以支援中文路徑
        ext = save_to.suffix or ".png"
        ok, buf = cv2.imencode(ext, out)
        if ok:
            buf.tofile(str(save_to))

    return out
