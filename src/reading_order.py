"""
直排（縱書）閱讀順序重建。

繁體中文舊書直排規則：
  1. 文字欄位由「右到左」排列。
  2. 每一欄由「上到下」閱讀。

OCR（如 PaddleOCR）回傳的是一堆帶座標的文字框，順序不保證正確。
本模組把這些文字框依「右到左、上到下」重新排序，盡量還原段落順序。

注意：這是啟發式（heuristic），對版面乾淨的頁面效果好；
      遇到夾注、雙欄、圖文混排時可能需要人工調整。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass
class TextBox:
    """一個 OCR 文字框。box 為四點座標 [(x,y), ...]。"""

    text: str
    box: Sequence[Tuple[float, float]]
    confidence: float = 1.0

    @property
    def cx(self) -> float:
        xs = [p[0] for p in self.box]
        return sum(xs) / len(xs)

    @property
    def cy(self) -> float:
        ys = [p[1] for p in self.box]
        return sum(ys) / len(ys)

    @property
    def width(self) -> float:
        xs = [p[0] for p in self.box]
        return max(xs) - min(xs)


def _column_threshold(boxes: List[TextBox]) -> float:
    """Estimate how close x-centers must be to belong to the same vertical column."""
    widths = sorted(b.width for b in boxes if b.width > 0)
    if not widths:
        return 40.0
    return max(widths[len(widths) // 2] * 1.2, 8.0)


def group_vertical_rtl(boxes: List[TextBox]) -> List[List[TextBox]]:
    """
    將文字框依直排規則分欄排序（右到左分欄，欄內上到下）。

    作法：
      1. 依中心 x 由大到小（右到左）掃描，用「欄寬」當門檻把相近 x 的框歸為同一欄。
      2. 每一欄內再依 y 由小到大（上到下）排序。
    """
    if not boxes:
        return []

    col_threshold = _column_threshold(boxes)

    # 依中心 x 由右到左排序
    remaining = sorted(boxes, key=lambda b: -b.cx)

    columns: List[List[TextBox]] = []
    for b in remaining:
        placed = False
        for col in columns:
            # 與該欄目前平均 x 接近 -> 同一欄
            col_cx = sum(c.cx for c in col) / len(col)
            if abs(b.cx - col_cx) <= col_threshold:
                col.append(b)
                placed = True
                break
        if not placed:
            columns.append([b])

    # 欄與欄之間：右到左（平均 x 大者在前）
    columns.sort(key=lambda col: -sum(c.cx for c in col) / len(col))

    for col in columns:
        # 欄內：上到下
        col.sort(key=lambda b: b.cy)
    return columns


def order_vertical_rtl(boxes: List[TextBox]) -> List[TextBox]:
    """將文字框依直排規則排序（右到左分欄，欄內上到下）。"""
    ordered: List[TextBox] = []
    for col in group_vertical_rtl(boxes):
        ordered.extend(col)
    return ordered


def boxes_to_text(boxes: List[TextBox], column_as_paragraph: bool = True) -> str:
    """
    把排序後的文字框組成文字。

    直排書一欄常常就是一個語意單位，這裡預設「每欄一行」，
    方便後續以行/段處理；不強行猜測段落合併（避免破壞原意）。
    """
    if not column_as_paragraph:
        return "".join(b.text for b in order_vertical_rtl(boxes))

    columns = group_vertical_rtl(boxes)
    if not columns:
        return ""
    lines = ["".join(b.text for b in col) for col in columns]
    return "\n".join(lines)
