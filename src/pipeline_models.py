"""Common result models for local OCR engines."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .reading_order import TextBox


@dataclass
class Segment:
    """One auditable OCR/translation unit."""

    index: int
    raw: str
    confidence: float = 0.0
    kind: str = "body"  # body | page_number | layout | error
    ok: bool = True
    reason: str = ""
    cleaned: str = ""
    translation: str = ""


@dataclass
class EnginePageResult:
    """OCR result for one page from one local engine."""

    page_index: int
    source: str
    engine: str
    raw_ocr: str = ""
    segments: List[Segment] = field(default_factory=list)
    boxes: List[TextBox] = field(default_factory=list)
    avg_confidence: float = 0.0
    num_boxes: int = 0
    used_layout_order: bool = False
    model_name: str = ""
    error: str = ""

    @property
    def cleaned_ocr(self) -> str:
        return "\n".join(s.cleaned for s in self.segments if s.cleaned)

    @property
    def num_flagged(self) -> int:
        return sum(1 for s in self.segments if s.kind == "body" and not s.ok)


@dataclass
class EngineRunResult:
    """OCR results for all pages from one engine."""

    engine: str
    pages: List[EnginePageResult] = field(default_factory=list)
    error: str = ""

    @property
    def available(self) -> bool:
        return any(not p.error for p in self.pages) and not self.error
