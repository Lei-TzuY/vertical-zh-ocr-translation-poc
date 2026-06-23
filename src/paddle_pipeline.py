"""PaddleOCR local main pipeline."""
from __future__ import annotations

from .opensource_pipeline import (
    OpenSourcePageResult,
    run_paddle,
)

__all__ = ["OpenSourcePageResult", "run_paddle"]
