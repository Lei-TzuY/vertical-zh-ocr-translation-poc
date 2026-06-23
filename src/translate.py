"""Compatibility wrapper for local Ollama translation."""
from __future__ import annotations

from typing import List

from .config import Settings
from .local_ollama import translate_segments_with_ollama
from .pipeline_models import Segment


def translate_list(
    texts: List[str], settings: Settings, backend: str = "ollama"
) -> tuple[List[str], str]:
    """Translate cleaned Chinese texts with local Ollama only."""
    segments = [
        Segment(index=i + 1, raw=text, cleaned=text, ok=("[uncertain]" not in text))
        for i, text in enumerate(texts)
    ]
    used = translate_segments_with_ollama(segments, settings, enabled=True)
    return [s.translation for s in segments], used
