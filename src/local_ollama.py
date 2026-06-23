"""Local-only Ollama helpers for text cleanup, translation, and vision OCR."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import List, Optional

from .config import Settings
from .pipeline_models import Segment
from .utils import log


SKIP_MARK = "[translation skipped due to OCR uncertainty]"


def _post_chat(
    settings: Settings,
    model: str,
    messages: list[dict],
    timeout: int = 600,
) -> Optional[str]:
    """Call local Ollama `/api/chat`. Returns None if Ollama/model is unavailable."""
    try:
        import requests
    except ImportError:
        log("[Ollama] 未安裝 requests，略過本地 LLM。")
        return None

    host = settings.ollama_host.rstrip("/")
    try:
        requests.get(f"{host}/api/tags", timeout=3)
    except Exception:
        log(f"[Ollama] 無法連線到 {settings.ollama_host}，略過本地模型 {model}。")
        return None

    try:
        resp = requests.post(
            f"{host}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.0},
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "").strip()
    except Exception as e:
        log(f"[Ollama] 模型 {model} 呼叫失敗：{e}")
        return None


CLEAN_SYSTEM = (
    "You clean OCR output from old vertical Traditional Chinese books. Work only "
    "from the OCR text provided. Fix only obvious OCR/spacing/punctuation errors. "
    "Do not paraphrase, modernize, or invent missing content. Preserve old glyphs "
    "when present, such as 眞、爲、價値、靑年、烟. If a character or word cannot be "
    "determined, write [uncertain]. Output only cleaned Traditional Chinese."
)


TRANSLATE_SYSTEM = (
    "You translate CLEANED Traditional Chinese text from an OCR review workflow. "
    "Use only the cleaned Chinese provided by the user. Do not infer missing text, "
    "repair OCR, or add facts. Produce formal, natural English suitable as a book "
    "first draft, but keep it checkable and faithful. If the input contains "
    "[uncertain] or OCR_ERROR, do not translate that uncertain content; preserve an "
    "[uncertain] marker. Output only English."
)


def clean_segments_with_ollama(
    segments: List[Segment],
    settings: Settings,
    enabled: bool = True,
) -> None:
    """Mutate segments with local Qwen cleanup when available; keep conservative text otherwise."""
    if not enabled:
        return
    refs: List[Segment] = [
        s
        for s in segments
        if s.kind == "body" and s.ok and s.cleaned and "[uncertain]" not in s.cleaned
    ]
    if not refs:
        return
    for idx, seg in enumerate(refs, start=1):
        log(f"[Clean/Ollama] 第 {idx}/{len(refs)} 段...")
        content = _post_chat(
            settings,
            settings.ollama_text_model,
            [
                {"role": "system", "content": CLEAN_SYSTEM},
                {"role": "user", "content": seg.cleaned},
            ],
            timeout=600,
        )
        if content:
            seg.cleaned = content


def translate_segments_with_ollama(
    segments: List[Segment],
    settings: Settings,
    enabled: bool = True,
) -> str:
    """Translate only clean, OK body segments. Returns backend name used."""
    if not enabled:
        for seg in segments:
            if seg.kind == "body" and not seg.ok:
                seg.translation = SKIP_MARK
        return "none"
    refs: List[Segment] = []
    for seg in segments:
        if seg.kind != "body":
            seg.translation = ""
        elif not seg.ok or "[uncertain]" in seg.cleaned:
            seg.translation = SKIP_MARK
        else:
            refs.append(seg)
    if not refs:
        return "none"
    used = False
    for idx, seg in enumerate(refs, start=1):
        log(f"[Translate/Ollama] 第 {idx}/{len(refs)} 段...")
        content = _post_chat(
            settings,
            settings.ollama_text_model,
            [
                {"role": "system", "content": TRANSLATE_SYSTEM},
                {"role": "user", "content": seg.cleaned},
            ],
            timeout=900,
        )
        if content:
            seg.translation = content
            used = True
        else:
            seg.translation = "[translation unavailable: local Ollama model not available]"
    return "ollama" if used else "none"


QWEN_VL_PROMPT = (
    "Read this image as an old Traditional Chinese book page. The text is vertical: "
    "columns are ordered right-to-left, and each column is read top-to-bottom. "
    "Transcribe the original Traditional Chinese faithfully. Preserve old glyphs "
    "when visible, such as 眞、爲、價値、靑年、烟. Do not summarize, translate, "
    "modernize, or fill in text that is not visible. Mark unreadable characters or "
    "words as [uncertain]. Output only the Chinese transcription."
)


def qwen_vl_ocr_image(image_path: Path, settings: Settings) -> Optional[str]:
    """Run local Qwen-VL through Ollama vision support."""
    try:
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    except Exception as e:
        log(f"[Qwen-VL] 無法讀取影像 {image_path}：{e}")
        return None
    return _post_chat(
        settings,
        settings.qwen_vl_model,
        [
            {
                "role": "user",
                "content": QWEN_VL_PROMPT,
                "images": [encoded],
            }
        ],
        timeout=1200,
    )
