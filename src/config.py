"""
集中管理設定與環境變數。

本專案是完全本地 / open-source pipeline，不讀取任何雲端 API key。
Ollama 僅連本機或使用者指定的本地服務位置。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

try:
    # python-dotenv 讓我們把金鑰放在 .env，方便非工程師管理
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv 是核心相依，理論上一定裝得起來
    # 即使沒裝 dotenv，也允許直接用系統環境變數執行
    pass


def _get(name: str, default: str = "") -> str:
    value = os.environ.get(name, default)
    return value.strip() if isinstance(value, str) else value


def _normalize_host(host: str) -> str:
    """
    把 OLLAMA_HOST 正規化成「client 可連線」的網址。

    常見問題：系統把 OLLAMA_HOST 設成伺服器綁定位址（如 0.0.0.0:11434，且無 scheme），
    這種值用 client 連會失敗。這裡補上 http:// 並把 0.0.0.0 換成 127.0.0.1。
    """
    host = (host or "").strip()
    if not host:
        host = "http://localhost:11434"
    if "://" not in host:
        host = "http://" + host
    host = host.replace("://0.0.0.0", "://127.0.0.1")
    return host


@dataclass
class Settings:
    """執行期設定。CLI 參數可覆蓋部分欄位。"""

    # 本地 Ollama：文字清理/翻譯與 Qwen-VL benchmark
    ollama_host: str = "http://localhost:11434"
    ollama_text_model: str = "qwen3.5:27b"
    qwen_vl_model: str = "qwen2.5vl:7b"

    # PaddleOCR
    paddle_lang: str = "chinese_cht"
    paddle_ocr_version: str = "PP-OCRv5"

    @classmethod
    def load(cls) -> "Settings":
        return cls(
            ollama_host=_normalize_host(_get("OLLAMA_HOST", "http://localhost:11434")),
            ollama_text_model=_get("OLLAMA_TEXT_MODEL", "qwen3.5:27b"),
            qwen_vl_model=_get("QWEN_VL_MODEL", "qwen2.5vl:7b"),
            paddle_lang=_get("PADDLE_LANG", "chinese_cht"),
            paddle_ocr_version=_get("PADDLE_OCR_VERSION", "PP-OCRv5"),
        )
