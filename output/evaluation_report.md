# Local OCR pipeline report

_產生時間：2026-06-23 20:03:49　頁數：3_


> 本專案定位：open-source OCR + local LLM 產生英文初稿，再由人工校對。不得宣稱全自動可出版。

## Local-only constraint

- Cloud APIs disabled: Gemini / OpenAI / Claude / Mistral are not used.
- Ollama host: `http://127.0.0.1:11434`
- Text model: `qwen3.5:27b`
- Qwen-VL model: `qwen3-vl:32b`
- Primary engine: `qwen-vl`
- Translation backend: `ollama`

## Current engine roles

- Qwen-VL: primary OCR text source for readable Traditional Chinese and vertical reading order.
- PaddleOCR: auxiliary engine for bounding boxes, confidence, suspicious-region localization, and cross-checking.
- qwen3.5:27b: local cleaned-Chinese review and English draft translation.
- Surya: not available in this run; excluded from effective comparison.

## Engine status

| engine | pages | errors | avg confidence |
|--------|-------|--------|----------------|
| paddle | 3 | 0 | 0.68 |
| surya | 3 | 3 | 0.00 |
| qwen-vl | 3 | 0 | 0.00 |
