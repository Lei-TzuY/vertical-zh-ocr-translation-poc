# 繁體中文直排舊書 OCR + 本地英文初稿

完全本地 / open-source pipeline，用於處理繁體中文直排舊書圖片或 PDF。

定位：open-source OCR + local LLM 產生英文初稿，再由人工校對。不可宣稱全自動可出版。

## 不使用的服務

本專案不使用 Gemini、OpenAI、Claude、Mistral API，也不需要任何雲端 API key。

## Pipeline

- PaddleOCR / PP-OCRv5：主 OCR 流程，保留 bounding box、confidence、raw text，並重建直排閱讀順序。
- Surya：第二個本地 OCR/layout benchmark，使用 layout / reading order 結果做比較。
- Qwen-VL：透過本地 Ollama 讓 Qwen3-VL 或 Qwen2.5-VL 直接讀圖，作為 vision-language OCR benchmark。
- Qwen3.5:27b：透過本地 Ollama 做 cleaned Chinese 清理與英文初稿翻譯。
- `references/`：如果有人工 gold reference，會用於比較報告，不覆蓋各 engine 原始輸出。

## 安裝

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Ollama 本地模型：

```bash
ollama pull qwen3.5:27b
ollama pull qwen3-vl:32b
```

Surya v2 另需本地 inference backend（vllm 或 llama.cpp/llama-server）。未安裝時，程式會在報告中記錄錯誤，不會改呼叫雲端。

## 設定

```bash
copy .env.example .env
```

可調整：

```env
OLLAMA_HOST=http://localhost:11434
OLLAMA_TEXT_MODEL=qwen3.5:27b
QWEN_VL_MODEL=qwen3-vl:32b
PADDLE_LANG=chinese_cht
PADDLE_OCR_VERSION=PP-OCRv5
```

## 使用

```bash
python main.py --input input/page.jpg --mode paddle
python main.py --input input/page.jpg --mode surya
python main.py --input input/page.jpg --mode qwen-vl
python main.py --input input/page.jpg --mode compare
python main.py --input input/sample.pdf --mode all
```

常用選項：

```bash
python main.py --input input --mode all --no-translate
python main.py --input input/page.jpg --mode compare --primary qwen-vl
python main.py --input input/page.jpg --mode paddle --preprocess none
```

## 輸出

`output/` 會產生：

- `ocr_raw.md`：主流程 raw OCR
- `ocr_cleaned_zh.md`：主流程 cleaned Chinese
- `translation_en.md`：英文初稿
- `bilingual_comparison.md`：主流程中英對照
- `ocr_error_report.md`：OCR error report
- `manual_review_list.md`：人工校對清單
- `comparison_report.md`：PaddleOCR / Surya / Qwen-VL / gold reference 比較
- `paddle_ocr_raw.md`、`paddle_cleaned_zh.md`
- `surya_ocr_raw.md`、`surya_cleaned_zh.md`
- `qwen_vl_ocr_raw.md`、`qwen_vl_cleaned_zh.md`
- `evaluation_report.md`：本地 pipeline 摘要

## Gold references

把人工校正文放到 `references/`：

```text
references/<source image filename>.txt
```

例如：

```text
references/unnamed.jpg.txt
references/page_001.png.txt
```

比較報告會使用 gold reference 判斷：

- Paddle 可能讀錯、但 Surya/Qwen-VL 讀對的字
- Qwen-VL 可能腦補的字詞
- 直排閱讀順序是否對上
- 需要人工校對的欄位
- 哪個 engine 適合作為主流程

## 注意

- raw OCR 順序不可直接信任；直排中文需右到左、欄內上到下重建。
- 看到 `[uncertain]` 或 OCR_ERROR 時，不硬翻。
- Qwen-VL 是目前主 OCR 文字來源；VLM 仍可能腦補，不能直接當作定稿。
- PaddleOCR 保留作 bounding boxes、confidence、可疑區域定位與交叉比對。
- 英文只由 qwen_vl cleaned Chinese 產生，不直接翻 raw OCR。
