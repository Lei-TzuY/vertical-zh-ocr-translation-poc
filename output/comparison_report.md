# Comparison report

_產生時間：2026-06-23 20:03:49_


> 比較 PaddleOCR、Surya、Qwen-VL 與 `references/` 人工 gold reference。此報告使用啟發式差異摘要，不能取代人工校對。

## Overall conclusion

- Qwen-VL best for readable OCR and vertical reading order in this sample.
- Paddle is useful for bounding boxes, confidence, suspicious-region localization, and cross-checking, but poor as primary text extraction in this sample.
- Surya not tested because installation failed; marked as not available and excluded from effective comparison.


## 第 1 頁 `unnamed (1).jpg`

- Gold reference: yes
- 直排順序：
  - paddle: 開頭未對上 gold，需檢查直排欄序。
  - surya: not available；本次不列入有效比較。
  - qwen-vl: 開頭接近 gold，閱讀順序初步正確。
- Paddle 可能讀錯但其他 engine/gold 支持：
  - Paddle `∅` -> gold `而魯，而豫，而鄂，又而贛`；Qwen-VL 含 gold 片段。
  - Paddle `髪` -> gold `髮`；Qwen-VL 含 gold 片段。
  - Paddle `；` -> gold `，`；Qwen-VL 含 gold 片段。
  - Paddle `∅` -> gold `得勝利；國際知名，鄰邦震`；Qwen-VL 含 gold 片段。
  - Paddle `∅` -> gold `，不可摸捉至此？古人說：`；Qwen-VL 含 gold 片段。
- Qwen-VL 可能腦補：
  - Qwen-VL 多出/替換 `煙`；gold 對應 `烟`。
  - Qwen-VL 多出/替換 `閩`；gold 對應 `聞`。
  - Qwen-VL 多出/替換 `靑`；gold 對應 `青`。
  - Qwen-VL 多出/替換 `曾`；gold 對應 `會`。
  - Qwen-VL 多出/替換 `尙`；gold 對應 `尚`。
- 需要人工校對：
  - surya: Surya 未安裝或無法匯入。請安裝 `pip install surya-ocr`，並依 Surya 文件準備本地 vllm 或 llama.cpp 後端。
- 主流程建議：Qwen-VL 與 gold 相似度最高(97%)，在本樣本最適合作為 readable OCR 與直排順序主流程；Paddle 保留作 bounding boxes、confidence 與可疑區域定位輔助。

## 第 2 頁 `unnamed (2).jpg`

- Gold reference: no
- 直排順序：
  - 無 gold reference；只能用 engine 間差異做人工檢查。
- Paddle 可能讀錯但其他 engine/gold 支持：
  - （未找到明確案例或缺少可比對結果）
- Qwen-VL 可能腦補：
  - （未找到明確案例；仍需人工抽查）
- 需要人工校對：
  - paddle 第 1 段/欄需校對：OCR 信心低(0.61)
  - surya: Surya 未安裝或無法匯入。請安裝 `pip install surya-ocr`，並依 Surya 文件準備本地 vllm 或 llama.cpp 後端。
- 主流程建議：無 gold reference；預設 Qwen-VL 作主文字來源，PaddleOCR 作定位與交叉比對。

## 第 3 頁 `unnamed.jpg`

- Gold reference: yes
- 直排順序：
  - paddle: 開頭接近 gold，閱讀順序初步正確。
  - surya: not available；本次不列入有效比較。
  - qwen-vl: 開頭接近 gold，閱讀順序初步正確。
- Paddle 可能讀錯但其他 engine/gold 支持：
  - Paddle `∅` -> gold `既`；Qwen-VL 含 gold 片段。
  - Paddle `思議的地步；而世風不古，` -> gold `判而已。`；Qwen-VL 含 gold 片段。
  - Paddle `∅` -> gold `思議的地步；而世風不古，`；Qwen-VL 含 gold 片段。
  - Paddle `大，眙笑高雅」嗎！` -> gold `由，心靈受恐怖的威脅；`；Qwen-VL 含 gold 片段。
  - Paddle `地球之旋轉，雖有寒暑晴雨` -> gold `自`；Qwen-VL 含 gold 片段。
  - Paddle `及奧妙之處，任何人都尙不` -> gold `，貽笑高雅」嗎！`；Qwen-VL 含 gold 片段。
  - Paddle `∅` -> gold `地球之旋轉，雖有寒暑晴雨`；Qwen-VL 含 gold 片段。
- Qwen-VL 可能腦補：
  - Qwen-VL 多出/替換 `成`；gold 對應 `或`。
  - Qwen-VL 多出/替換 `値`；gold 對應 `值`。
  - Qwen-VL 多出/替換 `靑`；gold 對應 `青`。
- 需要人工校對：
  - surya: Surya 未安裝或無法匯入。請安裝 `pip install surya-ocr`，並依 Surya 文件準備本地 vllm 或 llama.cpp 後端。
- 主流程建議：Qwen-VL 與 gold 相似度最高(99%)，在本樣本最適合作為 readable OCR 與直排順序主流程；Paddle 保留作 bounding boxes、confidence 與可疑區域定位輔助。
