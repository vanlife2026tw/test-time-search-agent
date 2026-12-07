# Test-Time Search Agent（Test-Time Compute 動態樹狀推理）

具備動態樹狀搜尋與自省能力的 AI Agent 範例程式：Python 3.11+、只用標準函式庫（`asyncio`），不需要 API 金鑰、不需要另外安裝套件。

這是 AI Agent 影片系列 Ep5「Test-Time Compute 與動態樹狀推理落地解析」的示範程式碼。

## 它在做什麼

傳統 Agent 是一條單向鏈：Prompt → Action → Observation → Action，第一步錯後面全毀。
這支程式改走樹狀搜尋：

1. **分支生成器（Generator）**：每個節點展開多個候選下一步行動
2. **過程獎勵模型（PRM）**：對每一個中間思考步驟即時評分（0.0–1.0），不等到最後結果
3. **搜尋與剪枝（Beam Search + Pruning）**：低於門檻的分數直接剪枝、回溯，只保留最有希望的路徑

## 執行方式

```bash
python test_time_search_agent.py
```

預期輸出：Agent 從「異步擷取並整合多源數據」出發，展開三層推理樹，剪掉低分分支（403 重試、快取過期），最後印出最優路徑，結束碼 0。

## 參數

```python
agent = TestTimeSearchAgent(max_depth=3, beam_width=2, score_threshold=0.5)
```

- `max_depth`：搜尋最大深度
- `beam_width`：每層保留的最優節點數（實務建議 2–3，太大會分支爆炸）
- `score_threshold`：PRM 剪枝門檻，低於此分的節點直接丟棄

## 注意事項

- `mock_llm_generate_branches` 與 `mock_prm_evaluate` 是**模擬**的生成器與評分器，用固定劇本與隨機分數示範搜尋流程，不是真的 LLM 或 PRM。正式使用請接上真正的模型與評分模型。
- `mock_prm_evaluate` 用 `random.uniform` 給分，每次執行的中間分數略有不同，但結構保證找得到終點。
- 分支爆炸提醒：廣度 5、深度 4 時，光是走到底的終端路徑就有 5 的 4 次方、625 條，實務上務必限制 beam width 並嚴格剪枝。

## 授權

MIT License，歡迎 Fork 回去修改測試。
