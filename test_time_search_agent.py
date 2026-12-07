import asyncio
import json
import random
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

@dataclass
class ThoughtNode:
    """樹狀推理節點"""
    node_id: str
    thought: str
    action: str
    parent: Optional['ThoughtNode'] = None
    children: List['ThoughtNode'] = field(default_factory=list)
    prm_score: float = 0.0
    depth: int = 0
    is_terminal: bool = False

class TestTimeSearchAgent:
    """具備 Test-Time Compute 與自選樹狀搜尋能力的 Agent 引擎"""
    def __init__(self, max_depth: int = 3, beam_width: int = 2, score_threshold: float = 0.6):
        self.max_depth = max_depth
        self.beam_width = beam_width
        self.score_threshold = score_threshold
        self.node_counter = 0

    def _generate_node_id(self) -> str:
        self.node_counter += 1
        return f"node_{self.node_counter}"

    async def mock_llm_generate_branches(self, current_thought: str, depth: int) -> List[Dict[str, str]]:
        """模擬 LLM 生成器：針對當前思考延伸出多個候選分支 (Action Candidates)"""
        await asyncio.sleep(0.1) # 模擬網路延遲
        
        # 根據不同深度模擬生成的推理策略
        if depth == 0:
            return [
                {"thought": "嘗試使用 REST API 擷取遙測資料", "action": "fetch_rest_api()"},
                {"thought": "嘗試直接讀取本機快取資料庫", "action": "read_local_cache()"},
            ]
        elif depth == 1:
            if "REST API" in current_thought:
                return [
                    {"thought": "API 回傳 403，改用 Bearer Token 重新授權", "action": "retry_with_auth()"},
                    {"thought": "API 無回應，降級呼叫備用伺服器", "action": "call_fallback_server()"},
                ]
            else:
                return [
                    {"thought": "快取命中，進行 JSON 解析與格式轉換", "action": "parse_cache_json()"},
                    {"thought": "快取資料過期，拋出 CacheMiss 異常", "action": "raise_cache_miss()"},
                ]
        else:
            return [
                {"thought": "驗證資料完整性成功，輸出最終結果", "action": "return_final_success()"}
            ]

    async def mock_prm_evaluate(self, thought: str, action: str) -> float:
        """模擬過程獎勵模型 (PRM)：評估中間思考節點的可行性分數 (0.0 ~ 1.0)"""
        await asyncio.sleep(0.05)
        # 故意設定某些路徑低分，以測試剪枝與回溯
        if "403" in thought:
            return 0.4  # 模擬失敗風險較高
        if "raise_cache_miss" in action:
            return 0.2  # 死胡同路徑
        if "return_final_success" in action:
            return 0.95 # 成功終點
        return round(random.uniform(0.7, 0.9), 2)

    async def search_best_path(self, task_prompt: str) -> Optional[List[ThoughtNode]]:
        """動態樹狀搜尋演算法 (Beam Search / ToT 簡化版)"""
        print(f"🚀 開始執行 Test-Time Search Agent 任務: {task_prompt}")
        root = ThoughtNode(
            node_id=self._generate_node_id(),
            thought=f"初始任務: {task_prompt}",
            action="init",
            depth=0,
            prm_score=1.0
        )

        current_frontier: List[ThoughtNode] = [root]
        
        for depth in range(self.max_depth):
            print(f"\n🔍 --- 推理深度 Depth {depth + 1} 展開 ---")
            next_candidates: List[ThoughtNode] = []

            for parent_node in current_frontier:
                # 1. 針對目前優秀節點展開分支
                branches = await self.mock_llm_generate_branches(parent_node.thought, depth)
                
                for branch in branches:
                    child_node = ThoughtNode(
                        node_id=self._generate_node_id(),
                        thought=branch["thought"],
                        action=branch["action"],
                        parent=parent_node,
                        depth=depth + 1
                    )
                    
                    # 2. 呼叫 PRM 進行即時過程評分
                    score = await self.mock_prm_evaluate(child_node.thought, child_node.action)
                    child_node.prm_score = score
                    parent_node.children.append(child_node)

                    print(f"  ├─ [Node {child_node.node_id}] Action: {child_node.action} | PRM Score: {child_node.prm_score}")

                    # 3. 剪枝過濾：低於門檻值的節點直接丟棄
                    if score >= self.score_threshold:
                        next_candidates.append(child_node)
                    else:
                        print(f"  │  ⚠️ 觸發剪枝 (Pruning)! 分數 {score} 低於門檻 {self.score_threshold}，放棄此分支。")

            if not next_candidates:
                print("❌ 所有分支皆未通過 PRM 驗證，觸發回溯與終止。")
                break

            # 4. 保留前 Beam Width 個最優節點 (Beam Search)
            next_candidates.sort(key=lambda x: x.prm_score, reverse=True)
            current_frontier = next_candidates[:self.beam_width]

            # 檢查是否到達終點
            for node in current_frontier:
                if "return_final_success" in node.action:
                    print(f"\n✅ 找到最優解答路徑！終點節點: {node.node_id}")
                    return self._reconstruct_path(node)

        return None

    def _reconstruct_path(self, node: ThoughtNode) -> List[ThoughtNode]:
        """從終點節點回溯重構完整思考鏈"""
        path = []
        curr = node
        while curr:
            path.append(curr)
            curr = curr.parent
        return path[::-1]

# 執行驗證
async def main():
    agent = TestTimeSearchAgent(max_depth=3, beam_width=2, score_threshold=0.5)
    best_path = await agent.search_best_path("異步擷取並整合多源數據")
    
    if best_path:
        print("\n🏆 --- 最終選出之最佳推理與執行路徑 ---")
        for step in best_path:
            print(f" ➔ [{step.node_id}] {step.thought} (Action: {step.action}, PRM: {step.prm_score})")

if __name__ == "__main__":
    asyncio.run(main())