from typing import Dict, Any

class ReasoningAdapter:
    """
    A plug-and-play adapter that dynamically routes queries based on type:
    - Math questions -> reasoning model
    - Knowledge questions -> document retrieval
    - General questions -> LLM
    """
    def __init__(self):
        self.modules = {
            "math": self._reasoning_model,
            "knowledge": self._document_retrieval,
            "general": self._llm_response
        }

    def _route(self, query: str) -> str:
        query_lower = query.lower()
        # Math detection
        if any(word in query_lower for word in ["solve", "+", "-", "*", "/", "calculate", "math", "total", "sum"]):
            return "math"
        # Knowledge/Fact retrieval detection
        if any(word in query_lower for word in ["what is", "who is", "explain", "detail", "tell me about", "document", "pyramid"]):
            return "knowledge"
        # Default to general LLM
        return "general"

    def _reasoning_model(self, query: str) -> str:
        return f"[Reasoning Model] Executing step-by-step logic for math problem: '{query}'"

    def _document_retrieval(self, query: str) -> str:
        return f"[Document Retrieval] Searching Knowledge Pyramid for: '{query}'"

    def _llm_response(self, query: str) -> str:
        return f"[General LLM] Generating natural response for: '{query}'"

    def process(self, query: str) -> Dict[str, Any]:
        route = self._route(query)
        handler = self.modules.get(route, self._llm_response)
        response = handler(query)
        
        return {
            "query": query,
            "activated_module": route,
            "response": response
        }

if __name__ == "__main__":
    adapter = ReasoningAdapter()
    
    test_queries = [
        "What is 256 * 12?",
        "Explain the Knowledge Pyramid layers.",
        "Tell me a story about a brave knight."
    ]
    
    print("--- Reasoning-Aware Adapter Simulation ---")
    for q in test_queries:
        result = adapter.process(q)
        print(f"Query: {result['query']}")
        print(f"Module: {result['activated_module']}")
        print(f"Response: {result['response']}\n")
