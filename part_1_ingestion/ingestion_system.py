import os
import re
from typing import List, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class KnowledgePyramid:
    """
    Represents a 4-layer hierarchical structure for a document chunk.
    Layers: Raw Text, Chunk Summary, Category/Theme, and Distilled Knowledge.
    """
    def __init__(self, raw_text: str):
        self.raw_text = raw_text
        self.summary = self._generate_summary(raw_text)
        self.theme = self._extract_theme(raw_text)
        self.distilled_knowledge = self._distill_knowledge(raw_text)

    def _generate_summary(self, text: str) -> str:
        # Placeholder: First 2 sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return " ".join(sentences[:2]) if sentences else text

    def _extract_theme(self, text: str) -> str:
        # Rule-based classification (Simulated)
        keywords = {
            "Technology": ["AI", "software", "computing", "digital", "data"],
            "Business": ["market", "profit", "investment", "finance", "corporate"],
            "Science": ["physics", "biology", "research", "experiment", "discovery"],
            "Legal": ["contract", "policy", "regulation", "law", "compliance"]
        }
        text_lower = text.lower()
        for theme, words in keywords.items():
            if any(word.lower() in text_lower for word in words):
                return theme
        return "General"

    def _distill_knowledge(self, text: str) -> List[str]:
        # Simulated extraction of key terms (Top 5 words > 5 chars)
        words = re.findall(r'\b\w{6,}\b', text.lower())
        return list(set(words))[:5]

    def to_dict(self):
        return {
            "Raw Text": self.raw_text,
            "Chunk Summary": self.summary,
            "Category/Theme": self.theme,
            "Distilled Knowledge": ", ".join(self.distilled_knowledge)
        }

class IngestionSystem:
    """
    Manages document ingestion using a sliding window strategy and 
    hierarchical knowledge indexing.
    """
    def __init__(self, window_size: int = 2000, overlap: int = 500):
        # window_size and overlap are in characters
        self.window_size = window_size
        self.overlap = overlap
        self.pyramids: List[KnowledgePyramid] = []

    def process_document(self, text: str):
        # Sliding Window Strategy
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.window_size
            chunks.append(text[start:end])
            if end >= len(text):
                break
            start += (self.window_size - self.overlap)
        
        # Build Knowledge Pyramid for each chunk
        for chunk in chunks:
            self.pyramids.append(KnowledgePyramid(chunk))

    def retrieve(self, query: str, top_k: int = 1):
        if not self.pyramids:
            return "No documents ingested."

        # Flatten all pyramid layers for search
        corpus = []
        metadata = []
        for p in self.pyramids:
            data = p.to_dict()
            for layer, content in data.items():
                corpus.append(content)
                metadata.append({"layer": layer, "content": content})

        # Simple semantic similarity using TF-IDF and Cosine Similarity
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(corpus + [query])
        
        cosine_sim = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
        best_idx = cosine_sim.argsort()[0][-top_k:]
        
        results = []
        for idx in reversed(best_idx):
            results.append(metadata[idx])
        
        return results

if __name__ == "__main__":
    # Sample long text for testing
    sample_text = """
    Artificial Intelligence (AI) has revolutionized the way we interact with technology. 
    Machine learning models, specifically Large Language Models (LLMs), are now capable of 
    reasoning through complex problems and generating human-like text. 
    However, document ingestion remains a challenge in RAG (Retrieval-Augmented Generation) 
    systems. A common failure point is the loss of context when chunks are too small or 
    lack a hierarchical structure. 
    To overcome this, we use a sliding window approach combined with a Knowledge Pyramid.
    The Knowledge Pyramid structure involves four layers: Raw Text, Chunk Summary, 
    Category Labels, and Distilled Knowledge. This allows the retriever to match queries 
    at different levels of abstraction. For example, a high-level question about the 
    'theme' of a document might match the Category Label, while a specific detail 
    might match the Raw Text.
    In the business world, AI is being used to optimize supply chains and financial markets.
    Companies are investing billions into R&D to stay ahead of the curve.
    Legal departments are also using AI to review contracts and ensure compliance 
    with ever-changing regulations.
    """ * 5  # Make it long enough to trigger sliding window

    system = IngestionSystem(window_size=1000, overlap=200)
    system.process_document(sample_text)
    
    # Test Retrieval
    test_query = "How to improve RAG systems with hierarchy?"
    print(f"Query: {test_query}\n")
    results = system.retrieve(test_query)
    
    for i, res in enumerate(results):
        print(f"Result {i+1} (from {res['layer']}):")
        print(f"{res['content']}\n")
