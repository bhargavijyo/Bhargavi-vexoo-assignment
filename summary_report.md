# Summary Report - Vexoo Labs AI Engineer Assignment

**Author:** [Candidate Name]  
**Date:** April 9, 2026

## 1. Document Ingestion & Knowledge Pyramid
My approach focuses on **hierarchical context preservation**. 
- **Ingestion**: Implemented a 2-page sliding window (character-based) with overlap. This prevents the "lost in the middle" problem by ensuring boundary context is redundant across chunks.
- **Knowledge Pyramid**: Designed a 4-layer structure to enable multi-granularity retrieval.
    - **Raw Text**: High precision for specific fact retrieval.
    - **Chunk Summary**: Efficient for general semantic matching.
    - **Category/Theme**: Enables broad topical grounding.
    - **Distilled Knowledge**: Compressed keywords for fast metadata-based filtering.
- **Retrieval**: Used TF-IDF and Cosine Similarity to find the most relevant layer across all chunks, providing a robust fallback mechanism if raw text matching fails.

## 2. GSM8K Reasoning Model Training
The strategy for GSM8K focuses on **efficient adaptation for logical consistency**.
- **Setup**: Utilizing LLaMA 3.2 1B with 4-bit quantization (bitsandbytes) to fit into consumer-grade GPU memory.
- **Fine-tuning**: Employed **LoRA (Low-Rank Adaptation)** with a rank of 8. This optimizes only ~1% of parameters, stabilizing training while retaining the base model's general knowledge.
- **Training**: 3,000 samples for SFT (Supervised Fine-Tuning) using a prompt template that encourages step-by-step reasoning.
- **Evaluation**: Implement exact match accuracy on the final numeric answer extracted from the model's output.

## 3. Key Design Decisions & Assumptions
- **Modular Pipeline**: Built as independent components (Ingestion, Pyramid, Retriever) to allow for future upgrades (e.g., replacing rule-based themes with LLM classifiers).
- **Efficiency over Complexity**: Chose character-based windows and TF-IDF for the ingestion demo to ensure zero-latency processing, assuming that for most documents, these are sufficient baselines before moving to expensive embedding models.
- **LoRA for Reasoning**: Assumed that the reasoning capability in 1B-3B models is latent and can be "activated" more efficiently via LoRA than full fine-tuning.

## 4. Bonus: Reasoning-Aware Adapter (Concept)
I designed a **Dynamic Routing Gateway** to optimize resource allocation and precision.
- **Architecture**: A lightweight "Intent Classifier" sits at the entry point of the pipeline. It identifies the domain of the query (Math, Knowledge, or General).
- **Routing Mechanism**: 
    - **Math Questions**: Routed to the high-precision **Reasoning Model** (LLaMA fine-tuned on GSM8K).
    - **Knowledge Questions**: Routed to the **Knowledge Pyramid Retrieval** system for RAG-based grounding.
    - **General Questions**: Routed to the standard **General LLM** for conversational responses.
- **Benefit**: This architecture ensures that specialized models are used only when necessary, reducing latency and preventing "hallucination drift" in factual queries.
