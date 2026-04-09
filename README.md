# Vexoo Labs – AI Engineer Assignment

This repository contains the implementation of the AI Engineer Assignment, focusing on Document Ingestion (Sliding Window + Knowledge Pyramid) and Reasoning Model Fine-tuning (GSM8K).

## Project Structure

- `part_1_ingestion/`: Document ingestion system with sliding window and hierarchical knowledge retrieval.
- `part_2_reasoning/`: Fine-tuning script for LLaMA 3.2 1B (using LoRA) on the GSM8K dataset.
- `bonus_reasoning_adapter/`: Design and simulation of a "Reasoning-Aware Adapter" for dynamic routing.
- `summary_report.md`: A concise one-page summary of the approach and design decisions.

## Setup Instructions

### Prerequisites
- Python 3.8+
- Hardware: For Part 2, a GPU with at least 16GB VRAM is recommended (e.g., NVIDIA T4, A100).

### Installation
1. Clone the repository or extract the zip file.
2. Install dependencies:
   ```bash
   pip install scikit-learn datasets transformers peft trl torch bitsandbytes
   ```

## Usage

### Part 1: Document Ingestion
Run the simulation to see the sliding window and pyramid retrieval in action:
```bash
python part_1_ingestion/ingestion_system.py
```

### Part 2: GSM8K Training
The script is configured for a LoRA-based fine-tuning on GSM8K. Note that this requires a significant computational environment.
```bash
python part_2_reasoning/train_gsm8k.py
```

### Bonus: Reasoning Adapter
Run the routing simulation:
```bash
python bonus_reasoning_adapter/reasoning_adapter.py
```

## Key Components

### Sliding Window
Implements a 2-page character-based sliding window (default 2000 chars) with a 500-char overlap to preserve context between chunks.

### Knowledge Pyramid
A 4-layer abstraction for every document chunk:
1. **Raw Text**: The original context.
2. **Chunk Summary**: A 2-sentence distillation.
3. **Category/Theme**: Rule-based thematic labeling.
4. **Distilled Knowledge**: Keyword-based metadata.

### GSM8K Fine-tuning
Uses **LoRA (Low-Rank Adaptation)** to efficiently fine-tune a LLaMA model. The approach focuses on step-by-step reasoning (Chain-of-Thought) and evaluates using numeric exact match.
