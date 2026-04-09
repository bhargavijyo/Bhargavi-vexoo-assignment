import os
import re
import torch
from datasets import load_dataset
from huggingface_hub import login
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    pipeline
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

def train_gsm8k():
    # 0. Authentication
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        print("[*] HF_TOKEN found. Authenticating...")
        login(token=hf_token)
    else:
        print("[!] No HF_TOKEN environment variable found. Continuing with unauthenticated requests (rate limits may apply).")

    # 1. Dataset Loading
    # Hugging Face dataset: openai/gsm8k
    dataset = load_dataset("openai/gsm8k", "main")
    
    # 3000 train, 1000 eval samples as per requirements
    train_dataset = dataset["train"].select(range(3000))
    test_dataset = dataset["test"].select(range(1000))

    # 2. Model Configuration (LLaMA 3.2 1B)
    model_id = "unsloth/Llama-3.2-1B-Instruct"
    print(f"[*] Loading model and tokenizer: {model_id}...")
    
    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Target device: {device}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        llm_int8_enable_fp32_cpu_offload=True # Support CPU offloading if VRAM is tight
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    print("[+] Tokenizer loaded successfully.")

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config if device == "cuda" else None, # Only quantize on GPU
            device_map="auto"
        )
        print(f"[+] Model loaded successfully.")
    except Exception as e:
        print(f"[!] Warning: Failed to load with auto device map. Error: {e}")
        print("[*] Attempting basic load without quantization...")
        model = AutoModelForCausalLM.from_pretrained(model_id, device_map={"": "cpu"})

    # 3. LoRA Configuration
    print("[*] Configuring LoRA adapters...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 4. Training Arguments
    training_args = TrainingArguments(
        output_dir="./gsm8k_llama_lora",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=1, # Increased logging frequency
        max_steps=50,    # Adjusted for demonstration
        evaluation_strategy="steps",
        eval_steps=25,
        save_strategy="steps",
        fp16=True,
        report_to="none"
    )

    # 5. SFT Trainer
    print("[*] Initializing SFT Trainer and beginning tokenization...")
    def format_prompts(example):
        output_texts = []
        for i in range(len(example['question'])):
            text = f"### Question: {example['question'][i]}\n### Answer: {example['answer'][i]}"
            output_texts.append(text)
        return output_texts

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        peft_config=lora_config,
        formatting_func=format_prompts,
        max_seq_length=512,
        tokenizer=tokenizer,
        args=training_args,
    )

    # 6. Training Loop
    print("[*] Starting training loop...")
    trainer.train()

    # 7. Evaluation (Simple Exact Match on numeric answer)
    print("Evaluating...")
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    
    correct = 0
    total = 20 # Small subset for evaluation demo
    
    for i in range(total):
        question = test_dataset[i]["question"]
        ground_truth = test_dataset[i]["answer"]
        
        # Extract numeric answer from ground truth (usually after '#### ')
        gt_numeric = ground_truth.split("####")[-1].strip()
        
        prompt = f"### Question: {question}\n### Answer:"
        res = pipe(prompt, max_new_tokens=100, do_sample=False)
        generated_text = res[0]["generated_text"]
        
        # Simple extraction logic
        pred_numeric = re.findall(r'\d+', generated_text.split("### Answer:")[-1])
        if pred_numeric and pred_numeric[-1] == gt_numeric:
            correct += 1
            
    print(f"Accuracy: {correct/total * 100}%")

if __name__ == "__main__":
    # Note: This script requires torch, transformers, peft, datasets, and trl.
    # It also requires a GPU with sufficient VRAM.
    print("GSM8K Fine-tuning script initialized.")
    train_gsm8k() # Now running the training process
