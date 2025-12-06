# sample_unsloth_finetune.py
# Minimal example: Unsloth + TRL (SFT) + LoRA/QLoRA style fine-tuning
# Tested pattern against Unsloth docs / examples — adapt model, dataset, and hyperparams.

import os
from datasets import load_dataset
import torch

# Unsloth helpers
from unsloth import FastModel  # or FastLanguageModel depending on version
# TRL trainer for supervised fine-tuning
from trl import SFTTrainer, SFTConfig

# ---------------------------
# Config / hyperparams
# ---------------------------
MODEL_ID = "unsloth/llama-3.1-8b-unsloth-bnb-4bit"   # example model (replace with one you can use)
MAX_SEQ_LEN = 2048
LOAD_IN_4BIT = True   # enable QLoRA-style 4-bit quantization (low VRAM)
OUTPUT_DIR = "./unsloth_lora_output"
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8
LEARNING_RATE = 2e-4
EPOCHS = 3
MAX_NEW_TOKENS = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------
# 1) Load / prepare dataset
#    Expecting dataset with columns: "prompt" and "response"
#    Here we create a tiny toy dataset for demonstration.
# ---------------------------
train_examples = [
    {"prompt": "Summarize: AI in healthcare.", "response": "AI in healthcare improves diagnosis, speeds workflows, and personalizes treatments."},
    {"prompt": "Question: What is overfitting?", "response": "Overfitting is when a model learns noise and specific training details instead of general patterns."},
]
# If you have a file, you can do: load_dataset("json", data_files="train.json")
dataset = load_dataset("json", data_files={"train": train_examples}, split="train")  # tiny in-memory dataset

def preprocess(example):
    # Make a single plain-text input (adjust template to your model's chat/instruction style)
    prompt = f"### Instruction:\n{example['prompt']}\n\n### Response:\n"
    answer = example["response"]
    # Provide input/output pair for SFT training (model tokenizes this)
    return {"text": prompt + answer}

dataset = dataset.map(preprocess, remove_columns=dataset.column_names)

# ---------------------------
# 2) Load model & tokenizer (Unsloth FastModel)
# ---------------------------
# FastModel.from_pretrained returns (model, tokenizer) in many Unsloth examples
model, tokenizer = FastModel.from_pretrained(
    model_name=MODEL_ID,
    max_seq_length=MAX_SEQ_LEN,
    load_in_4bit=LOAD_IN_4BIT,   # QLoRA-style quantized load (saves VRAM)
    load_in_8bit=False,
    load_in_16bit=False,
    full_finetuning=False,       # False -> use LoRA/PEFT style adapters
)

# Move model to device if required (Unsloth may handle device mapping internally)
model.to(DEVICE)

# ---------------------------
# 3) Configure TRL SFTTrainer (uses model+tokenizer + dataset)
#    Use SFTConfig to pass training args.
# ---------------------------
sft_config = SFTConfig(
    model_name_or_path=MODEL_ID,
    dataset_name=None,             # we're passing dataset directly
    max_seq_length=MAX_SEQ_LEN,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION,
    learning_rate=LEARNING_RATE,
    num_train_epochs=EPOCHS,
    output_dir=OUTPUT_DIR,
    logging_steps=10,
    fp16=True if torch.cuda.is_available() else False,  # use mixed precision if CUDA present
    # additional config keys supported by TRL / Unsloth can be passed here
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=sft_config,
)

# ---------------------------
# 4) Train
# ---------------------------
trainer.train()

# ---------------------------
# 5) Save LoRA / adapters and optionally merged model
# ---------------------------
# Save adapters (PEFT/LoRA)
trainer.save_model(os.path.join(OUTPUT_DIR, "lora"))

# Optionally: merge LoRA weights into base model and save full model for inference (if you want)
# Some Unsloth helpers provide convenience functions for merging and exporting (see docs).
print(f"Training complete. Outputs saved to: {OUTPUT_DIR}")
