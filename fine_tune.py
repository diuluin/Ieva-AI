import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model

MODEL_NAME = "microsoft/phi-3.5-mini-instruct"

print("=== GPU INFO ===")
print("CUDA available:", torch.cuda.is_available())
print("GPU name:", torch.cuda.get_device_name(0))
print("Initial VRAM allocated:", torch.cuda.memory_allocated() / 1024**2, "MB")
print("Initial VRAM reserved:", torch.cuda.memory_reserved() / 1024**2, "MB")
print("=================\n")

# -----------------------------
# TOKENIZER
# -----------------------------
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print("Tokenizer loaded.\n")

# -----------------------------
# MODEL LOAD (FP16, explicit device)
# -----------------------------
print("Loading model (FP16, explicit device placement)...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map=None  # Avoid meta device issues
)
# Explicitly move to CUDA to ensure all parameters are properly placed
model = model.to("cuda")
print("Model loaded.")
print("Model device:", model.device)
print("VRAM after model load:", torch.cuda.memory_allocated() / 1024**2, "MB\n")

# -----------------------------
# LORA CONFIG
# -----------------------------
print("Applying LoRA...")
target_modules = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=target_modules,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
print("LoRA applied.\n")

# -----------------------------
# DATASET LOAD
# -----------------------------
print("Loading dataset...")
dataset = load_dataset("json", data_files="ieva_dialogues_training_data.jsonl")
print("Dataset loaded. Rows:", len(dataset["train"]), "\n")

# -----------------------------
# CONVERT messages → text
# -----------------------------
def convert_messages_to_text(example):
    text = ""
    for m in example["messages"]:
        text += f"<|{m['role']}|> {m['content']}\n"
    example["text"] = text
    return example

print("Converting messages → text...")
dataset = dataset.map(convert_messages_to_text)
print("Conversion done.\n")

# -----------------------------
# TOKENIZATION
# -----------------------------
def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        max_length=192,
        padding="max_length"
    )

print("Tokenizing dataset...")
dataset = dataset.map(tokenize, remove_columns=["messages", "text"])
print("Tokenization done.\n")

# -----------------------------
# DATA COLLATOR
# -----------------------------
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# -----------------------------
# TRAINING ARGS
# -----------------------------
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    num_train_epochs=1,
    logging_steps=1,
    save_steps=500,
    fp16=True,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    optim="adamw_torch",   # tavo versijai galiojantis optimizeris
    report_to="none"
)

# -----------------------------
# TRAINER + DATALOADER TEST
# -----------------------------
print("Creating Trainer and dataloader...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    data_collator=data_collator
)

print("Trainer created.")
print("Testing dataloader...")
train_loader = trainer.get_train_dataloader()
batch = next(iter(train_loader))
print("Dataloader OK.")
print("Batch input_ids shape:", batch["input_ids"].shape)
print("Batch device:", batch["input_ids"].device, "\n")

# -----------------------------
# FORWARD TEST SU KLAIDOS GAUDYMU
# -----------------------------
print("Testing model forward pass on GPU...")
# Move batch to device and remove labels to avoid loss computation in test
inputs = {k: v.to(model.device) for k, v in batch.items() if k != "labels"}

try:
    with torch.no_grad():
        out = model(**inputs)
    print("Forward pass OK.")
    print("Logits shape:", out.logits.shape)
except Exception as e:
    print("❌ Forward pass ERROR:", repr(e))
    raise SystemExit

print("VRAM before training:", torch.cuda.memory_allocated() / 1024**2, "MB\n")

# -----------------------------
# TRAINING START
# -----------------------------
print("🚀 STARTING TRAINING...\n")
trainer.train()
print("\n✅ TRAINING DONE")
