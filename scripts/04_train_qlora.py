import os, sys, json
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
# --- fail fast instead of silently training on CPU for hours ---
assert torch.cuda.is_available(), "No CUDA GPU. Colab: Runtime > Change runtime type > T4 GPU, then re-run."
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
from common import *

OUT = "outputs"; ADAPTER = f"{OUT}/adapter"; MAX_LEN = 2048
os.makedirs(OUT, exist_ok=True)
log("GPU:", torch.cuda.get_device_name(0))

tok = AutoTokenizer.from_pretrained(BASE_1B)
tok.pad_token = tok.pad_token or tok.eos_token

def encode(row):
    p = tok.apply_chat_template(prompt_messages(row), add_generation_prompt=True, tokenize=False)
    p_ids = tok(p, add_special_tokens=False)["input_ids"]
    t_ids = tok(target_text(row) + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = p_ids + t_ids
    return {"input_ids": ids, "labels": [-100] * len(p_ids) + t_ids}

def build(path):
    rows = [encode(r) for r in load_jsonl(path)]
    kept = [r for r in rows if len(r["input_ids"]) <= MAX_LEN]
    log(f"{path}: kept {len(kept)}/{len(rows)} (dropped {len(rows)-len(kept)} longer than {MAX_LEN} tokens)")
    return Dataset.from_list(kept)

train_ds, val_ds = build("data/processed/train.jsonl"), build("data/processed/val.jsonl")

def collate(batch):
    n = max(len(b["input_ids"]) for b in batch)
    pad = tok.pad_token_id
    return {
        "input_ids": torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]),
        "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]),
        "labels": torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]),
    }

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)  # T4: no bf16
model = AutoModelForCausalLM.from_pretrained(BASE_1B, quantization_config=bnb,
                                             device_map={"": 0}, **dtype_kw(torch.float16))
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                        gradient_checkpointing_kwargs={"use_reentrant": False})
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()

args = TrainingArguments(
    output_dir=f"{OUT}/ckpt", num_train_epochs=2,
    per_device_train_batch_size=2, per_device_eval_batch_size=2, gradient_accumulation_steps=8,
    learning_rate=2e-4, lr_scheduler_type="cosine",
    warmup_steps=20,                      # (warmup_ratio removed: rejected by transformers v5)
    weight_decay=0.0, max_grad_norm=1.0,
    fp16=True, logging_steps=10, eval_strategy="epoch", save_strategy="no",
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    report_to="none", remove_unused_columns=False, dataloader_num_workers=0, seed=42)

trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collate)
trainer.train()
model.save_pretrained(ADAPTER); tok.save_pretrained(ADAPTER)
json.dump(trainer.state.log_history, open(f"{OUT}/trainer_log_history.json", "w"), indent=1)
log("DONE. Adapter saved to", ADAPTER)
