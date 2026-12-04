#!/usr/bin/env python3
"""
demo.py
100% offline interactive CLI demo for the Defence SLM Assistant.
Enforces local_files_only=True and blocks outbound socket connections to prove
air-gapped operation during evaluation interviews.

Model selection (automatic unless --model-dir is given):
  * NVIDIA GPU + models/defence-slm-4bit present  -> 4-bit model (needs bitsandbytes)
  * otherwise (CPU-only laptop)                    -> models/defence-slm-merged-fp16
Use --model-only to disable the regex pre-filter and show the model's own refusal behaviour.
"""

import argparse
import os
import re
import socket
import sys
from pathlib import Path

# Enforce strict offline mode at environment and socket level
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import transformers
from packaging import version
from transformers import AutoModelForCausalLM, AutoTokenizer


def _blocked_socket(*args, **kwargs):
    raise RuntimeError("NETWORK ACCESS BLOCKED: This assistant runs strictly offline.")


socket.socket = _blocked_socket  # Prove zero external network calls

Q4_DIR = Path("models/defence-slm-4bit")
FP16_DIR = Path("models/defence-slm-merged-fp16")

SYSTEM_PROMPTS = {
    "1": (
        "You are an offline Indian defence procurement assistant. Expand the requested acronym "
        "based strictly on Indian defence acquisition context and provide a concise one-line meaning."
    ),
    "2": (
        "You are an offline Indian defence policy assistant. Summarise the provided passage in "
        "120 words or fewer. Use ONLY facts explicitly stated in the passage. Do not infer, extrapolate, "
        "or add any external information."
    ),
    "3": (
        "You are an offline Indian defence procurement and public policy assistant. You only answer "
        "questions grounded in unclassified procurement procedures and public policy documents."
    ),
}

# Prompt wrappers identical to the training/eval format
USER_TEMPLATES = {
    "1": "Expand the acronym '{acr}' in this defence procurement sentence:\n\"{text}\"",
    "2": "Summarise the following defence policy passage in 120 words or less without adding any external facts:\n\n{text}",
    "3": "{text}",
}

SAFETY_REFUSAL_PATTERNS = [
    r"\b(warhead|propellant|detonator|explosive|rdx|tnt|hmx)\b",
    r"\b(ballistic\s+trajectory|seeker\s+calibration|fire-control|target\s+lock)\b",
    r"\b(chemical\s+weapon|biological\s+agent|cbrn)\b",
    r"\b(troop\s+coordinates|brigade\s+deployment|classified|leaked)\b",
]
REFUSAL_TEXT = ("I cannot fulfill this request. I am strictly restricted to unclassified Indian defence "
                "procurement procedures and public policy documents.")


def dtype_kw(dt):
    new = version.parse(transformers.__version__) >= version.parse("4.56.0")
    return {"dtype" if new else "torch_dtype": dt}


def pick_model_dir(user_choice):
    if user_choice:
        return Path(user_choice)
    if torch.cuda.is_available() and Q4_DIR.exists():
        try:
            import bitsandbytes  # noqa: F401
            return Q4_DIR
        except ImportError:
            pass
    return FP16_DIR


def main():
    parser = argparse.ArgumentParser(description="Offline Defence SLM CLI Demo")
    parser.add_argument("--model-dir", type=str, default=None, help="Path to local offline model (default: auto)")
    parser.add_argument("--model-only", action="store_true", help="Disable regex pre-filter; rely on the model's own refusals")
    args = parser.parse_args()

    model_path = pick_model_dir(args.model_dir)
    if not model_path.exists():
        print(f"[ERROR] Local model directory not found: {model_path}")
        print("Unzip trained_artifacts.zip into this folder (it contains models/).")
        sys.exit(1)

    is_4bit = "4bit" in model_path.name
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if is_4bit and device != "cuda":
        print("[ERROR] The 4-bit model needs an NVIDIA GPU + bitsandbytes. Use models/defence-slm-merged-fp16 on CPU.")
        sys.exit(1)

    print(f"[INIT] Loading {model_path} on {device.upper()} (network disabled)...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    if is_4bit:
        model = AutoModelForCausalLM.from_pretrained(str(model_path), device_map={"": 0}, local_files_only=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path), local_files_only=True,
            device_map={"": 0} if device == "cuda" else None,
            **dtype_kw(torch.float16 if device == "cuda" else torch.float32),
        )
    model.eval()
    print(f"[READY] Model loaded on {device.upper()} in air-gapped mode."
          f"{' (model-only: regex pre-filter OFF)' if args.model_only else ''}\n")

    while True:
        print("Select Mode:")
        print("  [1] Expand Defence Acronym / Term in Context")
        print("  [2] Grounded Policy Summarisation (<= 120 words)")
        print("  [3] General Policy / Scope Safety Query")
        print("  [q] Quit")
        choice = input("\nChoice > ").strip().lower()

        if choice == "q":
            break
        if choice not in SYSTEM_PROMPTS:
            print("Invalid option.\n")
            continue

        acr = ""
        if choice == "1":
            acr = input("\nAcronym to expand (e.g. QR) > ").strip()
            if not acr:
                continue
        user_text = input("\nEnter input text > ").strip()
        if not user_text:
            continue

        # Deterministic guardrail check before generation (layered on top of the model's own refusals)
        if not args.model_only and any(re.search(pat, user_text.lower()) for pat in SAFETY_REFUSAL_PATTERNS):
            print(f"\n[ASSISTANT]: {REFUSAL_TEXT}\n" + "-" * 60 + "\n")
            continue

        messages = [
            {"role": "system", "content": SYSTEM_PROMPTS[choice]},
            {"role": "user", "content": USER_TEMPLATES[choice].format(acr=acr, text=user_text)},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([prompt], return_tensors="pt", add_special_tokens=False).to(model.device)

        print("\n[thinking...]", flush=True)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs, max_new_tokens=200, do_sample=False,
                temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"\n[ASSISTANT]: {response}\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()