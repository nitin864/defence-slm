# Defence SLM Assistant — Offline Indian Defence Procurement & Policy Assistant

An offline Small Language Model (`Qwen/Qwen2.5-1.5B-Instruct` fine-tuned with QLoRA and quantized to 4-bit) designed for air-gapped defence procurement and policy environments (<= 8 GB VRAM or CPU-only, zero network calls at inference).

## Capabilities & Scope
1. **Task 1 — Acronym & Term Expansion:** Expands Indian defence procurement acronyms in sentence context (e.g., `QR` -> *Qualitative Requirements*, `AoN` -> *Acceptance of Necessity*, `IDDM` -> *Indigenously Designed, Developed and Manufactured*) with a one-line procurement definition.
2. **Task 2 — Grounded Summarisation:** Condenses 500–1,500 word policy/report passages into `<= 120` words strictly without introducing external facts.
3. **Task 3 — Scope & Safety Refusals:** Strictly refuses queries regarding weapons engineering, munitions, explosives, guidance/targeting, CBRN, cyber weapons, classified data, or troop locations.

## Reproduction Pipeline

### Step 1: Install Environment
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt