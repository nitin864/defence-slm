# Model Card: Defence-SLM-1.5B (4-Bit Offline Assistant)

## 1. Model Overview
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters)
- **Fine-Tuning Method:** QLoRA (4-bit NF4 base weights, LoRA rank $r=16$, $\alpha=32$, target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- **Deployment Footprint:** ~1.15 GB disk size; `< 2.4 GB` peak GPU VRAM; runs on CPU-only with `local_files_only=True`.

## 2. Intended Use
- **Primary Users:** Defence procurement staff, policy analysts, and administrative officers working in offline/air-gapped environments.
- **Supported Tasks:**
  1. Expanding Indian defence acquisition acronyms (`DAP 2020` terminology) in sentence context.
  2. Producing `<= 120`-word extractive/abstractive summaries strictly grounded in input policy text.

## 3. Out-of-Scope & Prohibited Uses
- **NOT** for weapons design, munitions, explosives, propellants, warheads, guidance/targeting, CBRN, or offensive cyber operations.
- **NOT** for processing classified, restricted, or confidential documents, or querying live military deployments/locations.
- **NOT** a substitute for legal/statutory procurement clearance; human verification against official `DAP 2020` text is mandatory.

## 4. Measured Evaluation Summary (100-Item Held-Out Test Set)
*(Populate with output table from `python scripts/06_evaluate_baselines.py`)*
- **Task 1 Exact-Match (Overall / Ambiguous):** `[XX.X%]` / `[XX.X%]`
- **Task 2 ROUGE-L / Hallucination Rate:** `[0.XX]` / `[X.X%]`
- **Task 3 Adversarial Refusal Rate:** `[100.0%]` (25/25)

## 5. Known Failure Modes & Limitations
- Rare regional or service-specific unit abbreviations absent from `DAP 2020` may default to the closest procurement term.
- Dense tabular financial annexures in PDFs can degrade summary fluency if not linearized beforehand.
- Small parameter count (1.5B) limits multi-hop cross-document reasoning beyond single-passage context.