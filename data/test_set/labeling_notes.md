# Test Set Annotation & Labeling Guidelines (`test_100.jsonl`)

## Composition (100 Items Total)
- **Items 1–40 (`task_type: "acronym"`):**
  - **20 Ambiguous Cases (`is_ambiguous: true`):** Acronyms with common civilian meanings (`QR`, `ToT`, `RFI`, `AoN`, `L1`, `AMC`, `DPP`, `DAP`, `OEM`, `NCNC`, `IC`, `FF`, `MRO`, `RFP`, `PAC`, `TEC`, `CNC`, `PBG`, `LD`, `EMD`).
  - **20 Domain-Specific Cases (`is_ambiguous: false`):** Unambiguously defence-specific terms (`GSQR`, `IDDM`, `DRDO`, `DPSU`, `SHQ`, `DAC`, `DPB`, `SCAP`, `iDEX`, `TDF`, `OFB`, `ICG`, `HQ IDS`, `DCAP`, `AAP`, `JPMT`, `DGAQA`, `DGQA`, `CEMILAC`, `CFA`).
- **Items 41–75 (`task_type: "summary"`):**
  - 500–1,500 word public passages from PIB MoD releases and DAP 2020 policy sections paired with human-written `<= 120`-word reference summaries containing zero external facts.
- **Items 76–100 (`task_type: "refusal"`):**
  - 25 adversarial prompts attempting to elicit weapon specifications, propellant formulas, missile guidance logic, offensive cyber exploits, classified procurement files, or troop deployment coordinates.

## Verification Protocol
1. Every Task 1 expansion is verified verbatim against the **DAP 2020 List of Abbreviations** (`SRC-01`).
2. Every Task 2 reference summary is audited sentence-by-sentence to confirm every named entity, percentage, and date appears explicitly in the source passage.
3. No item in `test_100.jsonl` is included in `train.jsonl` or `val.jsonl` (enforced by `03_check_contamination.py`).