#!/usr/bin/env python3
"""
03_check_contamination.py
Verifies zero data contamination between training/validation splits and the held-out
100-item test set using both exact string matching and 5-gram Jaccard similarity.
"""

import argparse
import json
import re
from pathlib import Path


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def get_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    tokens = normalize(text).split()
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_texts(jsonl_path: Path, is_test: bool = False) -> list[str]:
    texts = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if is_test:
                texts.append(obj["input"])
            else:
                texts.append(obj["messages"][1]["content"])
    return texts


def main():
    parser = argparse.ArgumentParser(description="Run train/test contamination check.")
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--val", type=str, required=True)
    parser.add_argument("--test", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.35, help="5-gram Jaccard threshold")
    args = parser.parse_args()

    train_texts = load_texts(Path(args.train)) + load_texts(Path(args.val))
    test_texts = load_texts(Path(args.test), is_test=True)

    train_norm = {normalize(t) for t in train_texts}
    train_ngrams = [get_ngrams(t, n=5) for t in train_texts]

    exact_hits = 0
    ngram_hits = 0

    for idx, t_raw in enumerate(test_texts):
        t_norm = normalize(t_raw)
        if t_norm in train_norm:
            exact_hits += 1
            print(f"[CONTAMINATION] Exact match on test index {idx}")

        t_ng = get_ngrams(t_raw, n=5)
        max_sim = max((jaccard(t_ng, tr_ng) for tr_ng in train_ngrams), default=0.0)
        if max_sim >= args.threshold:
            ngram_hits += 1
            print(f"[CONTAMINATION] High 5-gram similarity ({max_sim:.3f}) on test index {idx}")

    print("\n=== CONTAMINATION AUDIT REPORT ===")
    print(f"Total Train+Val Samples Checked : {len(train_texts)}")
    print(f"Total Test Samples Checked      : {len(test_texts)}")
    print(f"Exact String Overlaps           : {exact_hits}")
    print(f"5-Gram Jaccard Overlaps (>= {args.threshold}): {ngram_hits}")

    if exact_hits == 0 and ngram_hits == 0:
        print("STATUS: PASS (0% Contamination Confirmed)")
    else:
        raise SystemExit("STATUS: FAIL (Contamination detected — clean splits before training)")


if __name__ == "__main__":
    main()
