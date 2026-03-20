import json
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import accuracy_score, f1_score, classification_report

MODEL_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
LABELS = ["yes", "no"]

SYSTEM_PROMPT = (
    "You are a helpful classifier. "
    "Follow instructions strictly. Output only the label with no extra words."
)

INSTRUCTION = (
    "Determine whether the document is relevant to answering the question. "
    "The label must be one of: yes, no. "
    "Answer with ONLY the label."
)

def make_prompt(question: str, document: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Instruction: {INSTRUCTION}\n"
        f"Question: {question}\n"
        f"Document: {document}\n"
        f"Label:"
    )

def extract_label(text: str) -> str:
    t = text.lower()

    for junk in ["answer:", "label:", "response:", "final:"]:
        t = t.replace(junk, " ")

    for lab in LABELS:
        if re.search(rf"\b{lab}\b", t):
            return lab

    return "invalid"

@torch.inference_mode()
def generate_label(model, tokenizer, prompt: str, device: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    out_ids = model.generate(
        **inputs,
        max_new_tokens=6,
        min_new_tokens=1,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    gen_ids = out_ids[0][input_len:]
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    print("RAW_GEN:", repr(gen_text))
    return extract_label(gen_text)

def load_jsonl(path: str):
    items = []
    with Path(path).open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[JSON ERROR] {path} line {lineno}: {line[:80]}...")
                raise
    return items

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()

    test_items = load_jsonl("test_relevance.jsonl")

    y_true, y_pred = [], []

    for i, ex in enumerate(test_items):
        prompt = make_prompt(ex["question"], ex["document"])
        pred = generate_label(model, tokenizer, prompt, device)
        y_true.append(ex["label"])
        y_pred.append(pred)

        if i < 10:
            print("=" * 60)
            print("Question:", ex["question"])
            print("Gold:", ex["label"])
            print("Pred:", pred)

    valid_mask = [p in LABELS for p in y_pred]
    y_true_v = [t for t, m in zip(y_true, valid_mask) if m]
    y_pred_v = [p for p, m in zip(y_pred, valid_mask) if m]

    coverage = sum(p in LABELS for p in y_pred) / len(y_pred)
    acc_all = sum(p == t for p, t in zip(y_pred, y_true)) / len(y_true)

    print("Coverage(valid label %):", round(coverage, 4))
    print("Accuracy(all incl invalid):", round(acc_all, 4))

    print("\n=== Base Model Evaluation (valid preds only) ===")
    if len(y_true_v) == 0:
        print("No valid predictions.")
        return

    acc = accuracy_score(y_true_v, y_pred_v)
    f1 = f1_score(y_true_v, y_pred_v, average="macro")
    print("Accuracy:", round(acc, 4))
    print("Macro-F1 :", round(f1, 4))
    print("\nReport:\n", classification_report(y_true_v, y_pred_v, labels=LABELS, zero_division=0))

if __name__ == "__main__":
    main()