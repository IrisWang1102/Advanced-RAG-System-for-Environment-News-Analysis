import json
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score, classification_report

BASE_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
LORA_DIR = "outputs/smollm2-relevance-lora"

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

def _find_label(text: str) -> str:
    t = text.lower().strip()
    for junk in ["answer:", "label:", "response:", "final:", "output:", "classifier:"]:
        t = t.replace(junk, " ")

    for lab in LABELS:
        if re.search(rf"\b{lab}\b", t):
            return lab
    return "invalid"

def extract_label(text: str) -> str:
    # 1) look at the first row first
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    label = _find_label(first_line)
    if label != "invalid":
        return label

    # 2)Then, review the first 20 characters of the full text to minimize negative impact from subsequent nonsensical output
    prefix = text[:20]
    label = _find_label(prefix)
    if label != "invalid":
        return label

    # 3)Fianlly, return to full text
    return _find_label(text)

@torch.inference_mode()
def generate_label(model, tokenizer, prompt: str, device: str) -> tuple[str, str]:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    out = model.generate(
        **inputs,
        max_new_tokens=3,
        min_new_tokens=1,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    gen_ids = out[0][input_len:]
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    pred = extract_label(gen_text)
    return pred, gen_text

def load_jsonl(path: str):
    items = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(LORA_DIR, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)

    model = PeftModel.from_pretrained(base, LORA_DIR).to(device)
    model.eval()

    test_items = load_jsonl("test_relevance.jsonl")

    y_true, y_pred = [], []

    for i, ex in enumerate(test_items):
        prompt = make_prompt(ex["question"], ex["document"])
        pred, raw_gen = generate_label(model, tokenizer, prompt, device)

        y_true.append(ex["label"])
        y_pred.append(pred)

        print("RAW_GEN:", repr(raw_gen))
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

    print("\n=== Fine-tuned Model Evaluation (valid preds only) ===")
    if len(y_true_v) == 0:
        print("No valid predictions. Something is wrong with prompts or LoRA load.")
        return

    acc = accuracy_score(y_true_v, y_pred_v)
    f1 = f1_score(y_true_v, y_pred_v, average="macro")
    print("Accuracy:", round(acc, 4))
    print("Macro-F1 :", round(f1, 4))
    print("\nReport:\n", classification_report(y_true_v, y_pred_v, labels=LABELS, zero_division=0))

if __name__ == "__main__":
    main()