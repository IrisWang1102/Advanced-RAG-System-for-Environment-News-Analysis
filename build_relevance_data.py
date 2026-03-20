import json
from pathlib import Path

TRAIN_INPUT = "train_relevance.jsonl"
TEST_INPUT = "test_relevance.jsonl"

TRAIN_OUTPUT = "train_relevance_lora.jsonl"
TEST_OUTPUT = "test_relevance_lora.jsonl"

MAX_DOC_CHARS = 1200

SYSTEM_PREFIX = (
    "You are a helpful classifier. Follow instructions strictly. "
    "Output only the label with no extra words."
)

INSTRUCTION = (
    "Determine whether the document is relevant to answering the question. "
    "The label must be one of: yes, no. "
    "Answer with ONLY the label."
)

def normalize_label(label: str) -> str:
    label = label.strip().lower()
    if label not in {"yes", "no"}:
        raise ValueError(f"Invalid label: {label}")
    return label

def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return " ".join(text.split())

def truncate_doc(text: str, max_chars: int = MAX_DOC_CHARS) -> str:
    text = clean_text(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "..."

def convert_file(input_path: str, output_path: str):
    count = 0
    seen = set()

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for line in fin:
            item = json.loads(line)

            question = clean_text(item["question"])
            document = truncate_doc(item["document"])
            label = normalize_label(item["label"])

            # avoid duplicates
            dedup_key = (question, document, label)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            text = (
                f"{SYSTEM_PREFIX}\n\n"
                f"Instruction: {INSTRUCTION}\n"
                f"Question: {question}\n"
                f"Document: {document}\n"
                f"Label: {label}"
            )

            fout.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            count += 1

    print(f"Converted {count} examples -> {output_path}")

def main():
    if not Path(TRAIN_INPUT).exists():
        raise FileNotFoundError(f"Missing file: {TRAIN_INPUT}")
    if not Path(TEST_INPUT).exists():
        raise FileNotFoundError(f"Missing file: {TEST_INPUT}")

    convert_file(TRAIN_INPUT, TRAIN_OUTPUT)
    convert_file(TEST_INPUT, TEST_OUTPUT)

if __name__ == "__main__":
    main()