import os
import json
from datetime import datetime

from advanced_rag_pipeline import build_graph, run_one_question

import os
import json
import argparse
from datetime import datetime

from advanced_rag_pipeline import (
    build_graph_base,
    build_graph_lora,
    run_one_question,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TEST_QUESTIONS = [
    "What happened to Antarctic sea ice in late 2023?",
    "What environmental impacts of El Niño were reported in early 2024?",
    "What major climate concerns were reported at the end of 2023?",
    "What unusual environmental events were reported in early 2024?",
    "What environmental news about Antarctica appeared in late 2023?",
]


def main():
    print("main is running")

    parser = argparse.ArgumentParser(description="Run evaluation questions through the advanced RAG pipeline")
    parser.add_argument("--mode", choices=["base", "lora"], default="base")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Missing OPENAI_API_KEY. Please set it in .env")

    if args.mode == "base":
        app = build_graph_base()
    else:
        app = build_graph_lora()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    jsonl_path = os.path.join(OUTPUT_DIR, f"advanced_rag_{args.mode}_test_outputs_{ts}.jsonl")
    md_path = os.path.join(OUTPUT_DIR, f"advanced_rag_{args.mode}_test_outputs_{ts}.md")

    results = []
    for q in TEST_QUESTIONS:
        results.append(run_one_question(app, q))

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Advanced RAG Test Runs ({args.mode})\n\n")
        for i, row in enumerate(results, start=1):
            f.write(f"## Test {i}\n\n")
            f.write(f"**Question**\n\n{row['question']}\n\n")
            f.write(f"**Rewritten query**\n\n{row['rewritten_query']}\n\n")
            f.write(f"**Retrieved refs**\n\n{', '.join(row['retrieved_refs'])}\n\n")
            f.write(f"**Graded refs**\n\n{', '.join(row['graded_refs'])}\n\n")
            f.write(f"**Answer**\n\n{row['answer']}\n\n---\n\n")

    print(f"Saved JSONL results to: {jsonl_path}")
    print(f"Saved Markdown results to: {md_path}")


if __name__ == "__main__":
    main()