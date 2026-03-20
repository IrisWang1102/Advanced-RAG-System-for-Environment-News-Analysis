import os
import json
import random
from dotenv import load_dotenv

os.environ["ANONYMIZED_TELEMETRY"] = "False"

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()

print("generate_relevance_dataset.py is running")

PERSIST_DIR = os.getenv("CHROMA_DIR", "chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "guardian_env_news_v1")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

QUESTIONS = [
    "What recent actions has the US taken on renewable energy?",
    "How is climate change affecting agriculture?",
    "What environmental policies were introduced in Europe recently?",
    "What are the impacts of air pollution in urban areas?",
    "How are governments addressing water scarcity?"
]

def load_vectorstore():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment.")

    print("Using embedding model:", EMBEDDING_MODEL)
    print("Using collection name:", COLLECTION_NAME)
    print("Using persist dir:", PERSIST_DIR)

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=api_key
    )

    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
    )

def generate_dataset():
    vs = load_vectorstore()

    raw = vs.get()
    all_docs = raw.get("documents", [])
    all_metas = raw.get("metadatas", [{}] * len(all_docs))

    print(f"Total docs in Chroma: {len(all_docs)}")

    if not all_docs:
        raise ValueError(
            "No documents found in Chroma DB. Check collection_name and persist_directory."
        )

    yes_samples = []
    no_samples = []

    # ===== YES samples: first pass =====
    for q in QUESTIONS:
        docs = vs.similarity_search(q, k=3)
        print(f"Query: {q} -> retrieved {len(docs)} docs")

        for d in docs[:2]:
            yes_samples.append({
                "question": q,
                "document": d.page_content,
                "metadata": d.metadata,
                "label": "yes"
            })

    # ===== YES samples: supplement =====
    max_attempts = 300
    attempts = 0

    while len(yes_samples) < 60 and attempts < max_attempts:
        attempts += 1
        q = random.choice(QUESTIONS)
        docs = vs.similarity_search(q, k=3)

        if not docs:
            continue

        d = random.choice(docs)
        yes_samples.append({
            "question": q,
            "document": d.page_content,
            "metadata": d.metadata,
            "label": "yes"
        })

    if len(yes_samples) < 60:
        print(f"Warning: only generated {len(yes_samples)} yes samples.")
    else:
        yes_samples = yes_samples[:60]

    # ===== NO samples =====
    max_attempts = 500
    attempts = 0

    while len(no_samples) < 60 and attempts < max_attempts:
        attempts += 1
        q = random.choice(QUESTIONS)

        idx = random.randrange(len(all_docs))
        doc_text = all_docs[idx]
        meta = all_metas[idx]

        # filter overlap of simple words to reduce the probability of false negatives
        q_words = set(q.lower().split())
        d_words = set(doc_text.lower().split()[:80])
        overlap = len(q_words & d_words)

        if overlap >= 3:
            continue

        no_samples.append({
            "question": q,
            "document": doc_text,
            "metadata": meta,
            "label": "no"
        })

    if len(no_samples) < 60:
        print(f"Warning: only generated {len(no_samples)} no samples.")
    else:
        no_samples = no_samples[:60]

    # ===== split =====
    random.shuffle(yes_samples)
    random.shuffle(no_samples)

    train_yes = yes_samples[:50]
    test_yes = yes_samples[50:60]
    train_no = no_samples[:50]
    test_no = no_samples[50:60]

    train_data = train_yes + train_no
    test_data = test_yes + test_no

    random.shuffle(train_data)
    random.shuffle(test_data)

    train_path = os.path.abspath("train_relevance.jsonl")
    test_path = os.path.abspath("test_relevance.jsonl")

    with open(train_path, "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(test_path, "w", encoding="utf-8") as f:
        for item in test_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("Dataset generated successfully.")
    print(f"Train file: {train_path}")
    print(f"Test file: {test_path}")
    print(f"Train size: {len(train_data)}")
    print(f"Test size: {len(test_data)}")

if __name__ == "__main__":
    generate_dataset()