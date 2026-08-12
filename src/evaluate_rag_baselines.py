import os
import json
from datetime import datetime
from typing import List, Dict

from dotenv import load_dotenv
import logging
import warnings

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document


# -------------------------
# Noise suppression (no dependency changes)
# -------------------------
os.environ["ANONYMIZED_TELEMETRY"] = os.getenv("ANONYMIZED_TELEMETRY", "False")
os.environ["CHROMA_TELEMETRY"] = os.getenv("CHROMA_TELEMETRY", "False")

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*LangChainDeprecationWarning.*")

for name in ["chromadb", "chromadb.telemetry", "posthog", "opentelemetry", "langchain"]:
    logging.getLogger(name).setLevel(logging.CRITICAL)
logging.basicConfig(level=logging.ERROR)

load_dotenv()


# -------------------------
# Config
# -------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PERSIST_DIR = os.path.join(PROJECT_ROOT, "chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "guardian_env_news_v1")

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_MD_PATH = os.path.join(OUTPUT_DIR, "rag_baseline_evaluation_outputs.md")
OUTPUT_JSONL_PATH = os.path.join(OUTPUT_DIR, "rag_baseline_evaluation_outputs.jsonl")

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

TOP_K = int(os.getenv("RAG_TOP_K", "3")) # modify from 5 to 3


# -------------------------
# Questions
# -------------------------

QUESTIONS = [
    "How is climate change affecting agriculture?",
    "What are the impacts of air pollution in urban areas?",
    "How are governments addressing water scarcity?",
    "What recent actions has the US taken on renewable energy?",
    "What environmental policies were introduced in Europe recently?",
]

# -------------------------
# Prompt templates
# -------------------------
NO_RAG_PROMPT = """You are a helpful assistant.
Answer the question as best as you can.

Question: {question}
"""

RAG_PROMPT = """You are a helpful assistant.
Use ONLY the provided context to answer. If the answer isn't in the context, say you don't know.
Cite sources using (article_id::chunk_id).

Question: {question}

Context:
{context}

Answer:
"""



# -------------------------
# Helpers
# -------------------------
def chunk_ref(d: Document) -> str:
    return f"{d.metadata.get('article_id', 'unknown')}::{d.metadata.get('chunk_id', 'unknown')}"

def format_context(docs: List[Document]) -> str:
    lines = []
    for d in docs:
        aid = d.metadata.get("article_id", "unknown")
        cid = d.metadata.get("chunk_id", "unknown")
        title = (d.metadata.get("title", "") or "").strip()
        date_published = d.metadata.get("date_published", "")
        text = (d.page_content or "").strip().replace("\n", " ")
        if len(text) > 320:
            text = text[:320] + "..."
        lines.append(f"- ({aid}::{cid}) [{date_published}] {title} | {text}")
    return "\n".join(lines)

def docs_to_brief_json(docs: List[Document]) -> List[dict]:
    out = []
    for d in docs:
        out.append({
            "article_id": d.metadata.get("article_id"),
            "chunk_id": d.metadata.get("chunk_id"),
            "date_published": d.metadata.get("date_published"),
            "title": d.metadata.get("title"),
            "snippet": (d.page_content or "")[:400],
        })
    return out

def run_no_rag(llm: ChatOpenAI, question: str) -> str:
    return llm.invoke(NO_RAG_PROMPT.format(question=question)).content

def run_rag(llm: ChatOpenAI, question: str, docs: List[Document]) -> str:
    context = format_context(docs)
    return llm.invoke(RAG_PROMPT.format(question=question, context=context)).content

def retrieve(vectordb: Chroma, query: str, k: int) -> List[Document]:
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)



# -------------------------
# Main
# -------------------------
def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Missing OPENAI_API_KEY. Please set it in .env")

    llm = ChatOpenAI(model=MODEL_NAME, temperature=0)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
    )

    # sanity check
    try:
        n = vectordb._collection.count()
    except Exception:
        n = None
    if n is not None and n == 0:
        raise RuntimeError(
            f"Chroma collection '{COLLECTION_NAME}' is empty. "
            f"Run ingest first (or check persist_directory/collection_name)."
        )

    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header = f"""# Part 2 Evaluation — No RAG vs Simple RAG

**Run time:** {started}  
**LLM:** `{MODEL_NAME}`  
**Embedding:** `{EMBEDDING_MODEL}`  
**Chroma persist dir:** `{PERSIST_DIR}`  
**Collection:** `{COLLECTION_NAME}`  

- **Simple RAG top-k:** {TOP_K}  

> Notes: “No RAG” does not use retrieved evidence.  
> “Simple RAG” are instructed to use **only** retrieved context and cite sources as `(article_id::chunk_id)`.  

---

"""
    with open(OUTPUT_MD_PATH, "w", encoding="utf-8") as fmd:
        fmd.write(header)

    with open(OUTPUT_JSONL_PATH, "w", encoding="utf-8") as fjsonl:
        for idx, q in enumerate(QUESTIONS, start=1):
            print(f"\n=== Running Q{idx}/{len(QUESTIONS)} ===")
            print(q)

            # A) No RAG
            no_rag_answer = run_no_rag(llm, q)

            # B) Simple RAG
            simple_docs = retrieve(vectordb, q, k=TOP_K)
            simple_answer = run_rag(llm, q, simple_docs)

            md_block = f"""## Q{idx}. {q}

### A) No RAG (LLM only)
{no_rag_answer}

### B) Simple RAG (top-{TOP_K} retrieval)
**Retrieved chunks:**
{format_context(simple_docs) if simple_docs else "(empty)"}

**Answer:**
{simple_answer}

---

"""
            with open(OUTPUT_MD_PATH, "a", encoding="utf-8") as fmd:
                fmd.write(md_block)

            record = {
                "question_id": idx,
                "question": q,
                "llm": MODEL_NAME,
                "embedding_model": EMBEDDING_MODEL,
                "collection": COLLECTION_NAME,
                "persist_dir": PERSIST_DIR,
                "params": {
                    "simple_top_k": TOP_K,
                },
                "no_rag_answer": no_rag_answer,
                "simple_rag": {
                    "retrieved": docs_to_brief_json(simple_docs),
                    "answer": simple_answer,
                }, 
                "run_time": started,
            }
            fjsonl.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n Done.")
    print(f"Markdown saved to: {OUTPUT_MD_PATH}")
    print(f"JSONL saved to: {OUTPUT_JSONL_PATH}")


if __name__ == "__main__":
    main()
