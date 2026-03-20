import os
import json
import argparse
import warnings
import logging
from datetime import datetime
from typing import List, TypedDict, Annotated

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END

from logging_config import silence_telemetry_and_noise

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

silence_telemetry_and_noise()
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"
warnings.filterwarnings("ignore")
for name in ["chromadb", "chromadb.telemetry", "posthog", "opentelemetry", "langchain"]:
    logging.getLogger(name).setLevel(logging.CRITICAL)

load_dotenv()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PERSIST_DIR = os.path.join(PROJECT_ROOT, "chroma_db")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "guardian_env_news_v1")
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
RETRIEVER_K = int(os.getenv("ASSIGNMENT4_RETRIEVER_K", "8"))


TEST_QUESTIONS = [
    "How is climate change affecting agriculture?",
    "What are the impacts of air pollution in urban areas?",
    "How are governments addressing water scarcity?",
    "What recent actions has the US taken on renewable energy?",
    "What environmental policies were introduced in Europe recently?",
]

class GraphState(TypedDict, total=False):
    question: str
    rewritten_query: str
    retrieved_docs: List[Document]
    graded_docs: List[Document]
    answer: str


class RewriteOutput(BaseModel):
    rewritten_query: str = Field(
        description="A better retrieval query for vector search over environmental news articles."
    )


class GradeOutput(BaseModel):
    selected_refs: List[str] = Field(
        default_factory=list,
        description="List of article_id::chunk_id references for passages that are relevant enough to use."
    )


def make_llm(temperature: float = 0):
    return ChatOpenAI(model=MODEL_NAME, temperature=temperature)


def make_vectordb():
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
    )

# =========================
# LoRA relevance model
# =========================

LORA_DIR = os.path.join(PROJECT_ROOT, "outputs", "smollm2-relevance-lora")
BASE_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"

_lora_model = None
_lora_tokenizer = None
_lora_device = "cuda" if torch.cuda.is_available() else "cpu"


def load_lora_model():
    global _lora_model, _lora_tokenizer

    if _lora_model is not None:
        return _lora_model, _lora_tokenizer

    print("Loading LoRA relevance model...")

    _lora_tokenizer = AutoTokenizer.from_pretrained(LORA_DIR, use_fast=True)
    if _lora_tokenizer.pad_token is None:
        _lora_tokenizer.pad_token = _lora_tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
    ).to(_lora_device)

    _lora_model = PeftModel.from_pretrained(base, LORA_DIR).to(_lora_device)
    _lora_model.eval()

    return _lora_model, _lora_tokenizer

def lora_make_prompt(question: str, document: str) -> str:
    return (
        "You are a helpful classifier. Follow instructions strictly. "
        "Output only the label with no extra words.\n\n"
        "Instruction: Determine whether the document is relevant to answering the question. "
        "The label must be one of: yes, no. Answer with ONLY the label.\n"
        f"Question: {question}\n"
        f"Document: {document}\n"
        "Label:"
    )


def lora_extract_label(text: str) -> str:
    import re

    def _find(t):
        t = t.lower()
        for lab in ["yes", "no"]:
            if re.search(rf"\b{lab}\b", t):
                return lab
        return "invalid"

    # 第一行优先（关键！）
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    label = _find(first_line)
    if label != "invalid":
        return label

    return _find(text)

@torch.inference_mode()
def lora_grade(question: str, document: str) -> str:
    model, tokenizer = load_lora_model()

    prompt = lora_make_prompt(question, document)

    inputs = tokenizer(prompt, return_tensors="pt").to(_lora_device)
    input_len = inputs["input_ids"].shape[1]

    out = model.generate(
        **inputs,
        max_new_tokens=3,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

    gen_ids = out[0][input_len:]
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    return lora_extract_label(gen_text)


def chunk_ref(d: Document) -> str:
    return f"{d.metadata.get('article_id', 'unknown')}::{d.metadata.get('chunk_id', 'unknown')}"


def format_docs_for_grading(docs: List[Document]) -> str:
    lines = []
    for i, d in enumerate(docs, start=1):
        ref = chunk_ref(d)
        title = (d.metadata.get("title", "") or "").strip()
        date_published = d.metadata.get("date_published", "")
        text = (d.page_content or "").strip().replace("\n", " ")
        if len(text) > 450:
            text = text[:450] + "..."
        lines.append(f"[{i}] ref={ref} | date={date_published} | title={title}\n{text}")
    return "\n\n".join(lines)


def format_context(docs: List[Document]) -> str:
    lines = []
    for d in docs:
        ref = chunk_ref(d)
        title = (d.metadata.get("title", "") or "").strip()
        date_published = d.metadata.get("date_published", "")
        text = (d.page_content or "").strip().replace("\n", " ")
        if len(text) > 400:
            text = text[:400] + "..."
        lines.append(f"- ({ref}) [{date_published}] {title} | {text}")
    return "\n".join(lines)


def query_rewrite_node(state: GraphState) -> GraphState:
    question = state["question"]
    llm = make_llm().with_structured_output(RewriteOutput)
    prompt = f"""
You are a query rewriting agent for an environmental news retrieval system.

Your task is to convert a user question into a short, effective search query
for retrieving relevant news articles.

Guidelines:
- Keep the main topic, time period, and location if mentioned.
- Use concise keyword-style phrases (not full sentences).
- Prefer concrete terms (e.g., "wildfire", "flood", "El Niño", "Antarctica").
- Do NOT add new facts or assumptions.
- Do NOT make the query too abstract.

User question:
{question}

Output:
Return the rewritten query.
"""

    result = llm.invoke(prompt)
    return {"rewritten_query": result.rewritten_query.strip()}


def retrieve_node(state: GraphState) -> GraphState:
    query = state.get("rewritten_query") or state["question"]
    vectordb = make_vectordb()
    retriever = vectordb.as_retriever(search_kwargs={"k": RETRIEVER_K})
    docs = retriever.invoke(query)
    return {"retrieved_docs": docs}


def doc_grader_node(state: GraphState) -> GraphState:
    question = state["question"]
    docs = state.get("retrieved_docs", [])
    llm = make_llm().with_structured_output(GradeOutput)
    candidates_text = format_docs_for_grading(docs)
    prompt = f"""
You are a document relevance grader for an environmental news RAG system.

Given a user question and several retrieved news document chunks, decide which
chunks are useful for answering the question.

Relevance criteria:
- Select a chunk if it directly answers the question, OR
- it provides partially useful information such as related event details,
  time period, location, or supporting background
- Exclude chunks only if they are clearly unrelated

Be permissive: it is better to keep slightly relevant documents than to discard useful context.

User question:
{question}

Retrieved document chunks:
{candidates_text}

Return the references of the relevant chunks.
"""

    result = llm.invoke(prompt)
    selected = set(result.selected_refs)
    graded_docs = [d for d in docs if chunk_ref(d) in selected]  # fallback added

    if not graded_docs and docs: # fallback added
        graded_docs = docs[:2] # fallback added

    # graded_docs = [d for d in docs if chunk_ref(d) in selected]
    return {"graded_docs": graded_docs}


def doc_grader_node_lora(state: GraphState) -> GraphState:
    question = state["question"]
    docs = state.get("retrieved_docs", [])

    graded_docs = []

    for d in docs:
        pred = lora_grade(question, d.page_content)

        if pred == "yes":
            graded_docs.append(d)

    # fallback（保留你原来的逻辑，非常重要）
    if not graded_docs and docs:
        graded_docs = docs[:2]

    return {"graded_docs": graded_docs}


def final_answer_node(state: GraphState) -> GraphState:
    question = state["question"]
    docs = state.get("graded_docs", [])

    if not docs:
        return {"answer": "I do not know based on the retrieved articles."}

    context = format_context(docs)
    llm = make_llm()

    prompt = f"""
You are the final answer generator in an environmental news RAG pipeline.

You are given:
- a user question
- a set of relevant news document excerpts

Your task is to answer the question using ONLY the provided documents.

Rules:
- If the documents do not contain enough information, say:
  "I do not know based on the retrieved articles."
- Start with a direct, concise answer to the question.
- Then provide 1-3 short supporting points based on the documents.
- Do NOT use outside knowledge.
- Do NOT hallucinate facts.

User question:
{question}

Relevant document excerpts:
{context}

Output:
A short, clear answer grounded in the provided documents.
"""

    response = llm.invoke(prompt)
    return {"answer": response.content}


# def build_graph():
#     workflow = StateGraph(GraphState)
#     workflow.add_node("query_rewrite", query_rewrite_node)
#     workflow.add_node("retrieve", retrieve_node)
#     workflow.add_node("doc_grader", doc_grader_node)
#     workflow.add_node("final_answer", final_answer_node)

#     workflow.add_edge(START, "query_rewrite")
#     workflow.add_edge("query_rewrite", "retrieve")
#     workflow.add_edge("retrieve", "doc_grader")
#     workflow.add_edge("doc_grader", "final_answer")
#     workflow.add_edge("final_answer", END)
#     return workflow.compile()


def build_graph_base():
    workflow = StateGraph(GraphState)
    workflow.add_node("query_rewrite", query_rewrite_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("doc_grader", doc_grader_node)
    workflow.add_node("final_answer", final_answer_node)

    workflow.add_edge(START, "query_rewrite")
    workflow.add_edge("query_rewrite", "retrieve")
    workflow.add_edge("retrieve", "doc_grader")
    workflow.add_edge("doc_grader", "final_answer")
    workflow.add_edge("final_answer", END)
    return workflow.compile()


def build_graph_lora():
    workflow = StateGraph(GraphState)
    workflow.add_node("query_rewrite", query_rewrite_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("doc_grader", doc_grader_node_lora)
    workflow.add_node("final_answer", final_answer_node)

    workflow.add_edge(START, "query_rewrite")
    workflow.add_edge("query_rewrite", "retrieve")
    workflow.add_edge("retrieve", "doc_grader")
    workflow.add_edge("doc_grader", "final_answer")
    workflow.add_edge("final_answer", END)
    return workflow.compile()


def save_graph_mermaid(app):
    graph_obj = app.get_graph()
    mermaid_text = graph_obj.draw_mermaid()
    out_path = os.path.join(OUTPUT_DIR, "assignment4_graph.mmd")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(mermaid_text)
    return out_path, mermaid_text


def run_one_question(app, question: str):
    result = app.invoke({"question": question})
    return {
        "question": question,
        "rewritten_query": result.get("rewritten_query", ""),
        "retrieved_refs": [chunk_ref(d) for d in result.get("retrieved_docs", [])],
        "graded_refs": [chunk_ref(d) for d in result.get("graded_docs", [])],
        "answer": result.get("answer", ""),
    }


def main():
    print("main is running")

    parser = argparse.ArgumentParser(description="Assignment 4 multi-agent RAG for environment news")
    parser.add_argument("--mode", choices=["base", "lora"], default="base")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Missing OPENAI_API_KEY. Please set it in .env")

    if args.mode == "base":
        app = build_graph_base()
    else:
        app = build_graph_lora()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    jsonl_path = os.path.join(OUTPUT_DIR, f"assignment4_{args.mode}_outputs_{ts}.jsonl")
    md_path = os.path.join(OUTPUT_DIR, f"assignment4_{args.mode}_outputs_{ts}.md")

    results = []
    for q in TEST_QUESTIONS:
        results.append(run_one_question(app, q))

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Assignment 4 Multi-Agent RAG Test Runs ({args.mode})\n\n")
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
