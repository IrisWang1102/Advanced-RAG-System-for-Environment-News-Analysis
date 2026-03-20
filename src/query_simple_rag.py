from logging_config import silence_telemetry_and_noise
silence_telemetry_and_noise()

import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma

# ---- Disable Chroma telemetry noise ----
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

load_dotenv()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PERSIST_DIR = os.path.join(PROJECT_ROOT, "chroma_db")
COLLECTION_NAME = "guardian_env_news_v1"

PROMPT_TEMPLATE = """You are a helpful assistant.
Use ONLY the provided context to answer. If the answer isn't in the context, say you don't know.
Cite sources using (article_id::chunk_id).

Question: {question}

Context:
{context}

Answer:
"""

def format_context(docs):
    lines = []
    for d in docs:
        article_id = d.metadata.get("article_id", "unknown")
        chunk_id = d.metadata.get("chunk_id", "unknown")
        title = d.metadata.get("title", "")
        date_published = d.metadata.get("date_published", "")
        text = d.page_content.strip().replace("\n", " ")
        if len(text) > 260:
            text = text[:260] + "..."
        lines.append(f"- ({article_id}::{chunk_id}) [{date_published}] {title} | {text}")
    return "\n".join(lines)

def main():
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    embeddings = OpenAIEmbeddings(model=embedding_model)
    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
    )

    # Retriever (no deprecated method)
    retriever = vectordb.as_retriever(search_kwargs={"k": 5})

    # a random test question
    question = "What major environmental policy or event is discussed in the articles, and what are the key details?"

    # New API: invoke()
    docs = retriever.invoke(question)

    context = format_context(docs)
    print("=== Retrieved Chunks ===")
    print(context if context else "(empty)")

    llm = ChatOpenAI(model=model_name, temperature=0)
    prompt = PROMPT_TEMPLATE.format(question=question, context=context)
    resp = llm.invoke(prompt)

    print("\n=== LLM Answer ===")
    print(resp.content)

if __name__ == "__main__":
    main()

