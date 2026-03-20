from logging_config import silence_telemetry_and_noise
silence_telemetry_and_noise()
import os
import sys
import pandas as pd
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

# ====== Config ======
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PERSIST_DIR = os.path.join(PROJECT_ROOT, "chroma_db")
COLLECTION_NAME = "guardian_env_news_v1"

# csv under data/ folder(data/guardian.csv)
CSV_PATH = os.path.join(PROJECT_ROOT, "data", "guardian_environment_news.csv")

DATE_START = "2023-11-01"
DATE_END_EXCLUSIVE = "2024-02-01"   # time zone end with 2024-01-31

# Chunking (token-aware-ish via tiktoken length function in LangChain)
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80

# limit the max articles number to avoid overuse of usage limits(turn larger after trail stage)
MAX_ARTICLES = 300


def build_docs_from_csv(csv_path: str):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"CSV not found: {csv_path}\n"
            "Please put csv under the data/ folder. "
        )

    df = pd.read_csv(csv_path)

    # 1) parse and filter the dates
    # The dataset are in the format similiar to "2023-11-15"; errors='coerce' can turn invalid data to NaT
    df["Date Published"] = pd.to_datetime(df["Date Published"], errors="coerce", utc=True)
    df = df.dropna(subset=["Date Published"])

    start = pd.to_datetime(DATE_START, utc=True)
    end = pd.to_datetime(DATE_END_EXCLUSIVE, utc=True)

    df = df[(df["Date Published"] >= start) & (df["Date Published"] < end)].copy()

    # 2) data cleaning to drop all blanks
    df["Article Text"] = df["Article Text"].fillna("")
    df["Title"] = df["Title"].fillna("")
    df["Intro Text"] = df["Intro Text"].fillna("")
    df["Authors"] = df["Authors"].fillna("")

    df = df[df["Article Text"].str.strip().astype(bool)]
    df = df.reset_index(drop=True)

    # 3) control for the article sizes
    if MAX_ARTICLES and len(df) > MAX_ARTICLES:
        df = df.iloc[:MAX_ARTICLES].copy()

    # 4) LangChain Documents(has not been chunked yet)
    base_docs = []
    for i, row in df.iterrows():
        title = str(row["Title"]).strip()
        intro = str(row["Intro Text"]).strip()
        authors = str(row["Authors"]).strip()
        body = str(row["Article Text"]).strip()

        # embedding: title + intro + body(authors is better as metadata, not necessary to fit in)
        full_text = "\n\n".join([t for t in [title, intro, body] if t])

        # generate article_id(Using line number + date)
        date_str = row["Date Published"].strftime("%Y-%m-%d")
        article_id = f"guardian_{date_str}_{i}"

        metadata = {
            "article_id": article_id,
            "title": title,
            "authors": authors,
            "date_published": date_str,
            "source": "kaggle_guardian_environment_related_news",
        }

        base_docs.append(Document(page_content=full_text, metadata=metadata))

    return base_docs


def chunk_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunked_docs = []
    for d in docs:
        splits = splitter.split_text(d.page_content)
        for j, chunk in enumerate(splits):
            md = dict(d.metadata)
            md["chunk_id"] = j
            md["chunk_chars"] = len(chunk)
            chunked_docs.append(Document(page_content=chunk, metadata=md))
    return chunked_docs


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY in .env")

    embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    embeddings = OpenAIEmbeddings(model=embedding_model)

    print("Loading and filtering CSV...")
    base_docs = build_docs_from_csv(CSV_PATH)
    print(f"Articles after date filter: {len(base_docs)}")

    print("Chunking...")
    chunked_docs = chunk_docs(base_docs)
    print(f"Total chunks: {len(chunked_docs)}")

    print("Loading/creating Chroma (persistent)...")
    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
    )

    # Optional during debugging: Clear the current collection (compatible with where clauses).
    try:
        existing = vectordb._collection.get(include=[])
        existing_ids = existing.get("ids", []) or []
        if existing_ids:
            vectordb._collection.delete(ids=existing_ids)
            print(f"Cleared existing docs: {len(existing_ids)}")
    except Exception as e:
        print(f"Skip clearing collection (non-fatal): {e}")


    ids = [
        f"{d.metadata['article_id']}::{d.metadata['chunk_id']}"
        for d in chunked_docs
    ]

    print("Embedding + upserting to Chroma (this may take a bit)...")
    vectordb.add_documents(chunked_docs, ids=ids)

    print("\n Ingest done.")
    print(f"Persist dir: {os.path.abspath(PERSIST_DIR)}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Chunks inserted: {len(chunked_docs)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n Error: {e}")
        sys.exit(1)
