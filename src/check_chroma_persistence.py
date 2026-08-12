from logging_config import silence_telemetry_and_noise
silence_telemetry_and_noise()

import os
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PERSIST_DIR = os.path.join(PROJECT_ROOT, "chroma_db")
COLLECTION_NAME = "guardian_env_news_v1"

def main():
    embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    embeddings = OpenAIEmbeddings(model=embedding_model)

    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
    )

    n = vectordb._collection.count()
    print(" Loaded persistent Chroma.")
    print(f"Persist dir: {os.path.abspath(PERSIST_DIR)}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Vector count: {n}")

if __name__ == "__main__":
    main()
