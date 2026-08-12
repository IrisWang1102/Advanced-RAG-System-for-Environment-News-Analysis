# Advanced Agentic RAG for Environmental News

An advanced Retrieval-Augmented Generation (RAG) system for question answering over **6,500+ Guardian environmental news chunks**, combining query rewriting, persistent vector retrieval, document relevance grading, and grounded answer generation.

The project explores a central RAG design problem: **retrieval alone does not guarantee that the context passed to an LLM is relevant**. To address this, the system introduces an explicit relevance-grading stage and compares a general-purpose LLM grader with a **LoRA fine-tuned lightweight relevance classifier**.

## Why This Project Matters

Standard RAG pipelines can retrieve semantically similar but partially irrelevant documents and pass them directly to the answer generator. This can introduce noisy context and make generation quality dependent on raw retrieval performance.

This project separates retrieval from relevance judgment:

1. retrieve candidate documents from a vector database;
2. explicitly evaluate whether each document is relevant to the question;
3. generate an answer only from the selected context.

It also explores **small-model specialization within an LLM workflow** by fine-tuning a lightweight model for the constrained relevance-classification task instead of relying exclusively on a general-purpose LLM at every stage.

## Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Query Rewrite]
    B --> C[ChromaDB Retriever]
    C --> D{Relevance Grader}

    D -->|Base Mode| E[General-Purpose LLM Grader]
    D -->|LoRA Mode| F[LoRA Fine-Tuned SmolLM2 Grader]

    E --> G[Selected Documents]
    F --> G

    G --> H[Grounded Answer Generator]
    H --> I[Final Answer]
```

The core workflow is:

```text
User Question
      ↓
Query Rewrite
      ↓
ChromaDB Retrieval
      ↓
Document Relevance Grading
      ├── Base LLM Grader
      └── LoRA Fine-Tuned Grader
      ↓
Selected Context
      ↓
Grounded Answer Generation
```

## Key Features

* **Multi-stage RAG workflow** with explicit retrieval, grading, and generation stages
* **Query rewriting** to convert conversational questions into retrieval-oriented queries
* **Persistent ChromaDB vector store** containing 6,500+ environmental-news chunks
* **Document-level relevance filtering** before answer generation
* Two interchangeable relevance-grading strategies:

  * general-purpose LLM grader
  * LoRA fine-tuned lightweight classifier
* **Grounded generation** constrained to selected retrieved context
* Graceful fallback behavior when relevance filtering becomes overly restrictive
* Comparative evaluation across four LLM/RAG configurations
* Structured intermediate outputs for inspecting retrieval and grading behavior

## Dataset and Knowledge Base

The knowledge base is built from the **Guardian Environment-Related News** dataset available on Kaggle.

The project focuses on environmental news from approximately **November 2023 through January 2024**.

During ingestion:

* articles are loaded and filtered to the target time period;
* text is split into retrieval-friendly chunks;
* chunks are embedded using `text-embedding-3-small`;
* embeddings are stored in a persistent local ChromaDB collection.

The resulting vector store contains **6,575 document chunks** and can be reloaded across sessions without rebuilding the embeddings.

Place the source dataset at:

```text
data/guardian_environment_news.csv
```

## How the Pipeline Works

### 1. Query Rewriting

The first stage transforms the user's question into a concise search-oriented query while preserving important constraints such as topic, time, and location.

This separates conversational user input from the representation used for semantic retrieval.

### 2. Persistent Vector Retrieval

The rewritten query is used to retrieve the top candidate chunks from the persistent ChromaDB collection.

The same embedding model and collection configuration are shared between ingestion and querying so the stored vectors remain reusable across runs.

### 3. Document Relevance Grading

Retrieval similarity alone does not guarantee that a document is useful for answering the original question.

Each retrieved document therefore passes through a separate relevance grader.

The system supports two grading modes.

#### General-Purpose LLM Grader

A general-purpose LLM evaluates each `(question, document)` pair and decides whether the document should be retained.

This provides a flexible relevance judgment without additional model training.

#### LoRA Fine-Tuned Grader

The alternative grader uses:

* **Base model:** `HuggingFaceTB/SmolLM2-360M-Instruct`
* **Fine-tuning:** LoRA with PEFT
* **Input:** `(question, document)`
* **Output:** `yes` / `no`

A relevance dataset is generated from the retrieval corpus and transformed into the format used for LoRA training.

The fine-tuned model is then inserted into the same pipeline as a drop-in replacement for the general-purpose LLM grader.

### 4. Grounded Answer Generation

Only documents retained by the relevance-grading stage are supplied to the final answer generator.

The generation prompt instructs the model to answer using the retrieved excerpts rather than relying on unsupported external information.

The pipeline also includes fallback behavior for cases where relevance grading removes all retrieved candidates, preventing the workflow from failing solely because the filtering stage is too restrictive.

## LoRA Relevance Classifier

The LoRA component is intentionally used for a **narrow classification task rather than long-form generation**.

The relevance problem can be represented as:

```text
Question + Retrieved Document
              ↓
       Relevance Classifier
              ↓
           yes / no
```

This makes the task suitable for experimenting with a smaller specialized model.

The training workflow includes:

```text
Retrieved Corpus
      ↓
Generate Relevance Examples
      ↓
Build Training Format
      ↓
LoRA Fine-Tuning
      ↓
Evaluate Base Model
      ↓
Evaluate Fine-Tuned Model
      ↓
Integrate Grader into RAG Pipeline
```

## Evaluation

The project compares four configurations using the same environmental-news questions:

| System                  | Retrieval | Relevance Filtering | Answer Generation   |
| ----------------------- | --------- | ------------------- | ------------------- |
| **Base LLM**            | —         | —                   | General-purpose LLM |
| **Basic RAG**           | ChromaDB  | —                   | General-purpose LLM |
| **Advanced RAG**        | ChromaDB  | LLM grader          | General-purpose LLM |
| **Advanced RAG + LoRA** | ChromaDB  | Fine-tuned SmolLM2  | General-purpose LLM |

The evaluation focuses primarily on qualitative behavior:

* retrieval relevance;
* document selection;
* answer grounding;
* hallucination behavior;
* differences between general-purpose and task-specific relevance grading.

Example comparisons are available in:

```text
evaluation_examples.md
```

## Key Findings

The experiments highlighted several practical behaviors of multi-stage RAG systems.

### Base LLM

Without retrieval, answers can be generic or depend on model knowledge rather than the target news corpus.

### Basic RAG

Adding vector retrieval provides article-based context and improves grounding, but answer quality remains sensitive to the relevance of the raw retrieved chunks.

### Advanced RAG with LLM Grading

Introducing an explicit document-grading stage makes context selection more selective before generation and provides an inspectable intermediate relevance decision.

### Advanced RAG with LoRA Grading

The fine-tuned relevance model tends to behave **more conservatively** when selecting documents.

This can produce more focused context, but it also exposes an important tradeoff: aggressive filtering can remove partially useful evidence.

The experiments therefore suggest that relevance grading is not simply a binary improvement over retrieval alone—the behavior of the grader itself becomes an important part of overall RAG quality.

## Design Decisions and Tradeoffs

### Retrieval vs. Relevance Grading

Vector similarity is useful for finding candidate documents, but semantic similarity and answer relevance are not identical.

The architecture therefore treats retrieval and relevance judgment as separate stages rather than expecting the vector database to make the complete context-selection decision.

### General-Purpose LLM vs. Specialized Small Model

A general-purpose LLM provides flexible relevance judgments but uses a much more capable model for a constrained binary task.

The LoRA experiment asks whether that narrow responsibility can instead be assigned to a smaller task-specific model.

The goal is not to replace the generation model, but to specialize one component of the larger workflow.

### LoRA vs. Full Fine-Tuning

The relevance task only requires a structured `yes/no` decision. LoRA allows the small base model to be adapted to this task without performing full-parameter fine-tuning.

This keeps the relevance classifier lightweight while still allowing task-specific adaptation.

### Filtering Strictness

More aggressive document filtering is not always better.

A conservative grader may reduce irrelevant context while simultaneously discarding documents containing partially useful evidence. The pipeline therefore includes fallback handling for cases where no retrieved documents survive grading.

This was one of the main practical tradeoffs observed while developing and testing the system.

## Efficiency Considerations

The architecture separates tasks by complexity rather than relying on the same general-purpose LLM for every stage.

- **Persistent retrieval**: ChromaDB stores document embeddings locally, allowing the vector index to be reused across queries without rebuilding the knowledge base.
- **Task-specific grading**: The LoRA path uses a 360M-parameter model for the constrained yes/no relevance task, exploring whether a lightweight specialized model can take over work otherwise handled by a general-purpose LLM.
- **Selective generation context**: Relevance filtering reduces the amount of retrieved context passed to the final answer-generation stage.

The current project does not benchmark end-to-end latency or inference cost, so these are architectural efficiency considerations rather than measured performance improvements. Measuring latency and cost across grading strategies is part of the planned evaluation work.

## Repository Structure

```text
.
├── chroma_db/                       # persistent local ChromaDB
├── data/
│   └── guardian_environment_news.csv
│
├── outputs/                         # generated evaluations and model outputs
│   └── smollm2-relevance-lora/      # saved LoRA adapter
│
├── src/
│   ├── advanced_rag_pipeline.py     # advanced RAG pipeline
│   ├── evaluate_rag_baselines.py    # Base LLM + Basic RAG evaluation
│   ├── ingest_chroma.py             # build persistent vector database
│   ├── check_chroma_persistence.py  # verify persistence
│   ├── simple_rag.py                # simple RAG baseline
│   ├── logging_config.py            # logging configuration
│   └── run_rag_tests.py             # pipeline test runner
│
├── generate_relevance_dataset.py    # generate relevance examples
├── build_relevance_data.py          # prepare LoRA training format
├── fine_tune_relevance.py           # LoRA fine-tuning
├── test_relevance_base.py           # evaluate untuned relevance model
├── test_relevance_finetuned.py      # evaluate fine-tuned relevance model
│
├── train_relevance.jsonl
├── test_relevance.jsonl
├── train_relevance_lora.jsonl
├── test_relevance_lora.jsonl
│
├── evaluation_examples.md
├── requirements.txt
├── README.md
└── .gitignore
```

## Tech Stack

**LLM / NLP**

* OpenAI API
* Hugging Face Transformers
* PEFT / LoRA
* SmolLM2

**RAG / Orchestration**

* LangChain
* LangGraph
* ChromaDB
* OpenAI embeddings

**Engineering**

* Python
* persistent vector storage
* structured model outputs
* environment-based configuration
* automated pipeline testing

## Setup

### 1. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```bash
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create `.env` in the project root:

```env
OPENAI_API_KEY=YOUR_KEY_HERE
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

CHROMA_COLLECTION=guardian_env_news_v1
CHROMA_DIR=chroma_db

ANONYMIZED_TELEMETRY=False
CHROMA_TELEMETRY=False
```

Do **not** commit `.env` or API credentials.

The embedding model and Chroma collection must remain consistent between ingestion and querying.

## Running the Project

### Build the persistent vector database

```bash
python src/ingest_chroma.py
```

### Verify ChromaDB persistence

```bash
python src/check_chroma_persistence.py
```

### Run the simple RAG baseline

```bash
python src/simple_rag.py
```

### Evaluate Base LLM and Basic RAG

```bash
python src/evaluate_rag_baselines.py
```

### Generate relevance-training examples

```bash
python generate_relevance_dataset.py
python build_relevance_data.py
```

### Fine-tune the relevance grader

```bash
python fine_tune_relevance.py
```

### Evaluate the base and fine-tuned relevance models

```bash
python test_relevance_base.py
python test_relevance_finetuned.py
```

### Run Advanced RAG with the general-purpose LLM grader

```bash
python src/advanced_rag_pipeline.py --mode base
```

### Run Advanced RAG with the LoRA grader

```bash
python src/advanced_rag_pipeline.py --mode lora
```

## Future Work

The current evaluation is primarily qualitative. Natural extensions include:

* adding quantitative retrieval and answer-quality evaluation;
* benchmarking the LoRA grader against stronger reranking or cross-encoder baselines;
* measuring latency and inference cost across different relevance-grading strategies.

These experiments would make it possible to quantify the tradeoff between retrieval quality, filtering behavior, model size, and inference efficiency.

## Project Background

This project was developed as a final project for **Northwestern University's MLDS 424 course**.

It integrates work on retrieval-augmented generation, prompt engineering, model fine-tuning, and multi-stage LLM orchestration into a single end-to-end system.

The project evolved from a simple persistent RAG baseline into a modular workflow where retrieval, relevance judgment, and generation can be evaluated and modified independently.
