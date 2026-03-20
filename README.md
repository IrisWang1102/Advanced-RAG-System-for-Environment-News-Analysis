# MLDS424 Final Stitching Project

## Advanced Multi-Agent RAG with a LoRA Fine-Tuned Relevance Agent

**Author:** Yinghong Wang

---

## 1. Project Overview

This final stitching project combines the work from:

* **Assignment 1:** Simple RAG with ChromaDB
* **Assignment 2:** Prompt engineering
* **Assignment 3:** LoRA fine-tuning
* **Assignment 4:** Multi-agent advanced RAG

The final system is an **advanced agentic RAG pipeline for environment news question answering**. It uses:

* a **persistent Chroma vector database**
* multiple **LLM-based agents**
* a **LoRA fine-tuned model** as one of the agents
* a simple **CLI-style front end**

The project domain is **Guardian environment-related news** from late 2023 to early 2024. This time range is useful because some of the content is beyond the base model’s knowledge window, making retrieval necessary for grounded answers.

---

## 2. Final System Design

The final advanced RAG pipeline is:

```text
User Question
   ↓
Query Rewrite Agent
   ↓
Retriever (ChromaDB)
   ↓
Document Grader Agent
   ↓
Final Answer Generator
```

### Agents used

1. **Query Rewrite Agent**

   * rewrites the user question into a retrieval-friendly search query

2. **Retriever**

   * retrieves top-k chunks from the Chroma vector database

3. **Document Grader Agent**

   * filters retrieved chunks for relevance
   * supports two versions:

     * **base LLM grader**
     * **LoRA fine-tuned relevance grader**

4. **Final Answer Generator**

   * answers using only the selected chunks

This multi-agent design extends the basic RAG workflow from Assignment 1 into a more interpretable and more selective pipeline.

---

## 3. LoRA Fine-Tuned Agent

In Assignment 3, LoRA was originally used for a classification task with a small language model. For the final stitching project, that LoRA workflow was adapted into a **document relevance classifier**:

* **Base model:** `HuggingFaceTB/SmolLM2-360M-Instruct`
* **Task:** classify `(question, document)` pairs as:

  * `yes`
  * `no`

The fine-tuned LoRA model is used as the **document grader agent** inside the advanced RAG pipeline.

This design was chosen because a small LoRA model is better suited to a short, structured yes/no classification task than to long-form answer generation. The Assignment 3 README already established the LoRA workflow with SmolLM2 and PEFT; this project reuses that workflow for relevance grading.

---

## 4. Repository Structure

Based on the final project layout, the repository is organized as follows:

```text
stitching-project-IrisWang1102/
│
├── .venv/                                   # local virtual environment (not committed)
├── chroma_db/                               # persistent Chroma database
│   ├── chroma.sqlite3
│   └── ...                                  # Chroma internal files
├── data/
│   └── guardian_environment_news.csv        # environment news dataset
├── outputs/
│   ├── smollm2-relevance-lora/              # saved LoRA adapter
│   ├── assignment4_base_outputs_*.jsonl
│   ├── assignment4_base_outputs_*.md
│   ├── assignment4_lora_outputs_*.jsonl
│   ├── assignment4_lora_outputs_*.md
│   ├── assignment4_graph.mmd
│   ├── base_llm_basic_RAG_outputs.jsonl
│   └── base_llm_basic_RAG_outputs.md
│
├── src/
│   ├── assignment4_multi_agent_rag.py       # final advanced RAG pipeline
│   ├── base_llm_basic_RAG.py                # Base LLM + Basic RAG evaluation
│   ├── ingest_chroma.py                     # build persistent ChromaDB
│   ├── check_persist.py                     # verify vector DB persistence
│   ├── query_simple_rag.py                  # simple RAG single-query demo
│   ├── logging_config.py                    # suppress telemetry/log noise
│   └── run_assignment4_tests.py             # older assignment4 test helper
│
├── build_relevance_data.py                  # convert relevance dataset to LoRA text format
├── fine_tune_relevance.py                   # LoRA fine-tuning for relevance grading
├── generate_relevance_dataset.py            # auto-generate relevance yes/no dataset
├── test_relevance_base.py                   # evaluate base small model on relevance task
├── test_relevance_finetuned.py              # evaluate LoRA model on relevance task
├── train_relevance.jsonl                    # generated relevance dataset
├── test_relevance.jsonl                     # generated relevance dataset
├── train_relevance_lora.jsonl               # LoRA-formatted train data
├── test_relevance_lora.jsonl                # LoRA-formatted test data
│
├── Stitching_sample_outputs.md              # final comparison document
├── requirements.txt
├── README.md
├── .env                                     # API key/config (not committed)
└── .gitignore
```

This structure extends the Assignment 1 RAG repo with LoRA training/evaluation files from Assignment 3 and the advanced multi-agent RAG system from Assignment 4.  

---

## 5. Environment Setup

### 5.1 Create and activate a virtual environment

Windows PowerShell:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 5.2 Install dependencies

```bash
pip install -r requirements.txt
```

This matches the general setup pattern used across Assignments 1, 3, and 4.  

---

## 6. Required `.env` File

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=YOUR_KEY_HERE
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
CHROMA_COLLECTION=guardian_env_news_v1
ANONYMIZED_TELEMETRY=False
CHROMA_TELEMETRY=False
CHROMA_COLLECTION=guardian_env_news_v1
CHROMA_DIR=chroma_db
```

### Notes

* Do **not** commit `.env`
* The embedding model must stay consistent between **ingest** and **query**
* `CHROMA_COLLECTION` should remain the same across all Chroma-related scripts

The Assignment 1 README already emphasized using the same embedding model and consistent collection name when working with Chroma.

---

## 7. Dataset and ChromaDB Generation

### 7.1 Dataset
Download the dataset

Download from Kaggle:

Guardian environment-related news:
https://www.kaggle.com/datasets/beridzeg45/guardian-environment-related-news

Place the CSV file here:

```text
data/guardian_environment_news.csv
```

The project uses a Guardian environment-related news dataset filtered to late 2023 / early 2024. This was the core dataset used to build the RAG system in Assignment 1.

### 7.2 Build ChromaDB

Run:

```bash
python src/ingest_chroma.py
```

This script:

* loads and filters the dataset
* chunks the articles
* embeds the chunks with `text-embedding-3-small`
* stores them in a **persistent local Chroma database**

Expected output includes chunk counts and confirmation that vectors were inserted into the `guardian_env_news_v1` collection. Assignment 1 documentation describes this ingest flow and the use of persistent Chroma storage.

### 7.3 Verify persistence

Run:

```bash
python src/check_persist.py
```

This checks that the Chroma database persists correctly and that vectors can be reloaded later. Assignment 1 explicitly included this persistence verification step.

---

## 8. Python Files and Their Roles

### Core RAG / Retrieval files

* `src/ingest_chroma.py`

  * creates the persistent vector DB
* `src/check_persist.py`

  * verifies Chroma persistence
* `src/query_simple_rag.py`

  * single-query simple RAG demo
* `src/base_llm_basic_RAG.py`

  * evaluates **Base LLM** and **Basic RAG**

### Advanced RAG files

* `src/assignment4_multi_agent_rag.py`

  * main advanced multi-agent RAG pipeline
  * supports:

    * base grader
    * LoRA grader

### LoRA relevance-grading files

* `generate_relevance_dataset.py`

  * generates `question + document -> yes/no` dataset from Chroma
* `build_relevance_data.py`

  * converts raw relevance data into text format for LoRA training
* `fine_tune_relevance.py`

  * fine-tunes SmolLM2 with LoRA on relevance labels
* `test_relevance_base.py`

  * evaluates the untuned small model on the relevance task
* `test_relevance_finetuned.py`

  * evaluates the fine-tuned LoRA model on the relevance task

### Utility / project files

* `src/logging_config.py`

  * suppresses Chroma/OpenTelemetry noise
* `Stitching_sample_outputs.md`

  * final qualitative comparison document
* `README.md`

  * project documentation

---

## 9. Recommended Run Order

This is the recommended full run order for reproducing the entire project.

### Step 1 — Set up environment

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2 — Build the vector DB

```bash
python src/ingest_chroma.py
python src/check_persist.py
```

### Step 3 — Run Base LLM and Basic RAG evaluation

```bash
python src/base_llm_basic_RAG.py
```

### Step 4 — Generate relevance dataset for LoRA

```bash
python generate_relevance_dataset.py
python build_relevance_data.py
```

### Step 5 — Fine-tune LoRA relevance grader

```bash
python fine_tune_relevance.py
```

### Step 6 — Evaluate base vs fine-tuned relevance classifier

```bash
python test_relevance_base.py
python test_relevance_finetuned.py
```

### Step 7 — Run advanced RAG with base grader

```bash
python src/assignment4_multi_agent_rag.py --mode base
```

### Step 8 — Run advanced RAG with LoRA grader

```bash
python src/assignment4_multi_agent_rag.py --mode lora
```

This sequence naturally reflects how the project builds from Assignment 1 to Assignment 4. Assignment 1 established simple RAG and evaluation; Assignment 3 established LoRA fine-tuning; Assignment 4 established the multi-agent graph; the final stitching project combines them.  

---

## 10. Commands for Main Scripts

### Build Chroma

```bash
python src/ingest_chroma.py
```

### Check persistence

```bash
python src/check_persist.py
```

### Simple RAG demo

```bash
python src/query_simple_rag.py
```

### Base LLM + Basic RAG evaluation

```bash
python src/base_llm_basic_RAG.py
```

### Generate relevance dataset

```bash
python generate_relevance_dataset.py
```

### Convert relevance data for LoRA

```bash
python build_relevance_data.py
```

### Fine-tune LoRA

```bash
python fine_tune_relevance.py
```

### Evaluate base relevance classifier

```bash
python test_relevance_base.py
```

### Evaluate LoRA relevance classifier

```bash
python test_relevance_finetuned.py
```

### Run advanced RAG (base grader)

```bash
python src/assignment4_multi_agent_rag.py --mode base
```

### Run advanced RAG (LoRA grader)

```bash
python src/assignment4_multi_agent_rag.py --mode lora
```

---

## 11. Output Files

### ChromaDB outputs

Produced by:

```bash
python src/ingest_chroma.py
```

Files/folders:

* `chroma_db/`
* `chroma.sqlite3`
* internal Chroma files

Content:

* persistent vector database of embedded news chunks

---

### Base LLM + Basic RAG outputs

Produced by:

```bash
python src/base_llm_basic_RAG.py
```

Files:

* `outputs/base_llm_basic_RAG_outputs.md`
* `outputs/base_llm_basic_RAG_outputs.jsonl`

Content:

* same evaluation questions
* Base LLM answers
* Basic RAG retrieved chunks
* Basic RAG answers

---

### LoRA adapter outputs

Produced by:

```bash
python fine_tune_relevance.py
```

Folder:

* `outputs/smollm2-relevance-lora/`

Content:

* LoRA adapter weights
* tokenizer files
* PEFT config
* training checkpoints (if saved)

This extends the LoRA fine-tuning workflow described in Assignment 3, but for relevance grading instead of emotion classification.

---

### Advanced RAG outputs

Produced by:

```bash
python src/assignment4_multi_agent_rag.py --mode base
python src/assignment4_multi_agent_rag.py --mode lora
```

Files:

* `outputs/assignment4_base_outputs_*.md`
* `outputs/assignment4_base_outputs_*.jsonl`
* `outputs/assignment4_lora_outputs_*.md`
* `outputs/assignment4_lora_outputs_*.jsonl`

Content:

* rewritten query
* retrieved chunk references
* graded chunk references
* final answer

---

### Graph output

Produced by:

```bash
python src/assignment4_multi_agent_rag.py ...
```

File:

* `outputs/assignment4_graph.mmd`

Content:

* Mermaid graph of the multi-agent workflow

Assignment 4 documentation already described the graph structure and the LangGraph state/node design.

---

## 12. Evaluation Setup

The final stitching project compares 4 systems on the same questions:

1. **Base LLM**
2. **Basic RAG**
3. **Advanced RAG (base grader)**
4. **Advanced RAG (LoRA grader)**

This comparison is saved in:

```text
Stitching_sample_outputs.md
```

The qualitative comparison focuses on:

* answer grounding
* retrieval quality
* document filtering behavior
* hallucination reduction
* differences between base and LoRA grading

---

## 13. Key Observations

### Base LLM

* provides generic answers
* may rely on outdated knowledge
* lacks grounding in retrieved articles

### Basic RAG

* improves factual grounding
* provides chunk-based evidence
* still depends heavily on raw retrieval quality

### Advanced RAG (base grader)

* introduces query rewriting
* filters retrieved chunks using an LLM-based grader
* produces more structured and focused answers

### Advanced RAG (LoRA grader)

* uses a task-specific fine-tuned relevance classifier
* tends to be more conservative in document filtering
* often produces more focused answers, but may remove partially useful context

---

## 14. Notes

* `.env` should never be committed
* `.venv/` should not be committed
* Chroma telemetry warnings may still appear in some environments but do not affect functionality
* Use the same embedding model for ingest and query
* Keep `CHROMA_COLLECTION` consistent across scripts

These reproducibility notes are consistent with the Assignment 1 guidance around Chroma usage and persistent retrieval.

---

## 15. Conclusion

This final stitching project demonstrates how a basic RAG system can be extended into an **advanced agentic RAG workflow** by combining:

* vector retrieval
* prompt engineering ideas
* LoRA fine-tuning
* multi-agent coordination

The final system shows that a **LoRA fine-tuned relevance agent** can meaningfully change document selection behavior inside an advanced RAG pipeline, leading to more focused and better-grounded answers.


