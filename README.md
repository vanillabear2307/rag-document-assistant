---
title: RAG Document Assistant
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
suggested_hardware: zero-a10g
---

# RAG Document Assistant — Source-Grounded Q&A & Prompt Engineering Engine

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![LangChain](https://img.shields.io/badge/LangChain-RAG%20Pipeline-1C3C3C)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-0467DF)
![Gradio](https://img.shields.io/badge/Gradio-5.49-F97316)
![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED)

A source-grounded **Retrieval-Augmented Generation (RAG)** document assistant built with **Python**, **LangChain**, **FAISS**, **PyPDF**, **Gradio**, and **OpenRouter / Gemini**. Users upload multi-format documents (`PDF`, `TXT`, `MD`), index page-level chunks into a vector store, inspect assembled prompts live, and query documents using **5 anti-hallucination prompt engineering strategies** with explicit source-page citations and deterministic offline retrieval fallback.

---

## Architecture Overview

```mermaid
flowchart LR
    DOC["Multi-Format Docs<br/>PDF / TXT / MD"]
    PROC["Document Processor<br/>Page Extraction & Overlapping Chunks"]
    EMB["Embedding Layer<br/>Semantic / Local Hash Embeddings"]
    VEC[("FAISS Vector Store<br/>Top-K Similarity Search")]
    PRM["Prompt Strategy Engine<br/>5 Grounded Templates + Live Inspector"]
    LLM["LLM Synthesis<br/>OpenRouter / Gemini + Offline Fallback"]
    UI["Gradio Web UI<br/>Cited Answers & Retrieved Passages"]

    DOC --> PROC --> EMB --> VEC
    UI -->|"User Query"| EMB
    VEC -->|"Top-K Chunks + Page Metadata"| PRM --> LLM --> UI
```

---

## Key Engineering Highlights

- **Multi-Format Ingestion & Page-Aware Chunking (`document_processor.py`):** Extracts text across `PDF`, `TXT`, and `MD` uploads while preserving document filename and 1-indexed page numbers across overlapping sliding-window chunks (`CHUNK_SIZE=900`, `CHUNK_OVERLAP=150`).
- **FAISS Vector Indexing & Resilient Embeddings (`rag_engine.py`):** Supports cloud embeddings alongside a zero-dependency 4,096-dimensional normalized local SHA-256 token projection (`HashEmbeddings`) so indexing and retrieval remain fast and deterministic even in air-gapped or zero-GPU environments.
- **5 Anti-Hallucination Prompt Strategies + Live Prompt Inspector:**
  1. **Strict Anti-Hallucination:** Forces answers strictly from retrieved chunks with a deterministic refusal fallback when context is insufficient.
  2. **Evidence-First Citation:** Extracts verbatim cited evidence bullets (`[Source, Page N]`) prior to synthesizing the final answer.
  3. **Few-Shot Grounded Q&A:** Guides response formatting and citation discipline via in-context examples.
  4. **Executive Matrix:** Synthesizes structured comparison tables and key takeaways from technical/policy documents.
  5. **Custom Persona:** Configurable domain-expert framing bound to retrieved context constraints.
- **Graceful Offline Fallback & Containerized Deployment:** Automatically falls back to extractive cited passage synthesis if no external `OPENROUTER_API_KEY` / `GEMINI_API_KEY` is configured. Ships with a multi-stage-ready `Dockerfile`, `compose.yaml`, Hugging Face Spaces ZeroGPU support, and Google Colab notebook support.
- **Automated Verification Scripts:** Includes `test_prompt_and_rag.py` and `test_rag_pipeline.py` validating document chunking, FAISS top-$k$ retrieval relevance, and all 5 prompt template assemblies end to end.

---

## Repository Structure

| File | Responsibility |
| :--- | :--- |
| `app.py` | Gradio 5 web interface, document indexing workflow, strategy selector, and OpenRouter/extractive answer synthesis |
| `rag_engine.py` | LangChain + FAISS vector store, local/cloud embedding adapters, Top-$K$ retriever, and 5 prompt strategy templates |
| `document_processor.py` | `PyPDF` / text loader, whitespace normalization, and page-preserving overlapping chunk splitter |
| `test_prompt_and_rag.py` | Automated verification suite testing ingestion, FAISS indexing, Top-$K$ retrieval, and prompt strategy assembly |
| `test_rag_pipeline.py` | End-to-end RAG pipeline smoke and retrieval verification tests |
| `Dockerfile` / `compose.yaml` | Production container build and one-command Docker Compose deployment on port `7860` |
| `data/sample_documents/` | Sample documents for instant zero-setup indexing and retrieval testing |

---

## Quick Start

### Option 1 — Run with Docker Compose (Recommended)
```bash
cp .env.example .env
# Optional: set OPENROUTER_API_KEY in .env (runs in extractive cited fallback mode if omitted)

docker compose up --build -d
```
Open **`http://localhost:7860`** in your browser.

### Option 2 — Local Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
python app.py
```

---

## Running the Automated Verification Suite

```bash
python test_prompt_and_rag.py
python test_rag_pipeline.py
```

---

## Environment Variables (`.env.example`)

| Variable | Required | Description |
| :--- | :---: | :--- |
| `OPENROUTER_API_KEY` | Optional | Enables cloud LLM synthesis via OpenRouter (falls back to grounded extractive answers with citations when unset) |
| `OPENROUTER_MODEL` | Optional | Model identifier for OpenRouter completions |
