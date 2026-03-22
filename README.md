# The Education Tutor for Remote India

A cost-optimized intelligent tutoring system for rural, low-bandwidth settings.

It ingests full state-board textbook PDFs once, builds a local index, and answers curriculum-aligned questions using **Context Pruning** to avoid sending irrelevant chapters to the LLM.

## Tech Stack

- **Backend**: Python, Flask
- **Frontend**: HTML, CSS, JavaScript
- **CLI**: Typer
- **Data Processing**: scikit-learn, NumPy
- **PDF Handling**: pypdf
- **API Communication**: requests
- **Environment Management**: python-dotenv

## Why This Solves The Problem

- Ingests large PDFs and stores chunked index so each query does not re-process full documents.
- Provides two modes:
  - `baseline`: standard RAG over all textbook chunks.
  - `pruned`: chapter-level pruning first, then chunk retrieval only inside selected chapters.
- Tracks estimated token usage, API cost, and prompt bytes to demonstrate savings.

## Architecture

1. **Ingestion (offline, one-time)**
   - Extract text from PDFs (`pypdf`)
   - Detect chapter boundaries from headings
   - Chunk text with overlap
   - Build TF-IDF vector index for chunks and chapter centroids
   - Persist index as JSON + pickle

2. **Querying (online, low cost)**
   - `baseline`: retrieve top-k chunks from full corpus
   - `pruned`: retrieve top-N chapters, then top-k chunks only from those chapters
   - Build compact prompt from selected chunks only
   - Call LLM (OpenAI-compatible API) or local mock mode

3. **Cost & Data Reporting**
   - Approximate token counts and request bytes
   - Estimate per-query API cost using model pricing config
   - Compare `baseline` vs `pruned`

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Place textbook PDFs in `data/pdfs/`.

### 1) Build index

```bash
edu-tutor ingest --pdf-dir data/pdfs --index-dir data/index
```

### 2) Ask one question

```bash
edu-tutor ask --question "What is photosynthesis?" --mode pruned --index-dir data/index
```

### 2b) Run browser UI

```bash
set INDEX_DIR=data/index
python -m tutor.web
```

Open `http://localhost:8000` in your browser.

### 3) Benchmark savings

```bash
edu-tutor benchmark --questions-file examples/questions.txt --index-dir data/index
```

## Environment Variables

- `OPENAI_API_KEY`: optional. If missing, system runs in mock-answer mode.
- `OPENAI_MODEL`: default `gpt-4o-mini`
- `OPENAI_BASE_URL`: optional custom OpenAI-compatible endpoint

## Example Output (benchmark)

- Baseline avg prompt tokens: 2400
- Pruned avg prompt tokens: 950
- Baseline avg estimated cost/query: $0.00180
- Pruned avg estimated cost/query: $0.00072
- Estimated savings: **60.0%**

(Exact numbers depend on textbook content and questions.)

## Files

- `src/tutor/ingest.py`: PDF ingestion and index build
- `src/tutor/retrieval.py`: baseline + pruned retrieval
- `src/tutor/llm.py`: LLM adapter + prompt construction
- `src/tutor/costing.py`: token, bandwidth, and cost estimation
- `src/tutor/cli.py`: command line interface
- `src/tutor/web.py`: local web app and API endpoint
- `examples/questions.txt`: sample evaluation questions

## Notes for Low-Resource Deployments

- Ingestion is one-time and can run on a stronger machine.
- Query pipeline is light enough for CPU-only execution.
- Context pruning reduces both data transfer and API usage.
- You can swap the LLM endpoint to cheaper regional providers.
