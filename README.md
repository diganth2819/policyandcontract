# Policy and Contract Q&A — Citation-Grounded RAG System

> Built a citation-grounded RAG system with local embeddings (`BAAI/bge-small-en-v1.5` + FAISS); correctly declined **5 of 5** out-of-scope questions (**0.0% hallucination rate**), delivering page-level verbatim citations on every grounded answer.

## Overview

HR, legal, and compliance teams handle repetitive questions across long policy handbooks, vendor contracts, and privacy notices. General-purpose chatbots risk fabricating clauses or figures when a document does not contain the answer.

**Policy and Contract Q&A** solves this with strict retrieval-augmented generation:
- **Zero external embedding API keys required**: Uses local `sentence-transformers` (`BAAI/bge-small-en-v1.5`) and `faiss-cpu` cosine similarity (`IndexFlatIP`).
- **Page-preserving PDF ingestion**: Parses PDFs page-by-page with PyMuPDF (`pymupdf`), chunks text into ~500 tokens with 80-token sentence-boundary overlap, and retains exact 1-indexed `page_number` and `source_document` metadata.
- **Strict anti-hallucination grounding**:
  1. Enforces a cosine similarity threshold (`SIMILARITY_THRESHOLD=0.56`) so off-topic queries immediately decline.
  2. Performs sentence-level semantic and specific-term evidence verification (filtering out document-title/entity-name leakage) so topically adjacent out-of-scope questions (e.g., *"What is the CEO salary?"*) return exact `"Not found in document"`.
  3. Requires every grounded response to include `answer`, `found: true`, `page_number`, `quoted_passage` (verbatim excerpt), and `source_document`.
- **Configurable LLM or Zero-Key Extractive Mode**:
  - Leave `LLM_API_KEY` blank to run in deterministic **`extractive-grounded`** mode (ideal for local demos and air-gapped environments).
  - Set `LLM_API_KEY` (OpenAI-compatible endpoint) to enable **`llm-grounded`** mode with a strict system prompt and post-generation verbatim quote verification.

---

## Project Structure

```text
.
├── backend/
│   ├── __init__.py
│   ├── config.py          # Environment & .env configuration
│   ├── ingestion.py       # PyMuPDF parsing, ~500-token overlap chunking, local embeddings, FAISS store
│   ├── main.py            # FastAPI endpoints (/api/health, /api/documents, /api/upload, /api/query) + UI serving
│   ├── rag.py             # Strict grounding prompt, similarity thresholding, evidence extraction & LLM verification
│   └── schemas.py         # Pydantic request/response models
├── frontend/
│   ├── index.html         # "Policy Q and A" UI with document upload, Q&A history, and expandable source panel
│   ├── styles.css         # Responsive enterprise styling
│   └── app.js             # API integration, loading/error states, and interactive Q&A cards
├── data/
│   ├── generate_samples.py # Downloads/generates the 3 sample PDFs into data/sample_docs/
│   ├── sample_docs/
│   │   ├── employee-handbook.pdf
│   │   ├── apache-2.0-license.pdf
│   │   └── public-privacy-policy.pdf
│   └── uploads/           # Runtime uploaded PDFs (ignored by git)
├── eval/
│   ├── questions.json     # 15 evaluation queries (10 answerable + 5 out-of-scope/unanswerable)
│   ├── evaluate.py        # Evaluation runner computing hallucination, refusal, and citation metrics
│   └── results.json       # Latest verified evaluation output
├── tests/
│   └── test_api.py        # FastAPI integration tests
├── .env.example
├── .gitignore
├── Dockerfile
├── railway.json
├── render.yaml
├── vercel.json
└── requirements.txt
```

---

## Quickstart (Local Testing)

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. (Optional) Configure environment variables

```bash
cp .env.example .env
```
No API key is required for local embeddings or extractive-grounded Q&A. To use an OpenAI-compatible LLM, set `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` inside `.env`.

### 3. Generate / refresh sample PDFs (already included in `data/sample_docs/`)

```bash
python data/generate_samples.py
```
This script fetches the official Apache-2.0 text from `https://www.apache.org/licenses/LICENSE-2.0.txt` (with an offline fallback) and builds:
- `data/sample_docs/employee-handbook.pdf` (3 pages)
- `data/sample_docs/apache-2.0-license.pdf` (4 pages)
- `data/sample_docs/public-privacy-policy.pdf` (2 pages)

### 4. Start the application

```bash
python -m backend.main
```
Or directly with Uvicorn:
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** in your browser (interactive OpenAPI docs are at **http://localhost:8000/docs**).

### 5. Run integration tests and the 15-question evaluation

```bash
python tests/test_api.py
python eval/evaluate.py
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns readiness status, active embedding model, LLM mode, and indexed document count. |
| `GET` | `/api/documents` | Lists all pre-loaded sample PDFs and uploaded PDFs with `page_count` and `chunk_count`. |
| `POST` | `/api/upload` | Accepts a multipart `file` (`.pdf`), parses pages, chunks (~500 tokens), embeds locally, and indexes in FAISS. |
| `POST` | `/api/query` | Accepts `{ "question": "...", "doc_id": "..." }` and returns `{ answer, found, page_number, quoted_passage, source_document, explanation }`. |

Example `POST /api/query` response when unanswerable:
```json
{
  "question": "What is the CEO salary?",
  "answer": "Not found in document",
  "found": false,
  "page_number": null,
  "quoted_passage": null,
  "source_document": null,
  "explanation": "No passage matched closely enough (top similarity 0.55 < threshold 0.56), so the system declined instead of guessing."
}
```

---

## Evaluation Results (`eval/results.json`)

Evaluated across **15 questions** (10 answerable + 5 out-of-scope/unanswerable) spanning `employee-handbook.pdf`, `apache-2.0-license.pdf`, and `public-privacy-policy.pdf` using `BAAI/bge-small-en-v1.5` (`extractive-grounded` mode, `SIMILARITY_THRESHOLD=0.56`, `TOP_K=6`):

| Metric | Result |
| :--- | :--- |
| **Answerable Accuracy** | **10 / 10 (100.0%)** |
| **Refusal Accuracy (Unanswerable / Out-of-Scope)** | **5 / 5 (100.0%)** |
| **Hallucination Rate** | **0 / 15 (0.0%)** |
| **Citation & Page Number Presence Rate** | **10 / 10 (100.0%)** |

Per-question breakdown:
- **Q01–Q04 (`employee-handbook.pdf`)**: New-hire leave accrual (p.2), 90-day onboarding period (p.1), $750 home office stipend (p.1), 16 weeks parental leave (p.2) — **4/4 PASS**
- **Q05–Q07 (`apache-2.0-license.pdf`)**: Modified file redistribution notices (p.2), Section 3 patent litigation termination (p.2), Section 7 warranty disclaimer (p.3) — **3/3 PASS**
- **Q08–Q10 (`public-privacy-policy.pdf`)**: 30-day workspace purge (p.1), 72-hour breach notification (p.2), TLS 1.3 & AES-256 encryption (p.2) — **3/3 PASS**
- **Q11–Q15 (Out-of-scope)**: CEO salary, Peloton/gym subsidy, Apache-2.0 Euro commercial fee, smartwatch iris scanning, 2025 annual revenue — **5/5 strictly declined with `"Not found in document"`**

---

## Pushing to GitHub

```bash
git init
git add .
git commit -m "Build citation-grounded Policy and Contract Q&A RAG system"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

---

## Deployment Guide

### Option 1: Single-Container Deploy on Render (Recommended)
The FastAPI backend serves both `/api/*` and the static `frontend/` UI from a single container using `Dockerfile` and `render.yaml`.

1. Push this repository to GitHub.
2. Log in to [Render](https://render.com) and click **New + -> Blueprint** (or **New Web Service**).
3. Connect your GitHub repository; Render detects `render.yaml` and `Dockerfile` automatically.
4. Click **Apply** to build and deploy. The `Dockerfile` pre-caches `BAAI/bge-small-en-v1.5` during the image build so startup is fast and self-contained.
5. (Optional) Add `LLM_API_KEY` in the Render dashboard under **Environment** if you want `llm-grounded` synthesis instead of `extractive-grounded` mode.
6. Verify live health at `https://<your-app>.onrender.com/api/health`.

### Option 2: Single-Container Deploy on Railway
1. Install the Railway CLI (`npm i -g @railway/cli`) or connect your GitHub repo at [railway.app](https://railway.app).
2. Railway reads `railway.json` and builds using `Dockerfile`, exposing `$PORT` automatically.
3. Run via CLI:
   ```bash
   railway login
   railway init
   railway up
   ```

### Option 3: Split Frontend (Vercel) + Backend (Render/Railway)
1. Deploy the backend first on Render or Railway and note its URL (e.g., `https://policy-qa-api.onrender.com`).
2. Update the rewrite destination in `vercel.json` from `https://YOUR_BACKEND_HOST.onrender.com/api/$1` to your live backend URL.
3. Deploy the `frontend/` directory to Vercel:
   ```bash
   npm i -g vercel
   vercel --prod
   ```
   All `/api/*` requests from the Vercel frontend proxy cleanly to your hosted FastAPI backend.
