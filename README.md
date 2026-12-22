# Intelligent Enterprise Knowledge Assistant

A Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **SentenceTransformers**, **ChromaDB**, and **DeepSeek** that turns internal PDF documents (policies, handbooks, SOPs) into a searchable knowledge base with grounded, source-cited answers.

---

## Why This Project

Enterprise teams often bury critical policies across long PDF documents where keyword search misses intent and generic LLMs hallucinate. This service solves both by:
- **Structuring documents cleanly** with heading- and paragraph-aware chunking before embedding.
- **Filtering out irrelevant matches** with cosine-similarity thresholding (`>= 0.30`) instead of forcing weak context into the prompt.
- **Enforcing grounded generation** with prompt-injection safeguards, explicit refusal when context is missing, and page-level source citations.

---

## Architecture

```mermaid
flowchart LR
    A["PDF Upload"] --> B["Validation & PyMuPDF Extraction"]
    B --> C["Heading-Aware Chunker"]
    C --> D["MiniLM Embeddings"]
    D --> E["ChromaDB Vector Store"]

    Q["User Question"] --> QE["Query Embedding"]
    QE --> E
    E --> F["Similarity Filter (>= 0.30)"]
    F --> G["Context Builder"]
    G --> H["DeepSeek LLM"]
    H --> R["Grounded Answer + Citations"]
```

---

## Key Engineering Highlights

- **Strict PDF Validation & Error Handling:** Enforces `.pdf` extension, bounded streaming size checks (`MAX_UPLOAD_SIZE_MB`), `%PDF-` magic-byte signature verification, and explicit HTTP error mapping for corrupted (`400`), oversized (`413`), unsupported (`415`), and encrypted (`422`) PDFs.
- **Structure-Aware Chunking:** Detects numbered section headings via regex so unrelated sections are never merged into a single chunk, while splitting oversized sections cleanly at word boundaries with overlap (`app/services/chunker.py`).
- **Idempotent Vector Indexing:** Re-uploading an updated PDF with the same filename upserts new chunks and removes stale trailing chunks in ChromaDB (`ChromaVectorStore.replace_document`).
- **Prompt-Injection Resistant Grounding:** Separates system instructions from untrusted document context, instructs the model to ignore embedded document instructions, falls back safely on empty retrieval, and returns deduplicated `(source_filename, page_number)` citations.
- **Dedicated Evaluation Harness:** Includes scripts to benchmark `Precision@K`, `Recall@K`, `MRR`, out-of-scope rejection rate, and answer grounding across answerable, unanswerable, and out-of-scope queries.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **API & Validation** | Python, FastAPI, Uvicorn, Pydantic |
| **PDF Parsing** | PyMuPDF (`pymupdf`) |
| **Embeddings** | SentenceTransformers (`all-MiniLM-L6-v2`), NumPy |
| **Vector Database** | ChromaDB (persistent local storage, cosine space) |
| **LLM Integration** | DeepSeek API (via `openai` SDK) |
| **Config & Testing** | `python-dotenv`, Pytest |

---

## API Endpoints

Interactive documentation is available at `http://127.0.0.1:8000/docs` when running locally.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service welcome message |
| `GET` | `/api/health` | Health check status |
| `POST` | `/api/documents/extract` | Upload a PDF, extract/chunk text, embed, and store in ChromaDB |
| `POST` | `/api/ask` | Ask a question and get a grounded answer with source citations |

<details>
<summary>Example <code>POST /api/ask</code> request & response</summary>

**Request**
```json
{
  "question": "How many casual leave days are available?",
  "top_k": 3
}
```

**Response**
```json
{
  "question": "How many casual leave days are available?",
  "answer": "Employees receive 12 days of casual leave annually (HR_Policy.pdf, Page 1).",
  "sources": [
    {
      "source_filename": "HR_Policy.pdf",
      "page_number": 1
    }
  ]
}
```

</details>

---

## Quick Start

### 1. Clone & Install

```powershell
python -m venv myenv
myenv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment

Create `.env.local` from `.env.example`:

```env
APP_NAME=Intelligent Enterprise Knowledge Assistant
DEBUG=true
MAX_UPLOAD_SIZE_MB=10
DEEPSEEK_API_KEY=your_actual_deepseek_api_key
DEEPSEEK_MODEL=deepseek-flash
```

### 3. Start the Server

```powershell
uvicorn app.main:app --reload
```

---

## Testing & Evaluation

Run the unit and integration test suite:

```powershell
pytest tests/ -v
```

Run the retrieval and grounding evaluation scripts (with evaluation PDFs in `data/uploads/`):

```powershell
python index_evaluation_documents.py
python evaluate_retrieval_metrics.py
python evaluate_answer_grounding.py
```

---

## Current Scope & Future Improvements

- **Current Scope:** Text-based PDFs, semantic vector retrieval, FastAPI REST backend with Swagger docs, and unit/evaluation suites.
- **Planned Improvements:**
  - OCR support for scanned image-based PDFs
  - Hybrid retrieval combining BM25 keyword search with semantic search via Reciprocal Rank Fusion
  - Document management endpoints (`GET /api/documents`, `DELETE /api/documents/{filename}`)
  - Streaming responses and a web chat UI
