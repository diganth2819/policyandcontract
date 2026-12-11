"""FastAPI entrypoint for the Policy and Contract Q&A RAG application."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from backend.config import FRONTEND_DIR, SAMPLE_DOCS_DIR, settings
from backend.ingestion import DocumentStore
from backend.rag import PolicyRAGService
from backend.schemas import (
    DocumentListResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    UploadResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("policy-qa")

store = DocumentStore()
rag_service = PolicyRAGService(store)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Pre-load local embedding model and index sample PDFs on server startup."""
    logger.info("Loading local embedding model: %s ...", settings.embedding_model)
    loaded = store.load_sample_documents(SAMPLE_DOCS_DIR)
    logger.info("Indexed %d sample document(s).", len(loaded))
    for doc in loaded:
        logger.info(
            "  - %s | %d pages | %d chunks | status=%s",
            doc.filename,
            doc.page_count,
            doc.chunk_count,
            doc.status,
        )
    logger.info(
        "Server ready! Open http://localhost:%d in your browser (LLM mode: %s).",
        settings.port,
        rag_service.current_mode,
    )
    yield


app = FastAPI(
    title="Policy and Contract Q&A",
    description="Citation-grounded RAG system using local embeddings (FAISS + BGE/MiniLM) with strict anti-hallucination rules.",
    version="1.0.0",
    lifespan=lifespan,
)

origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        embedding_model=settings.embedding_model,
        llm_mode=rag_service.current_mode,
        indexed_documents=len(store.list_documents()),
    )


@app.get("/api/documents", response_model=DocumentListResponse)
def list_documents() -> DocumentListResponse:
    return DocumentListResponse(documents=store.list_documents())


@app.post("/api/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF exceeds maximum 25 MB limit.")

    try:
        info = store.index_pdf_bytes(
            filename=file.filename,
            pdf_bytes=raw_bytes,
            source_type="uploaded",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to parse and index uploaded PDF: %s", file.filename)
        raise HTTPException(status_code=500, detail=f"PDF indexing failed: {exc}") from exc

    return UploadResponse(
        document=info,
        message=f"{info.filename} indexed and ready ({info.page_count} pages, {info.chunk_count} chunks).",
    )


@app.post("/api/query", response_model=QueryResponse)
def query_document(payload: QueryRequest) -> QueryResponse:
    try:
        return rag_service.answer_question(
            question=payload.question,
            doc_id=payload.doc_id,
            top_k=payload.top_k,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Serve the static frontend when present
if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(str(FRONTEND_DIR / "index.html"))

    @app.get("/{asset_name}", include_in_schema=False)
    def serve_frontend_asset(asset_name: str):
        candidate = (FRONTEND_DIR / asset_name).resolve()
        if (
            candidate.is_file()
            and candidate.parent == FRONTEND_DIR.resolve()
            and asset_name in {"styles.css", "app.js", "favicon.ico"}
        ):
            return FileResponse(str(candidate))
        raise HTTPException(status_code=404, detail="Not found")


if __name__ == "__main__":
    print("=" * 64)
    print("Policy and Contract Q&A - Local Server")
    print(f"Embedding Model : {settings.embedding_model} (local)")
    print(f"Answer Mode     : {rag_service.current_mode}")
    print(f"Local URL       : http://localhost:{settings.port}")
    print(f"API Docs (OpenAPI): http://localhost:{settings.port}/docs")
    print("=" * 64)
    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )
