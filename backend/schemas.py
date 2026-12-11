"""Pydantic request and response schemas for the Policy and Contract Q&A API."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    """Metadata and indexing status for an ingested PDF document."""

    doc_id: str
    filename: str
    source_type: Literal["sample", "uploaded"]
    status: Literal["indexed"] = "indexed"
    page_count: int
    chunk_count: int
    token_count: int
    indexed_at: str


class DocumentListResponse(BaseModel):
    """Response payload listing all available indexed documents."""

    documents: list[DocumentInfo]


class UploadResponse(BaseModel):
    """Response payload returned after uploading and indexing a PDF."""

    document: DocumentInfo
    message: str


class QueryRequest(BaseModel):
    """User question request scoped to an optional document ID."""

    question: str = Field(..., min_length=1, max_length=1000)
    doc_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=10)


class RetrievedChunkInfo(BaseModel):
    """Single retrieved passage with page citation and cosine similarity score."""

    chunk_id: str
    page_number: int
    score: float
    text: str
    source_document: str


class QueryResponse(BaseModel):
    """Citation-grounded answer response adhering to strict anti-hallucination schema."""

    question: str
    answer: str
    found: bool
    page_number: int | None = None
    quoted_passage: str | None = None
    source_document: str | None = None
    explanation: str | None = None
    mode: str
    top_score: float
    retrieved_chunks: list[RetrievedChunkInfo] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Service readiness payload."""

    status: str
    embedding_model: str
    llm_mode: str
    indexed_documents: int
