"""PDF ingestion, ~500-token overlap chunking, local embedding, and FAISS indexing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from threading import Lock
from typing import Literal

import faiss
import numpy as np
import pymupdf
from sentence_transformers import SentenceTransformer

from backend.config import SAMPLE_DOCS_DIR, UPLOADS_DIR, settings
from backend.schemas import DocumentInfo, RetrievedChunkInfo


@dataclass
class TextChunk:
    """A single indexed text chunk tied to a source document and exact page number."""

    chunk_id: str
    doc_id: str
    source_document: str
    page_number: int
    text: str
    token_count: int


@dataclass
class IndexedDocument:
    """An ingested PDF document along with its FAISS vector index and chunk store."""

    info: DocumentInfo
    chunks: list[TextChunk]
    index: faiss.IndexFlatIP


_WHITESPACE_RE = re.compile(r"\s+")
_FOOTER_PAGE_RE = re.compile(r"^Page\s+\d+\s+of\s+\d+$", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def _slugify_doc_id(filename: str, prefix: str = "") -> str:
    stem = Path(filename).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-") or "document"
    return f"{prefix}{slug}" if prefix else slug


def _clean_page_blocks(page: pymupdf.Page) -> str:
    """Extract readable blocks from a PDF page while dropping running page footers."""
    blocks = page.get_text("blocks")
    cleaned_blocks: list[str] = []
    page_height = float(page.rect.height)

    for block in sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1))):
        if len(block) < 5 or block[6] != 0:  # skip non-text blocks
            continue
        x0, y0, x1, y1, raw_text = block[:5]
        text = _WHITESPACE_RE.sub(" ", raw_text).strip()
        if not text:
            continue
        # Skip repetitive header/footer lines at extreme top/bottom margins
        if y0 < 44 and "|" in text and len(text) < 120:
            continue
        if y1 > page_height - 52 and _FOOTER_PAGE_RE.match(text):
            continue
        cleaned_blocks.append(text)

    return "\n\n".join(cleaned_blocks).strip()


def _split_into_units(text: str) -> list[str]:
    """Split page text into paragraph/sentence units for clean boundary-aware chunking."""
    units: list[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        sentences = _SENTENCE_SPLIT_RE.split(para)
        for sent in sentences:
            sent = sent.strip()
            if sent:
                units.append(sent)
    return units


def _count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def chunk_page_text(
    text: str,
    tokenizer,
    max_tokens: int = 500,
    overlap_tokens: int = 80,
) -> list[tuple[str, int]]:
    """Chunk a single page's text into ~max_tokens chunks with overlap_tokens overlap.

    Keeping chunks scoped within a single page ensures every chunk has an exact,
    unambiguous 1-indexed page_number for citation grounding.
    """
    units = _split_into_units(text)
    if not units:
        return []

    unit_tokens = [_count_tokens(tokenizer, u) for u in units]
    chunks: list[tuple[str, int]] = []

    idx = 0
    n = len(units)
    while idx < n:
        current_units: list[str] = []
        current_tok = 0

        # If a single unit exceeds max_tokens, fall back to token slicing for that unit
        if unit_tokens[idx] > max_tokens:
            ids = tokenizer.encode(units[idx], add_special_tokens=False)
            step = max(1, max_tokens - overlap_tokens)
            for start in range(0, len(ids), step):
                sub_ids = ids[start : start + max_tokens]
                sub_text = tokenizer.decode(sub_ids, skip_special_tokens=True).strip()
                if sub_text:
                    chunks.append((sub_text, len(sub_ids)))
                if start + max_tokens >= len(ids):
                    break
            idx += 1
            continue

        start_idx = idx
        while idx < n and (current_tok + unit_tokens[idx] <= max_tokens or not current_units):
            current_units.append(units[idx])
            current_tok += unit_tokens[idx]
            idx += 1

        chunk_text = " ".join(current_units).strip()
        chunks.append((chunk_text, _count_tokens(tokenizer, chunk_text)))

        if idx >= n:
            break

        # Rewind backwards to include ~overlap_tokens of trailing context
        overlap_acc = 0
        rewind = idx
        while rewind > start_idx + 1 and overlap_acc < overlap_tokens:
            rewind -= 1
            overlap_acc += unit_tokens[rewind]
        idx = rewind if rewind > start_idx else idx

    return chunks


class EmbeddingEngine:
    """Thread-safe wrapper around the local SentenceTransformer model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self._lock = Lock()

    def get_model(self) -> SentenceTransformer:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def tokenizer(self):
        return self.get_model().tokenizer

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype="float32")
        model = self.get_model()
        vecs = model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype="float32")

    def encode_query(self, query: str) -> np.ndarray:
        model = self.get_model()
        # BGE models perform best with the official retrieval prefix on queries
        formatted = (
            f"Represent this sentence for searching relevant passages: {query}"
            if "bge" in self.model_name.lower()
            else query
        )
        vec = model.encode(
            [formatted],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vec, dtype="float32")


class DocumentStore:
    """In-memory per-document FAISS store managing sample and uploaded PDFs."""

    def __init__(self, embedder: EmbeddingEngine | None = None) -> None:
        self.embedder = embedder or EmbeddingEngine(settings.embedding_model)
        self._docs: dict[str, IndexedDocument] = {}
        self._lock = Lock()

    def load_sample_documents(self, sample_dir: Path = SAMPLE_DOCS_DIR) -> list[DocumentInfo]:
        """Parse and index all PDFs in data/sample_docs/."""
        if not sample_dir.exists():
            return []
        loaded: list[DocumentInfo] = []
        for pdf_path in sorted(sample_dir.glob("*.pdf")):
            info = self.index_pdf_path(pdf_path, source_type="sample")
            loaded.append(info)
        return loaded

    def index_pdf_path(
        self,
        pdf_path: Path,
        source_type: Literal["sample", "uploaded"] = "sample",
    ) -> DocumentInfo:
        pdf_bytes = pdf_path.read_bytes()
        return self.index_pdf_bytes(
            filename=pdf_path.name,
            pdf_bytes=pdf_bytes,
            source_type=source_type,
        )

    def index_pdf_bytes(
        self,
        filename: str,
        pdf_bytes: bytes,
        source_type: Literal["sample", "uploaded"] = "uploaded",
    ) -> DocumentInfo:
        """Parse PDF bytes, preserve page numbers, chunk, embed locally, and index in FAISS."""
        safe_name = Path(filename).name
        if not safe_name.lower().endswith(".pdf"):
            raise ValueError("Only PDF files (.pdf) are supported.")

        if source_type == "uploaded":
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            (UPLOADS_DIR / safe_name).write_bytes(pdf_bytes)

        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        try:
            page_count = len(doc)
            if page_count == 0:
                raise ValueError("The uploaded PDF contains 0 pages.")

            base_id = _slugify_doc_id(safe_name)
            doc_id = base_id
            if source_type == "uploaded" and doc_id in self._docs:
                # Replace or disambiguate if uploading a file with the same name as a sample
                if self._docs[doc_id].info.source_type == "sample":
                    doc_id = f"upload-{base_id}"

            tokenizer = self.embedder.tokenizer
            chunks: list[TextChunk] = []
            total_tokens = 0

            for page_idx in range(page_count):
                page_number = page_idx + 1
                page_text = _clean_page_blocks(doc[page_idx])
                if not page_text:
                    continue
                page_chunks = chunk_page_text(
                    page_text,
                    tokenizer=tokenizer,
                    max_tokens=settings.chunk_size_tokens,
                    overlap_tokens=settings.chunk_overlap_tokens,
                )
                for chunk_idx, (chunk_text, tok_count) in enumerate(page_chunks):
                    chunk_id = f"{doc_id}-p{page_number}-c{chunk_idx + 1}"
                    chunks.append(
                        TextChunk(
                            chunk_id=chunk_id,
                            doc_id=doc_id,
                            source_document=safe_name,
                            page_number=page_number,
                            text=chunk_text,
                            token_count=tok_count,
                        )
                    )
                    total_tokens += tok_count
        finally:
            doc.close()

        if not chunks:
            raise ValueError(
                "No extractable text found in the PDF. Scanned image-only PDFs without OCR are not supported."
            )

        embeddings = self.embedder.encode_passages([c.text for c in chunks])
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        info = DocumentInfo(
            doc_id=doc_id,
            filename=safe_name,
            source_type=source_type,
            status="indexed",
            page_count=page_count,
            chunk_count=len(chunks),
            token_count=total_tokens,
            indexed_at=datetime.now(timezone.utc).isoformat(),
        )

        with self._lock:
            self._docs[doc_id] = IndexedDocument(info=info, chunks=chunks, index=index)

        return info

    def list_documents(self) -> list[DocumentInfo]:
        with self._lock:
            # Show uploaded docs first (most recent) or samples in stable order
            docs = [item.info for item in self._docs.values()]
        docs.sort(key=lambda d: (0 if d.source_type == "sample" else 1, d.filename.lower()))
        return docs

    def get_document(self, doc_id: str) -> IndexedDocument | None:
        with self._lock:
            return self._docs.get(doc_id)

    def resolve_doc_id(self, doc_id: str | None) -> str | None:
        """Resolve a doc_id or filename to a stored doc_id; None means search across all docs."""
        if not doc_id or doc_id == "all":
            return None
        with self._lock:
            if doc_id in self._docs:
                return doc_id
            for key, item in self._docs.items():
                if item.info.filename.lower() == doc_id.lower():
                    return key
        raise KeyError(f"Document '{doc_id}' not found.")

    def search(
        self,
        query: str,
        doc_id: str | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunkInfo]:
        """Search FAISS index(es) and return top-k chunks sorted by cosine similarity."""
        k = top_k or settings.top_k
        resolved_id = self.resolve_doc_id(doc_id)

        with self._lock:
            targets = (
                [self._docs[resolved_id]]
                if resolved_id is not None
                else list(self._docs.values())
            )

        if not targets:
            return []

        query_vec = self.embedder.encode_query(query)
        candidates: list[RetrievedChunkInfo] = []

        for item in targets:
            search_k = min(k, len(item.chunks))
            if search_k <= 0:
                continue
            scores, indices = item.index.search(query_vec, search_k)
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(item.chunks):
                    continue
                chunk = item.chunks[idx]
                candidates.append(
                    RetrievedChunkInfo(
                        chunk_id=chunk.chunk_id,
                        page_number=chunk.page_number,
                        score=round(float(score), 4),
                        text=chunk.text,
                        source_document=chunk.source_document,
                    )
                )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:k]
