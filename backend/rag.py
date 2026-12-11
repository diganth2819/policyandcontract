"""Citation-grounded retrieval and answer generation with strict anti-hallucination rules."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import requests

from backend.config import settings
from backend.ingestion import DocumentStore
from backend.schemas import QueryResponse, RetrievedChunkInfo

NOT_FOUND_ANSWER = "Not found in document"

STRICT_SYSTEM_PROMPT = """You are a strict, citation-grounded Policy and Contract Q&A assistant.

MANDATORY GROUNDING RULES:
1. Answer ONLY using the numbered context passages provided below.
2. NEVER use outside knowledge, industry assumptions, or guesswork.
3. If the provided passages do not contain explicit, sufficient evidence to answer the question, you MUST decline by returning exact answer "Not found in document" and found=false.
4. Every grounded answer MUST include:
   - "found": true
   - "answer": a concise, factual answer supported strictly by the retrieved passages
   - "page_number": the exact integer page_number from the cited passage
   - "source_document": the exact source_document filename from the cited passage
   - "quoted_passage": an exact verbatim excerpt copied directly from the cited passage that proves the answer
   - "explanation": brief note of which section/passage supports the answer
5. When evidence is missing or insufficient, return ONLY:
   - "found": false
   - "answer": "Not found in document"
   - "page_number": null
   - "source_document": null
   - "quoted_passage": null
   - "explanation": brief explanation of why the retrieved passages do not answer the question

Respond strictly as a valid JSON object matching the schema above."""

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do",
    "does", "for", "from", "get", "had", "has", "have", "how", "i", "if", "in",
    "into", "is", "it", "its", "many", "may", "me", "more", "much", "must", "my",
    "of", "on", "or", "our", "per", "please", "should", "so", "than", "that",
    "the", "their", "them", "there", "these", "they", "this", "to", "under", "us",
    "was", "we", "were", "what", "when", "where", "which", "who", "whom", "whose",
    "why", "will", "with", "would", "you", "your",
    # Generic document nouns that do not prove specific topic coverage
    "policy", "policies", "document", "documents", "handbook", "license", "contract",
    "privacy", "section", "company", "organization", "stated", "according", "say",
    "says", "mentioned", "tell", "explain", "describe", "offer", "provide", "support",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\s+(?=\([a-z]\)\s+)")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class _SentenceCandidate:
    chunk: RetrievedChunkInfo
    sentence: str
    window_passage: str
    sent_score: float
    lexical_overlap: float
    combined_score: float


def _content_tokens(text: str, extra_ignore: set[str] | None = None) -> set[str]:
    tokens = set(_TOKEN_RE.findall(text.lower()))
    ignored = _STOPWORDS | (extra_ignore or set())
    return {t for t in tokens if len(t) > 1 and t not in ignored}


def _token_match_weight(token: str, candidate_tokens: set[str]) -> float:
    """Return 1.0 for exact token match, 0.75 for morphological prefix match, else 0.0."""
    if token in candidate_tokens:
        return 1.0
    if len(token) >= 5:
        prefix = token[:5]
        if any(ct.startswith(prefix) for ct in candidate_tokens):
            return 0.75
    return 0.0


def _normalize_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _split_chunk_sentences(chunk_text: str) -> list[str]:
    raw = _SENTENCE_SPLIT_RE.split(chunk_text.strip())
    sentences = [s.strip() for s in raw if len(s.strip()) >= 12]
    return sentences if sentences else [chunk_text.strip()]


def _not_found_response(
    question: str,
    explanation: str,
    mode: str,
    top_score: float,
    retrieved_chunks: list[RetrievedChunkInfo],
) -> QueryResponse:
    return QueryResponse(
        question=question,
        answer=NOT_FOUND_ANSWER,
        found=False,
        page_number=None,
        quoted_passage=None,
        source_document=None,
        explanation=explanation,
        mode=mode,
        top_score=round(top_score, 4),
        retrieved_chunks=retrieved_chunks,
    )


class PolicyRAGService:
    """Orchestrates dense retrieval, similarity thresholding, and grounded answering."""

    def __init__(self, store: DocumentStore) -> None:
        self.store = store

    @property
    def current_mode(self) -> str:
        return "llm-grounded" if settings.llm_api_key else "extractive-grounded"

    def _document_identity_tokens(self, chunks: list[RetrievedChunkInfo]) -> set[str]:
        """Extract document title/filename tokens so entity-name matches don't pass as answers."""
        identity: set[str] = set()
        target_names = {ch.source_document for ch in chunks}
        for doc in self.store.list_documents():
            if doc.filename not in target_names:
                continue
            identity.update(_TOKEN_RE.findall(Path(doc.filename).stem.lower()))
            indexed = self.store.get_document(doc.doc_id)
            # Only extract leading title/org banner tokens from substantial multi-sentence docs
            if indexed and indexed.chunks and doc.token_count > 120:
                first_chunk_text = indexed.chunks[0].text
                title_part = re.split(r"[:.(]", first_chunk_text[:90], maxsplit=1)[0]
                title_words = _TOKEN_RE.findall(title_part.lower())
                identity.update(title_words[:8])
        # Never ignore numeric values or section numbers
        return {t for t in identity if not t.isdigit()}

    def answer_question(
        self,
        question: str,
        doc_id: str | None = None,
        top_k: int | None = None,
    ) -> QueryResponse:
        clean_q = question.strip()
        if not clean_q:
            raise ValueError("Question must not be empty.")

        chunks = self.store.search(query=clean_q, doc_id=doc_id, top_k=top_k)
        if not chunks:
            return _not_found_response(
                question=clean_q,
                explanation="No indexed document chunks were available to search.",
                mode=self.current_mode,
                top_score=0.0,
                retrieved_chunks=[],
            )

        top_score = chunks[0].score
        if top_score < settings.similarity_threshold:
            return _not_found_response(
                question=clean_q,
                explanation=(
                    f"No passage matched closely enough (top similarity {top_score:.2f} "
                    f"< threshold {settings.similarity_threshold:.2f}), so the system declined instead of guessing."
                ),
                mode=self.current_mode,
                top_score=top_score,
                retrieved_chunks=chunks,
            )

        if settings.llm_api_key:
            llm_resp = self._answer_with_llm(clean_q, chunks, top_score)
            if llm_resp is not None:
                return llm_resp

        return self._answer_extractive(clean_q, chunks, top_score)

    def _select_best_sentence_evidence(
        self,
        question: str,
        chunks: list[RetrievedChunkInfo],
    ) -> tuple[list[_SentenceCandidate], set[str]]:
        """Rank individual sentences inside top chunks by semantic + specific-term evidence."""
        q_vec = self.store.embedder.encode_query(question)[0]
        doc_identity = self._document_identity_tokens(chunks)
        q_specific = _content_tokens(question, extra_ignore=doc_identity)

        raw_entries: list[tuple[RetrievedChunkInfo, str, str]] = []
        for chunk in chunks:
            if chunk.score < settings.similarity_threshold - 0.08:
                continue
            sents = _split_chunk_sentences(chunk.text)
            for idx, sent in enumerate(sents):
                window = sent
                if idx + 1 < len(sents) and len(sent) < 220:
                    window = f"{sent} {sents[idx + 1]}"
                raw_entries.append((chunk, sent, window))

        if not raw_entries:
            return [], q_specific

        sent_vecs = self.store.embedder.encode_passages([e[1] for e in raw_entries])
        scores = np.dot(sent_vecs, q_vec)

        candidates: list[_SentenceCandidate] = []
        for (chunk, sent, window), s_score in zip(raw_entries, scores):
            s_float = float(s_score)
            passage_tokens = _content_tokens(window)
            if q_specific:
                matched = sum(_token_match_weight(qt, passage_tokens) for qt in q_specific)
                overlap = matched / len(q_specific)
            else:
                overlap = 0.0

            # Favor sentences that both match semantically and ground specific query terms
            combined = 0.55 * s_float + 0.10 * chunk.score + 0.35 * overlap
            candidates.append(
                _SentenceCandidate(
                    chunk=chunk,
                    sentence=sent,
                    window_passage=window,
                    sent_score=s_float,
                    lexical_overlap=overlap,
                    combined_score=combined,
                )
            )

        candidates.sort(key=lambda c: c.combined_score, reverse=True)
        return candidates, q_specific

    def _answer_extractive(
        self,
        question: str,
        chunks: list[RetrievedChunkInfo],
        top_score: float,
    ) -> QueryResponse:
        """Deterministic, zero-hallucination extractive mode when no LLM API key is set."""
        candidates, q_specific = self._select_best_sentence_evidence(question, chunks)
        if not candidates:
            return _not_found_response(
                question=question,
                explanation="Retrieved chunks did not contain verifiable supporting sentences.",
                mode="extractive-grounded",
                top_score=top_score,
                retrieved_chunks=chunks,
            )

        best = candidates[0]

        if best.sent_score < settings.sentence_evidence_threshold:
            return _not_found_response(
                question=question,
                explanation=(
                    f"No specific sentence provided strong enough evidence "
                    f"(sentence similarity {best.sent_score:.2f} < {settings.sentence_evidence_threshold:.2f}), "
                    "so the system declined instead of guessing."
                ),
                mode="extractive-grounded",
                top_score=top_score,
                retrieved_chunks=chunks,
            )

        # Decline topically adjacent out-of-scope queries where specific predicate terms
        # (excluding document/company names) are absent from the best candidate passage.
        if q_specific and best.lexical_overlap < 0.18 and best.sent_score < 0.80:
            return _not_found_response(
                question=question,
                explanation=(
                    "Retrieved passages discuss the general document topic, but none contain "
                    "evidence for the specific facts requested, so the system declined instead of guessing."
                ),
                mode="extractive-grounded",
                top_score=top_score,
                retrieved_chunks=chunks,
            )

        quoted = best.window_passage
        if quoted not in best.chunk.text:
            quoted = best.sentence if best.sentence in best.chunk.text else best.chunk.text[:450]

        answer_text = (
            f"According to {best.chunk.source_document} (page {best.chunk.page_number}): "
            f"{quoted}"
        )

        return QueryResponse(
            question=question,
            answer=answer_text,
            found=True,
            page_number=best.chunk.page_number,
            quoted_passage=quoted,
            source_document=best.chunk.source_document,
            explanation=(
                f"Grounded directly in {best.chunk.source_document}, page {best.chunk.page_number} "
                f"(chunk score {best.chunk.score:.2f}, sentence score {best.sent_score:.2f})."
            ),
            mode="extractive-grounded",
            top_score=round(top_score, 4),
            retrieved_chunks=chunks,
        )

    def _answer_with_llm(
        self,
        question: str,
        chunks: list[RetrievedChunkInfo],
        top_score: float,
    ) -> QueryResponse | None:
        """Call configured OpenAI-compatible LLM with strict grounding prompt & quote verification."""
        context_blocks = []
        for idx, ch in enumerate(chunks, start=1):
            context_blocks.append(
                f"[Passage {idx} | source_document={ch.source_document} | "
                f"page_number={ch.page_number} | similarity={ch.score:.3f}]\n{ch.text}"
            )
        user_prompt = (
            "RETRIEVED CONTEXT PASSAGES:\n"
            + "\n\n".join(context_blocks)
            + f"\n\nUSER QUESTION: {question}\n\n"
            "Return strict JSON with keys: found, answer, page_number, source_document, quoted_passage, explanation."
        )

        headers = {
            "Authorization": f"Bearer {settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": settings.llm_model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": STRICT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }

        try:
            resp = requests.post(
                f"{settings.llm_base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=settings.llm_timeout_seconds,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except Exception:
            return None

        found = bool(parsed.get("found", False))
        answer = str(parsed.get("answer", NOT_FOUND_ANSWER)).strip()
        if not found or answer.lower() == NOT_FOUND_ANSWER.lower():
            return _not_found_response(
                question=question,
                explanation=str(
                    parsed.get(
                        "explanation",
                        "Retrieved passages did not contain sufficient evidence to answer.",
                    )
                ),
                mode="llm-grounded",
                top_score=top_score,
                retrieved_chunks=chunks,
            )

        quoted = str(parsed.get("quoted_passage") or "").strip()
        matched_chunk = self._verify_quote_against_chunks(quoted, chunks)
        if matched_chunk is None:
            return _not_found_response(
                question=question,
                explanation=(
                    "Generated response failed verbatim citation verification against retrieved chunks, "
                    "so the system declined instead of risking a hallucinated citation."
                ),
                mode="llm-grounded",
                top_score=top_score,
                retrieved_chunks=chunks,
            )

        return QueryResponse(
            question=question,
            answer=answer,
            found=True,
            page_number=matched_chunk.page_number,
            quoted_passage=quoted,
            source_document=matched_chunk.source_document,
            explanation=str(
                parsed.get(
                    "explanation",
                    f"Verified against {matched_chunk.source_document}, page {matched_chunk.page_number}.",
                )
            ),
            mode="llm-grounded",
            top_score=round(top_score, 4),
            retrieved_chunks=chunks,
        )

    @staticmethod
    def _verify_quote_against_chunks(
        quote: str,
        chunks: list[RetrievedChunkInfo],
    ) -> RetrievedChunkInfo | None:
        if len(quote) < 10:
            return None
        norm_quote = _normalize_ws(quote).lower()
        for ch in chunks:
            if norm_quote in _normalize_ws(ch.text).lower():
                return ch
        return None
