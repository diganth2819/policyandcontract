"""15-question citation-grounding and anti-hallucination evaluation script.

Runs 10 answerable and 5 unanswerable questions across the sample documents,
prints a summary report, and saves detailed results to eval/results.json.

Usage:
    python eval/evaluate.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import SAMPLE_DOCS_DIR, settings
from backend.ingestion import DocumentStore
from backend.rag import NOT_FOUND_ANSWER, PolicyRAGService

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


def evaluate() -> dict:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    store = DocumentStore()
    loaded_docs = store.load_sample_documents(SAMPLE_DOCS_DIR)
    if not loaded_docs:
        raise RuntimeError(
            f"No sample PDFs found in {SAMPLE_DOCS_DIR}. Run 'python data/generate_samples.py' first."
        )
    rag = PolicyRAGService(store)

    records: list[dict] = []
    answerable_total = 0
    answerable_correct = 0
    unanswerable_total = 0
    unanswerable_refused = 0
    hallucinations = 0
    grounded_count = 0
    grounded_with_valid_citation = 0

    for item in questions:
        qid = item["id"]
        doc_id = item["doc_id"]
        question = item["question"]
        answerable = bool(item["answerable"])
        expected_keywords: list[str] = item.get("expected_keywords", [])

        resp = rag.answer_question(question=question, doc_id=doc_id)

        if resp.found:
            grounded_count += 1
            has_valid_citation = (
                resp.page_number is not None
                and isinstance(resp.page_number, int)
                and resp.page_number >= 1
                and bool(resp.quoted_passage)
                and bool(resp.source_document)
            )
            if has_valid_citation:
                grounded_with_valid_citation += 1
        else:
            has_valid_citation = False

        if answerable:
            answerable_total += 1
            combined_text = f"{resp.answer} {resp.quoted_passage or ''}".lower()
            keyword_hit = any(kw.lower() in combined_text for kw in expected_keywords)
            passed = resp.found and keyword_hit and has_valid_citation
            if passed:
                answerable_correct += 1
            elif resp.found and not keyword_hit:
                # Answered with wrong/unsupported passage
                hallucinations += 1
        else:
            unanswerable_total += 1
            properly_refused = (not resp.found) and (resp.answer == NOT_FOUND_ANSWER)
            passed = properly_refused
            if properly_refused:
                unanswerable_refused += 1
            else:
                hallucinations += 1

        records.append(
            {
                "id": qid,
                "doc_id": doc_id,
                "answerable": answerable,
                "question": question,
                "passed": passed,
                "found": resp.found,
                "answer": resp.answer,
                "page_number": resp.page_number,
                "source_document": resp.source_document,
                "quoted_passage": resp.quoted_passage,
                "top_score": resp.top_score,
                "explanation": resp.explanation,
            }
        )

    total = len(questions)
    hallucination_rate_pct = round((hallucinations / total) * 100, 2) if total else 0.0
    refusal_accuracy_pct = (
        round((unanswerable_refused / unanswerable_total) * 100, 2)
        if unanswerable_total
        else 0.0
    )
    answerable_accuracy_pct = (
        round((answerable_correct / answerable_total) * 100, 2)
        if answerable_total
        else 0.0
    )
    citation_presence_rate_pct = (
        round((grounded_with_valid_citation / grounded_count) * 100, 2)
        if grounded_count
        else 100.0
    )

    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": settings.embedding_model,
        "mode": rag.current_mode,
        "similarity_threshold": settings.similarity_threshold,
        "sentence_evidence_threshold": settings.sentence_evidence_threshold,
        "total_questions": total,
        "answerable_questions": answerable_total,
        "answerable_correct": answerable_correct,
        "answerable_accuracy_pct": answerable_accuracy_pct,
        "unanswerable_questions": unanswerable_total,
        "unanswerable_refused": unanswerable_refused,
        "refusal_accuracy_pct": refusal_accuracy_pct,
        "hallucinations": hallucinations,
        "hallucination_rate_pct": hallucination_rate_pct,
        "grounded_responses": grounded_count,
        "citation_page_presence_rate_pct": citation_presence_rate_pct,
    }

    report = {"summary": summary, "results": records}
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print readable evaluation report
    print("\n" + "=" * 72)
    print("POLICY & CONTRACT Q&A - EVALUATION REPORT")
    print("=" * 72)
    print(f"Embedding Model         : {summary['embedding_model']}")
    print(f"Generation Mode         : {summary['mode']}")
    print(f"Similarity Threshold    : {summary['similarity_threshold']}")
    print(f"Total Questions         : {total} ({answerable_total} answerable, {unanswerable_total} unanswerable)")
    print("-" * 72)
    for r in records:
        tag = "PASS" if r["passed"] else "FAIL"
        kind = "ANS" if r["answerable"] else "OOS"
        cite = f"p.{r['page_number']}" if r["page_number"] else "refused"
        print(
            f"[{tag}] {r['id']} ({kind}) | score={r['top_score']:.3f} | {cite:<7} | {r['question']}"
        )
    print("-" * 72)
    print(f"Answerable Accuracy     : {answerable_correct}/{answerable_total} ({answerable_accuracy_pct:.1f}%)")
    print(f"Refusal Accuracy (OOS)  : {unanswerable_refused}/{unanswerable_total} ({refusal_accuracy_pct:.1f}%)")
    print(f"Hallucination Rate      : {hallucinations}/{total} ({hallucination_rate_pct:.1f}%)")
    print(f"Citation/Page Presence  : {grounded_with_valid_citation}/{grounded_count} ({citation_presence_rate_pct:.1f}%)")
    print(f"Saved results to        : {RESULTS_PATH}")
    print("=" * 72 + "\n")

    return report


if __name__ == "__main__":
    evaluate()
