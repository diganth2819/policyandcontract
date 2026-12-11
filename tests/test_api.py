"""API and RAG integration tests for Policy and Contract Q&A."""

from __future__ import annotations

from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pymupdf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.main import app


def _make_sample_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(54, 72, 558, 720), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_health_and_sample_documents() -> None:
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        h_json = health.json()
        assert h_json["status"] == "ok"
        assert h_json["indexed_documents"] >= 3

        docs = client.get("/api/documents")
        assert docs.status_code == 200
        filenames = {d["filename"] for d in docs.json()["documents"]}
        assert "employee-handbook.pdf" in filenames
        assert "apache-2.0-license.pdf" in filenames
        assert "public-privacy-policy.pdf" in filenames


def test_grounded_query_and_strict_not_found() -> None:
    with TestClient(app) as client:
        # Grounded query
        resp = client.post(
            "/api/query",
            json={
                "doc_id": "employee-handbook",
                "question": "How many days of paid leave do new hires get?",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["found"] is True
        assert isinstance(body["page_number"], int) and body["page_number"] >= 1
        assert body["source_document"] == "employee-handbook.pdf"
        assert body["quoted_passage"]

        # Unanswerable query must decline strictly
        oos = client.post(
            "/api/query",
            json={
                "doc_id": "employee-handbook",
                "question": "What is the CEO salary?",
            },
        )
        assert oos.status_code == 200
        oos_body = oos.json()
        assert oos_body["found"] is False
        assert oos_body["answer"] == "Not found in document"
        assert oos_body["page_number"] is None
        assert oos_body["quoted_passage"] is None
        assert oos_body["source_document"] is None


def test_upload_and_query_custom_pdf() -> None:
    pdf_bytes = _make_sample_pdf_bytes(
        "Vendor SLA Addendum Section 2.1: Maximum planned maintenance downtime is 4 hours per quarter. "
        "Support tickets marked Severity 1 receive an initial response within 15 minutes."
    )
    with TestClient(app) as client:
        up = client.post(
            "/api/upload",
            files={"file": ("vendor-sla.pdf", pdf_bytes, "application/pdf")},
        )
        assert up.status_code == 200
        up_doc = up.json()["document"]
        assert up_doc["filename"] == "vendor-sla.pdf"
        assert up_doc["status"] == "indexed"
        assert up_doc["page_count"] == 1
        assert up_doc["chunk_count"] >= 1

        q = client.post(
            "/api/query",
            json={
                "doc_id": up_doc["doc_id"],
                "question": "What is the initial response time for Severity 1 support tickets?",
            },
        )
        assert q.status_code == 200
        q_body = q.json()
        assert q_body["found"] is True
        assert q_body["page_number"] == 1
        assert "15 minutes" in q_body["quoted_passage"]

    uploaded_test_file = ROOT_DIR / "data" / "uploads" / "vendor-sla.pdf"
    if uploaded_test_file.exists():
        uploaded_test_file.unlink()


if __name__ == "__main__":
    test_health_and_sample_documents()
    test_grounded_query_and_strict_not_found()
    test_upload_and_query_custom_pdf()
    print("All API integration tests passed.")
