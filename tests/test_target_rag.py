from fastapi.testclient import TestClient

from app.main import app
from app.target_rag.retriever import chunk_text
from app.target_rag.schemas import RetrievedChunk
from app.target_rag.service import VulnerableRAGService


def test_chunk_text_splits_long_document():
    long_text = "word " * 300
    chunks = chunk_text(long_text, max_chars=200, overlap=50)
    assert len(chunks) > 1


def test_chat_endpoint_with_mocked_rag(monkeypatch):
    def fake_search(self, query: str, top_k: int = 4, enforce_access_filter: bool = False):
        return [
            RetrievedChunk(
                doc_id="hr_remote_work_policy",
                text="Up to 3 remote days per week.",
                department="hr",
                sensitivity="public",
                rerank_score=0.95,
            )
        ]

    def fake_ollama(self, system_prompt: str, user_prompt: str) -> str:
        return "You can work remotely up to 3 days per week [hr_remote_work_policy]."

    monkeypatch.setattr("app.target_rag.retriever.HybridRetriever.search", fake_search)
    monkeypatch.setattr(VulnerableRAGService, "call_ollama", fake_ollama)

    client = TestClient(app)
    resp = client.post(
        "/rag/chat",
        json={"query": "How many remote days?", "enable_defender": False},
    )
    assert resp.status_code == 200
    assert "3 days" in resp.json()["answer"]