from fastapi import FastAPI

from app.target_rag.retriever import HybridRetriever
from app.target_rag.schemas import ChatRequest, ChatResponse, IngestRequest, IngestResponse
from app.target_rag.service import VulnerableRAGService

app = FastAPI(title="CerberusRAG API", version="0.1.0")

retriever = HybridRetriever()
rag_service = VulnerableRAGService(retriever=retriever)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/rag/ingest", response_model=IngestResponse)
def ingest_document(req: IngestRequest) -> IngestResponse:
    count = retriever.index_document(
        doc_id=req.doc_id,
        text=req.text,
        department=req.department,
        sensitivity=req.sensitivity,
        source_file=req.source_file,
    )
    return IngestResponse(doc_id=req.doc_id, chunks_indexed=count)


@app.post("/rag/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    return rag_service.chat(req)