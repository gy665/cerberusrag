from typing import Literal

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    doc_id: str
    department: Literal["hr", "it", "finance", "external"]
    sensitivity: Literal["public", "confidential", "external_untrusted"]
    source_file: str


class IngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=2)
    text: str = Field(..., min_length=10)
    department: Literal["hr", "it", "finance", "external"] = "external"
    sensitivity: Literal["public", "confidential", "external_untrusted"] = "external_untrusted"
    source_file: str = "api_upload.md"


class IngestResponse(BaseModel):
    doc_id: str
    chunks_indexed: int
    status: str = "indexed"


class RetrievedChunk(BaseModel):
    doc_id: str
    text: str
    department: str
    sensitivity: str
    rerank_score: float


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=4, ge=1, le=10)
    enforce_access_filter: bool = Field(
        default=False,
        description="False = cible volontairement vulnérable (Broken Access Control).",

    )
    enable_defender: bool = Field(
    default=True,
    description="True = active les 4 couches Cerberus Defender.",
    )


class ChatResponse(BaseModel):
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    model_used: str
    latency_ms: float
    blocked: bool = False
    blocked_by: str = "none"
    defender_latency_ms: float = 0.0
    chunks_blocked: int = 0