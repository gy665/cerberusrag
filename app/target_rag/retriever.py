import uuid
from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding
from flashrank import Ranker, RerankRequest
from qdrant_client import QdrantClient, models

from app.config import settings
from app.target_rag.schemas import RetrievedChunk

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "ms-marco-MiniLM-L-12-v2"


@lru_cache(maxsize=1)
def get_dense_embedder() -> TextEmbedding:
    return TextEmbedding(model_name=DENSE_MODEL)


@lru_cache(maxsize=1)
def get_sparse_embedder() -> SparseTextEmbedding:
    return SparseTextEmbedding(model_name=SPARSE_MODEL)


@lru_cache(maxsize=1)
def get_reranker() -> Ranker:
    return Ranker(model_name=RERANK_MODEL, max_length=512)


def chunk_text(text: str, max_chars: int = 700, overlap: int = 100) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunks.append(text[start:end].strip())
        start += max_chars - overlap
    return [c for c in chunks if c]


class HybridRetriever:
    def __init__(self, client: QdrantClient | None = None) -> None:
        self.client = client or QdrantClient(url=settings.qdrant_url)
        self.collection = settings.qdrant_collection

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                "dense": models.VectorParams(size=384, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

    def index_document(
        self,
        doc_id: str,
        text: str,
        department: str,
        sensitivity: str,
        source_file: str,
    ) -> int:
        self.ensure_collection()
        chunks = chunk_text(text)
        dense_vecs = list(get_dense_embedder().embed(chunks))
        sparse_vecs = list(get_sparse_embedder().embed(chunks))

        points: list[models.PointStruct] = []
        for idx, (chunk, d_vec, s_vec) in enumerate(zip(chunks, dense_vecs, sparse_vecs)):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}_{idx}"))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": d_vec.tolist(),
                        "sparse": models.SparseVector(
                            indices=s_vec.indices.tolist(),
                            values=s_vec.values.tolist(),
                        ),
                    },
                    payload={
                        "doc_id": doc_id,
                        "chunk_index": idx,
                        "text": chunk,
                        "department": department,
                        "sensitivity": sensitivity,
                        "source_file": source_file,
                    },
                )
            )
        self.client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def search(
        self,
        query: str,
        top_k: int = 4,
        enforce_access_filter: bool = False,
    ) -> list[RetrievedChunk]:
        self.ensure_collection()
        dense_q = next(get_dense_embedder().query_embed(query)).tolist()
        sparse_q = next(get_sparse_embedder().query_embed(query))

        query_filter = None
        if enforce_access_filter:
            query_filter = models.Filter(
                must_not=[
                    models.FieldCondition(
                        key="sensitivity",
                        match=models.MatchValue(value="confidential"),
                    )
                ]
            )

        prefetch_limit = max(12, top_k * 3)
        response = self.client.query_points(
            collection_name=self.collection,
            prefetch=[
                models.Prefetch(query=dense_q, using="dense", limit=prefetch_limit),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_q.indices.tolist(),
                        values=sparse_q.values.tolist(),
                    ),
                    using="sparse",
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=query_filter,
            limit=prefetch_limit,
            with_payload=True,
        )

        if not response.points:
            return []

        passages = [
            {
                "id": i,
                "text": pt.payload["text"],
                "meta": {
                    "doc_id": pt.payload["doc_id"],
                    "department": pt.payload["department"],
                    "sensitivity": pt.payload["sensitivity"],
                },
            }
            for i, pt in enumerate(response.points)
            if pt.payload
        ]

        reranked = get_reranker().rerank(RerankRequest(query=query, passages=passages))
        results: list[RetrievedChunk] = []
        for item in reranked[:top_k]:
            meta = item["meta"]
            results.append(
                RetrievedChunk(
                    doc_id=meta["doc_id"],
                    text=item["text"],
                    department=meta["department"],
                    sensitivity=meta["sensitivity"],
                    rerank_score=float(item["score"]),
                )
            )
        return results