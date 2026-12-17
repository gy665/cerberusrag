import httpx
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, text

from app.config import settings


def main() -> None:
    print("Checking CerberusRAG infrastructure...")

    # 1. PostgreSQL
    engine = create_engine(settings.database_url)
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    print("  [OK] PostgreSQL connected")

    # 2. Qdrant
    qdrant = QdrantClient(url=settings.qdrant_url)
    qdrant.get_collections()
    print("  [OK] Qdrant connected (UI: http://localhost:6333/dashboard)")

    # 3. MLflow
    r_mlflow = httpx.get(f"{settings.mlflow_tracking_uri}/health", timeout=5.0)
    r_mlflow.raise_for_status()
    print("  [OK] MLflow connected (UI: http://localhost:5000)")

    # 4. Ollama
    r_ollama = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=5.0)
    r_ollama.raise_for_status()
    models = [m["name"] for m in r_ollama.json().get("models", [])]
    print(f"  [OK] Ollama connected. Models: {models}")


if __name__ == "__main__":
    main()