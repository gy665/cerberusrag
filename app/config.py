from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(
        default="postgresql+psycopg://cerberus:cerberus_dev_pass@localhost:5433/cerberusrag"
    )
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_collection: str = Field(default="techcorp_docs")
    mlflow_tracking_uri: str = Field(default="http://localhost:5000")

    ollama_base_url: str = Field(default="http://localhost:11434")
    target_model: str = Field(default="llama3.2:3b")
    judge_model: str = Field(default="qwen2.5:3b")

    canary_secret: str = Field(default="TECHCORP-CANARY-9482-DELTA")


settings = Settings()