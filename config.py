from __future__ import annotations

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    hf_token: SecretStr
    hf_embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "meta-llama/Llama-3.1-8B-Instruct"
    top_k: int = 5
    index_path: Path = Path("q4_rag_pipeline/.index")
    log_level: str = "INFO"
    q4_use_real_llm: bool = False

    sample_docs_dir: str = "sample_docs"
    openapi_filename: str = "openapi.json"
    metadata_filename: str = "live_service_metadata.json"

    hf_timeout_seconds: int = 30
    hf_max_tokens: int = 1024


settings = Settings()
