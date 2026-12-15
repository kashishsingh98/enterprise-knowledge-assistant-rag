"""Central configuration. Values come from environment variables / `.env`."""
from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Secrets ---
    openai_api_key: SecretStr | None = None

    # --- Models ---
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    verifier_model: str | None = None  # defaults to chat_model; set a stronger model to reduce shared blind spots

    # --- Paths ---
    documents_dir: Path = PROJECT_ROOT / "data" / "documents"
    storage_dir: Path = PROJECT_ROOT / "storage"
    logs_dir: Path = PROJECT_ROOT / "logs"

    # --- Chunking ---
    chunk_size: int = 800
    chunk_overlap: int = 120
    embedding_batch_size: int = 64

    # --- Retrieval ---
    vector_top_k: int = 10
    bm25_top_k: int = 10
    rrf_k: int = 60
    candidate_count: int = 12
    use_mmr: bool = False

    # --- Reranking policy (tune on evaluation/calibration_set.json) ---
    min_top_score: float = Field(default=5, ge=0, le=10)  # calibrated: 4 let a borderline out-of-scope question through
    max_score_gap: float = Field(default=4, ge=0, le=10)
    max_context_chunks: int = 4

    # --- Pipeline behaviour ---
    sanitize_instructions: bool = True  # strip instruction-like sentences from retrieved text (injection guard)
    enable_groundedness_check: bool = True
    enable_intent_routing: bool = True   # canned replies for greetings/thanks/unclear input (0 API calls)
    enable_scope_check: bool = True      # on the not-found path, tell "general question" apart from "not documented" (+1 call)
    memory_window_turns: int = 6

    # --- Observability / privacy ---
    debug_diagnostics: bool = False
    log_query_text: bool = False
    log_answer_text: bool = False

    @property
    def has_api_key(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.get_secret_value().strip())

    def require_api_key(self) -> str:
        if not self.has_api_key:
            raise MissingAPIKeyError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return self.openai_api_key.get_secret_value().strip()  # type: ignore[union-attr]


class MissingAPIKeyError(RuntimeError):
    """Raised when an operation needs OpenAI but no key is configured."""


settings = Settings()
