"""
Central configuration for the SQL Assistant Crew.

Reads settings from environment variables (loaded from a .env file) and
exposes a single `settings` object plus a `build_llm()` factory. Keeping all
configuration in one place means the rest of the codebase never reads
os.environ directly, which makes the app easy to reconfigure and test.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Load variables from a local .env file if present. Real environment
# variables always take precedence over .env values.
load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    """Parse a truthy/falsy environment variable."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of all runtime configuration."""

    # LLM backend selection
    llm_provider: str          # "ollama" or "openai"
    llm_temperature: float

    # Ollama
    ollama_model: str
    ollama_base_url: str

    # OpenAI
    openai_api_key: str
    openai_model: str

    # Database
    db_path: str

    # RAG (schema retrieval)
    rag_enabled: bool          # turn schema RAG on/off
    rag_top_k: int             # how many tables to retrieve per query
    rag_min_tables: int        # skip RAG if the DB has fewer tables than this
    embed_model_ollama: str    # local embedding model (Ollama)
    embed_model_openai: str    # embedding model when provider=openai
    chroma_path: str           # where the vector index persists on disk

    @property
    def is_local(self) -> bool:
        """True when running on a free, local model (no per-token cost)."""
        return self.llm_provider == "ollama"

    @property
    def active_model(self) -> str:
        """The model string for whichever provider is selected."""
        return self.ollama_model if self.is_local else self.openai_model


def load_settings() -> Settings:
    """Build a Settings object from the current environment."""
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider not in {"ollama", "openai"}:
        raise ValueError(
            f"LLM_PROVIDER must be 'ollama' or 'openai', got '{provider}'."
        )

    settings = Settings(
        llm_provider=provider,
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5-coder:14b"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        db_path=os.getenv("DB_PATH", "data/sample_db.sqlite"),
        rag_enabled=_get_bool("RAG_ENABLED", True),
        rag_top_k=int(os.getenv("RAG_TOP_K", "6")),
        rag_min_tables=int(os.getenv("RAG_MIN_TABLES", "8")),
        embed_model_ollama=os.getenv("EMBED_MODEL_OLLAMA", "nomic-embed-text"),
        embed_model_openai=os.getenv("EMBED_MODEL_OPENAI", "text-embedding-3-small"),
        chroma_path=os.getenv("CHROMA_PATH", "data/chroma"),
    )

    # Fail fast with a clear message if the OpenAI path is missing its key.
    if settings.llm_provider == "openai" and not settings.openai_api_key:
        raise ValueError(
            "LLM_PROVIDER=openai but OPENAI_API_KEY is empty. "
            "Add your key to the .env file or switch LLM_PROVIDER=ollama."
        )

    return settings


# A single shared instance imported across the app.
settings = load_settings()
