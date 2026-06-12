"""
Build (or rebuild) the schema vector index for RAG.

Run this after init_db.py, and again whenever your schema changes:

    python build_index.py

Requires the embedding model to be available. For local mode:
    ollama pull nomic-embed-text
"""

from config.settings import settings
from utils.schema_rag import SchemaRetriever


if __name__ == "__main__":
    if not settings.rag_enabled:
        print("RAG_ENABLED is false - nothing to index. "
              "Set RAG_ENABLED=true in .env to use schema retrieval.")
        raise SystemExit(0)

    print(f"Embedding provider: {settings.llm_provider}")
    embed_model = (settings.embed_model_ollama if settings.is_local
                   else settings.embed_model_openai)
    print(f"Embedding model:    {embed_model}")

    retriever = SchemaRetriever()
    n = retriever.build_index(force=True)
    print(f" Indexed {n} tables into {settings.chroma_path}")
