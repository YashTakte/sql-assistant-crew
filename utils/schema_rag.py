"""
Schema RAG - retrieve only the relevant tables for a given question.

Instead of feeding the entire database schema to the LLM on every request
(which doesn't scale past a handful of tables and wastes tokens), we embed each
table's schema as a document in a local ChromaDB vector store. At query time we
embed the user's question and retrieve the top-k most semantically similar
tables, then hand only those to the SQL generator.

Embeddings run locally through Ollama (nomic-embed-text) by default, keeping the
whole pipeline free and offline. If the configured provider is OpenAI, we use
OpenAI embeddings instead - mirroring the LLM dual-mode switch.

Design choices:
  * One document per table  -> retrieval granularity is the table.
  * Cosine similarity (hnsw:space=cosine) -> standard for text embeddings.
  * Persistent on-disk index -> built once, reused across runs.
  * Graceful fallback -> tiny databases skip RAG and use the full schema, and
    any retrieval error falls back to the full schema rather than failing.
"""

from __future__ import annotations

import chromadb
from chromadb.utils import embedding_functions

from config.settings import settings
from utils.db_simulator import (
    get_per_table_schema,
    get_structured_schema,
    get_lean_table_lines,
    count_tables,
)
from utils.schema_graph import SchemaGraph

_COLLECTION_NAME = "db_schema"


def _build_embedding_function():
    """
    Create the embedding function for the configured provider.

    Ollama (local, free) is the default; OpenAI is used when the provider is
    set to openai so embeddings match the rest of the pipeline.
    """
    if settings.is_local:
        return embedding_functions.OllamaEmbeddingFunction(
            url=f"{settings.ollama_base_url}/api/embeddings",
            model_name=settings.embed_model_ollama,
        )
    return embedding_functions.OpenAIEmbeddingFunction(
        api_key=settings.openai_api_key,
        model_name=settings.embed_model_openai,
    )


class SchemaRetriever:
    """Indexes per-table schemas and retrieves the relevant ones per query."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or settings.db_path
        # Persistent client so the index survives between runs.
        self._client = chromadb.PersistentClient(path=settings.chroma_path)
        # The embedding function and collection are built lazily, so the
        # full-schema fallback path (small DB or RAG disabled) never requires an
        # embedding model to be installed or running.
        self._embed_fn = None
        self._collection = None

    def _ensure_collection(self):
        """Create the embedding function + collection on first real use."""
        if self._collection is None:
            self._embed_fn = _build_embedding_function()
            self._collection = self._client.get_or_create_collection(
                name=_COLLECTION_NAME,
                embedding_function=self._embed_fn,
                metadata={"hnsw:space": "cosine"},  # cosine similarity for text
            )
        return self._collection

    # -- Indexing ------------------------------------------------------
    def build_index(self, force: bool = False) -> int:
        """
        Embed and store one document per table.

        Returns the number of tables indexed. Skips rebuilding if the index
        already matches the table count, unless force=True.
        """
        collection = self._ensure_collection()
        per_table = get_per_table_schema(self.db_path)
        table_names = list(per_table.keys())

        # Skip costly re-embedding if the index already looks current.
        if not force and collection.count() == len(table_names):
            return collection.count()

        # Rebuild cleanly so renamed/dropped tables don't linger.
        if collection.count() > 0:
            self._client.delete_collection(_COLLECTION_NAME)
            self._collection = self._client.get_or_create_collection(
                name=_COLLECTION_NAME,
                embedding_function=self._embed_fn,
                metadata={"hnsw:space": "cosine"},
            )
            collection = self._collection

        collection.add(
            ids=table_names,
            documents=[per_table[name] for name in table_names],
            metadatas=[{"table": name} for name in table_names],
        )
        return len(table_names)

    # -- Retrieval -----------------------------------------------------
    def retrieve_schema(self, question: str, top_k: int | None = None) -> str:
        """
        Return a schema string containing only the tables relevant to
        `question`, plus the exact join paths connecting them. Falls back to the
        full schema when RAG is disabled, the DB is small, or anything goes wrong.

        The join paths are computed deterministically from the database's foreign
        keys (see SchemaGraph), so the model is told how to connect the tables
        rather than having to guess.
        """
        # 1. RAG disabled or DB too small to bother -> full schema.
        #    These checks happen BEFORE any embedder is constructed.
        if not settings.rag_enabled:
            return get_structured_schema(self.db_path)
        if count_tables(self.db_path) < settings.rag_min_tables:
            return get_structured_schema(self.db_path)

        k = top_k or settings.rag_top_k
        try:
            collection = self._ensure_collection()
            # Make sure the index exists before querying.
            if collection.count() == 0:
                self.build_index()

            results = collection.query(
                query_texts=[question],
                n_results=min(k, collection.count()),
            )
            ids = results.get("ids", [[]])[0]  # table names
            if not ids:
                return get_structured_schema(self.db_path)

            # Compute join hints AND every table the paths pass through, so any
            # bridge table the joins need is also described.
            join_hints, bridge_tables = self._join_plan_for(ids)

            # Build the final table list: retrieved tables plus any bridge
            # tables, in a stable order. We use LEAN one-line descriptions
            # (just columns) to keep the prompt focused - dumping full CREATE
            # statements for many tables buries the columns the model needs.
            all_tables = list(dict.fromkeys(list(ids) + sorted(bridge_tables)))
            lean = get_lean_table_lines(self.db_path)
            table_lines = [lean[t] for t in all_tables if t in lean]

            schema_text = (
                "Available tables and columns:\n" + "\n".join(table_lines)
            )

            if join_hints:
                schema_text += (
                    "\n\nHow the tables relate (use these joins):\n"
                    + "\n".join(join_hints)
                )
            return schema_text
        except Exception:
            # Never let a retrieval failure break the request - degrade to full.
            return get_structured_schema(self.db_path)

    def _join_plan_for(self, table_names: list[str]) -> tuple[list[str], set[str]]:
        """Compute (join hints, all involved tables), or ([], set) on error."""
        try:
            graph = SchemaGraph(self.db_path)
            return graph.join_plan(table_names)
        except Exception:
            return [], set(table_names)
