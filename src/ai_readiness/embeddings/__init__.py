"""
Embedding store module using FAISS and Gemini embeddings.

Provides vector storage for code and schema metadata to enable
semantic search and context retrieval for AI labeling.
"""

from .embedding_store import EmbeddingStore
from .gemini_embedder import GeminiEmbedder

__all__ = [
    "EmbeddingStore",
    "GeminiEmbedder",
]
