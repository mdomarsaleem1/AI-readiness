"""
FAISS-based embedding store for semantic search.

Stores embeddings of code chunks and schema metadata for
context retrieval during AI labeling.
"""

import json
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol, Union

import numpy as np

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Protocol for embedding generators."""

    @property
    def dimension(self) -> int:
        """Embedding dimension."""
        ...

    def embed_text(self, text: str, task_type: Optional[str] = None) -> np.ndarray:
        """Embed a single text."""
        ...

    def embed_texts(
        self, texts: list[str], task_type: Optional[str] = None, batch_size: int = 100
    ) -> np.ndarray:
        """Embed multiple texts."""
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a search query."""
        ...


@dataclass
class EmbeddingMetadata:
    """Metadata associated with an embedding."""

    id: str
    content: str
    content_type: str  # code, schema, sql, comment
    source: str  # file path or table name
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "content": self.content,
            "content_type": self.content_type,
            "source": self.source,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EmbeddingMetadata":
        """Create from dictionary."""
        return cls(**data)


@dataclass
class SearchResult:
    """Result from a similarity search."""

    metadata: EmbeddingMetadata
    score: float
    rank: int

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "metadata": self.metadata.to_dict(),
            "score": float(self.score),
            "rank": self.rank,
        }


class EmbeddingStore:
    """FAISS-based vector store for semantic search."""

    def __init__(
        self,
        embedder: Embedder,
        index_path: Optional[Path] = None,
        metadata_path: Optional[Path] = None,
    ):
        """
        Initialize embedding store.

        Args:
            embedder: Embedding generator (GeminiEmbedder or MockEmbedder)
            index_path: Path to save/load FAISS index
            metadata_path: Path to save/load metadata
        """
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu is required. Install with: pip install faiss-cpu")

        self.embedder = embedder
        self.index_path = Path(index_path) if index_path else None
        self.metadata_path = Path(metadata_path) if metadata_path else None
        self.faiss = faiss

        # Initialize index
        self.dimension = embedder.dimension
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product (cosine similarity)

        # Metadata storage
        self.metadata: dict[int, EmbeddingMetadata] = {}
        self.id_to_index: dict[str, int] = {}
        self.next_index = 0

        # Load existing index if available
        if self.index_path and self.index_path.exists():
            self.load()

    def add(
        self,
        content: str,
        content_type: str,
        source: str,
        metadata: Optional[dict[str, Any]] = None,
        embedding_id: Optional[str] = None,
    ) -> str:
        """
        Add a single item to the store.

        Args:
            content: Text content to embed and store
            content_type: Type of content (code, schema, sql, comment)
            source: Source identifier (file path, table name)
            metadata: Additional metadata
            embedding_id: Optional custom ID

        Returns:
            ID of the stored embedding
        """
        # Generate embedding
        embedding = self.embedder.embed_document(content)

        # Normalize for cosine similarity
        embedding = embedding / np.linalg.norm(embedding)
        embedding = embedding.reshape(1, -1)

        # Create metadata
        item_id = embedding_id or str(uuid.uuid4())
        item_metadata = EmbeddingMetadata(
            id=item_id,
            content=content[:10000],  # Limit stored content size
            content_type=content_type,
            source=source,
            metadata=metadata or {},
        )

        # Add to index
        self.index.add(embedding)
        self.metadata[self.next_index] = item_metadata
        self.id_to_index[item_id] = self.next_index
        self.next_index += 1

        return item_id

    def add_batch(
        self,
        items: list[tuple[str, str, str, Optional[dict[str, Any]]]],
        batch_size: int = 100,
    ) -> list[str]:
        """
        Add multiple items to the store.

        Args:
            items: List of (content, content_type, source, metadata) tuples
            batch_size: Batch size for embedding generation

        Returns:
            List of IDs for stored embeddings
        """
        if not items:
            return []

        ids = []

        # Process in batches
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            contents = [item[0] for item in batch]

            # Generate embeddings
            embeddings = self.embedder.embed_texts(contents, batch_size=batch_size)

            # Normalize
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / norms

            # Add to index
            self.index.add(embeddings)

            # Store metadata
            for j, item in enumerate(batch):
                content, content_type, source, metadata = item
                item_id = str(uuid.uuid4())

                item_metadata = EmbeddingMetadata(
                    id=item_id,
                    content=content[:10000],
                    content_type=content_type,
                    source=source,
                    metadata=metadata or {},
                )

                self.metadata[self.next_index + j] = item_metadata
                self.id_to_index[item_id] = self.next_index + j
                ids.append(item_id)

            self.next_index += len(batch)
            logger.debug(f"Added batch {i // batch_size + 1}, total items: {self.next_index}")

        return ids

    def search(
        self,
        query: str,
        k: int = 10,
        content_type: Optional[str] = None,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """
        Search for similar items.

        Args:
            query: Search query text
            k: Number of results to return
            content_type: Filter by content type
            min_score: Minimum similarity score

        Returns:
            List of search results
        """
        if self.index.ntotal == 0:
            return []

        # Generate query embedding
        query_embedding = self.embedder.embed_query(query)
        query_embedding = query_embedding / np.linalg.norm(query_embedding)
        query_embedding = query_embedding.reshape(1, -1)

        # Search
        search_k = k * 3 if content_type else k  # Oversample if filtering
        scores, indices = self.index.search(query_embedding, min(search_k, self.index.ntotal))

        # Build results
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0 or score < min_score:
                continue

            metadata = self.metadata.get(idx)
            if metadata is None:
                continue

            # Filter by content type
            if content_type and metadata.content_type != content_type:
                continue

            results.append(SearchResult(
                metadata=metadata,
                score=float(score),
                rank=rank + 1,
            ))

            if len(results) >= k:
                break

        return results

    def search_by_table(
        self,
        table_name: str,
        k: int = 10,
    ) -> list[SearchResult]:
        """
        Search for code related to a specific table.

        Args:
            table_name: Name of the database table
            k: Number of results

        Returns:
            Search results related to the table
        """
        query = f"database table {table_name} SQL query operations"
        return self.search(query, k=k)

    def search_by_column(
        self,
        table_name: str,
        column_name: str,
        k: int = 10,
    ) -> list[SearchResult]:
        """
        Search for code related to a specific column.

        Args:
            table_name: Name of the database table
            column_name: Name of the column
            k: Number of results

        Returns:
            Search results related to the column
        """
        query = f"table {table_name} column {column_name} field data"
        return self.search(query, k=k)

    def get_by_id(self, embedding_id: str) -> Optional[EmbeddingMetadata]:
        """Get metadata by embedding ID."""
        idx = self.id_to_index.get(embedding_id)
        if idx is not None:
            return self.metadata.get(idx)
        return None

    def save(self):
        """Save index and metadata to disk."""
        if not self.index_path or not self.metadata_path:
            raise ValueError("Index and metadata paths must be set to save")

        # Create directories
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        self.faiss.write_index(self.index, str(self.index_path))

        # Save metadata
        metadata_dict = {
            "metadata": {str(k): v.to_dict() for k, v in self.metadata.items()},
            "id_to_index": self.id_to_index,
            "next_index": self.next_index,
        }
        with open(self.metadata_path, "w") as f:
            json.dump(metadata_dict, f, indent=2)

        logger.info(f"Saved {self.index.ntotal} embeddings to {self.index_path}")

    def load(self):
        """Load index and metadata from disk."""
        if not self.index_path or not self.metadata_path:
            raise ValueError("Index and metadata paths must be set to load")

        if not self.index_path.exists() or not self.metadata_path.exists():
            logger.warning("Index or metadata file not found")
            return

        # Load FAISS index
        self.index = self.faiss.read_index(str(self.index_path))

        # Load metadata
        with open(self.metadata_path) as f:
            metadata_dict = json.load(f)

        self.metadata = {
            int(k): EmbeddingMetadata.from_dict(v)
            for k, v in metadata_dict["metadata"].items()
        }
        self.id_to_index = metadata_dict["id_to_index"]
        self.next_index = metadata_dict["next_index"]

        logger.info(f"Loaded {self.index.ntotal} embeddings from {self.index_path}")

    def clear(self):
        """Clear all stored embeddings."""
        self.index = self.faiss.IndexFlatIP(self.dimension)
        self.metadata.clear()
        self.id_to_index.clear()
        self.next_index = 0

    @property
    def size(self) -> int:
        """Number of stored embeddings."""
        return self.index.ntotal

    def get_stats(self) -> dict[str, Any]:
        """Get store statistics."""
        type_counts: dict[str, int] = {}
        for meta in self.metadata.values():
            type_counts[meta.content_type] = type_counts.get(meta.content_type, 0) + 1

        return {
            "total_embeddings": self.index.ntotal,
            "dimension": self.dimension,
            "content_types": type_counts,
        }


def create_embedding_store(
    api_key: str,
    index_path: Optional[str] = None,
    metadata_path: Optional[str] = None,
    use_mock: bool = False,
) -> EmbeddingStore:
    """
    Create an embedding store with Gemini embedder.

    Args:
        api_key: Gemini API key
        index_path: Path for FAISS index
        metadata_path: Path for metadata
        use_mock: Use mock embedder for testing

    Returns:
        Configured EmbeddingStore
    """
    from .gemini_embedder import GeminiEmbedder, MockEmbedder

    if use_mock:
        embedder = MockEmbedder()
    else:
        embedder = GeminiEmbedder(api_key=api_key)

    return EmbeddingStore(
        embedder=embedder,
        index_path=Path(index_path) if index_path else None,
        metadata_path=Path(metadata_path) if metadata_path else None,
    )
