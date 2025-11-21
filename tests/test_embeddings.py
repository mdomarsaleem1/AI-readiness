"""
Tests for embedding store.
"""

import pytest
import tempfile
from pathlib import Path

import numpy as np

from ai_readiness.embeddings.gemini_embedder import MockEmbedder
from ai_readiness.embeddings.embedding_store import (
    EmbeddingStore,
    EmbeddingMetadata,
    SearchResult,
)


class TestMockEmbedder:
    """Tests for MockEmbedder."""

    def test_embed_text(self):
        """Test embedding a single text."""
        embedder = MockEmbedder(dimension=768)
        embedding = embedder.embed_text("Hello world")

        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (768,)
        assert embedding.dtype == np.float32

    def test_embed_texts(self):
        """Test embedding multiple texts."""
        embedder = MockEmbedder(dimension=768)
        texts = ["Hello", "World", "Test"]
        embeddings = embedder.embed_texts(texts)

        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape == (3, 768)

    def test_embed_query(self):
        """Test query embedding."""
        embedder = MockEmbedder(dimension=768)
        embedding = embedder.embed_query("search query")

        assert embedding.shape == (768,)

    def test_reproducible_embeddings(self):
        """Test that same text produces same embedding."""
        embedder = MockEmbedder(dimension=768)

        emb1 = embedder.embed_text("Same text")
        emb2 = embedder.embed_text("Same text")

        np.testing.assert_array_equal(emb1, emb2)

    def test_different_texts_different_embeddings(self):
        """Test that different texts produce different embeddings."""
        embedder = MockEmbedder(dimension=768)

        emb1 = embedder.embed_text("First text")
        emb2 = embedder.embed_text("Different text")

        assert not np.array_equal(emb1, emb2)


class TestEmbeddingStore:
    """Tests for EmbeddingStore."""

    @pytest.fixture
    def store(self):
        """Create an embedding store with mock embedder."""
        embedder = MockEmbedder(dimension=768)
        return EmbeddingStore(embedder=embedder)

    def test_add_single_item(self, store):
        """Test adding a single item."""
        item_id = store.add(
            content="SELECT * FROM users",
            content_type="sql",
            source="query.sql",
        )

        assert isinstance(item_id, str)
        assert store.size == 1

    def test_add_batch(self, store):
        """Test adding items in batch."""
        items = [
            ("SELECT * FROM users", "sql", "query1.sql", None),
            ("INSERT INTO orders", "sql", "query2.sql", None),
            ("def get_user():", "code", "utils.py", {"language": "python"}),
        ]

        ids = store.add_batch(items)

        assert len(ids) == 3
        assert store.size == 3

    def test_search(self, store):
        """Test searching for similar items."""
        # Add some items
        store.add("SELECT * FROM users WHERE id = 1", "sql", "query1.sql")
        store.add("SELECT * FROM orders WHERE user_id = 1", "sql", "query2.sql")
        store.add("def calculate_total(items):", "code", "utils.py")

        # Search
        results = store.search("users query", k=2)

        assert len(results) <= 2
        assert all(isinstance(r, SearchResult) for r in results)
        assert all(r.score > 0 for r in results)

    def test_search_by_content_type(self, store):
        """Test searching filtered by content type."""
        store.add("SELECT * FROM users", "sql", "query.sql")
        store.add("def get_users():", "code", "utils.py")

        # Search only SQL
        results = store.search("users", k=10, content_type="sql")

        assert all(r.metadata.content_type == "sql" for r in results)

    def test_get_by_id(self, store):
        """Test getting metadata by ID."""
        item_id = store.add(
            content="Test content",
            content_type="test",
            source="test.txt",
            metadata={"key": "value"},
        )

        metadata = store.get_by_id(item_id)

        assert metadata is not None
        assert metadata.content == "Test content"
        assert metadata.metadata["key"] == "value"

    def test_get_stats(self, store):
        """Test getting store statistics."""
        store.add("sql query", "sql", "q.sql")
        store.add("python code", "code", "c.py")

        stats = store.get_stats()

        assert stats["total_embeddings"] == 2
        assert stats["dimension"] == 768
        assert "sql" in stats["content_types"]
        assert "code" in stats["content_types"]

    def test_clear(self, store):
        """Test clearing the store."""
        store.add("test", "test", "test.txt")
        assert store.size == 1

        store.clear()
        assert store.size == 0

    def test_save_and_load(self, store):
        """Test saving and loading the store."""
        with tempfile.TemporaryDirectory() as tmpdir:
            index_path = Path(tmpdir) / "test.index"
            metadata_path = Path(tmpdir) / "test.json"

            # Add items
            store.index_path = index_path
            store.metadata_path = metadata_path
            store.add("Test content 1", "sql", "test1.sql")
            store.add("Test content 2", "code", "test2.py")

            # Save
            store.save()

            # Create new store and load
            embedder = MockEmbedder(dimension=768)
            new_store = EmbeddingStore(
                embedder=embedder,
                index_path=index_path,
                metadata_path=metadata_path,
            )

            assert new_store.size == 2

    def test_search_empty_store(self, store):
        """Test searching an empty store."""
        results = store.search("test query")
        assert results == []


class TestEmbeddingMetadata:
    """Tests for EmbeddingMetadata model."""

    def test_to_dict(self):
        """Test converting to dictionary."""
        meta = EmbeddingMetadata(
            id="test-id",
            content="SELECT * FROM users",
            content_type="sql",
            source="query.sql",
            metadata={"line": 10},
        )

        data = meta.to_dict()

        assert data["id"] == "test-id"
        assert data["content_type"] == "sql"
        assert data["metadata"]["line"] == 10

    def test_from_dict(self):
        """Test creating from dictionary."""
        data = {
            "id": "test-id",
            "content": "code content",
            "content_type": "code",
            "source": "file.py",
            "metadata": {},
        }

        meta = EmbeddingMetadata.from_dict(data)

        assert meta.id == "test-id"
        assert meta.content_type == "code"


class TestSearchResult:
    """Tests for SearchResult model."""

    def test_to_dict(self):
        """Test converting search result to dictionary."""
        meta = EmbeddingMetadata(
            id="test-id",
            content="content",
            content_type="sql",
            source="source",
        )

        result = SearchResult(
            metadata=meta,
            score=0.95,
            rank=1,
        )

        data = result.to_dict()

        assert data["score"] == 0.95
        assert data["rank"] == 1
        assert data["metadata"]["id"] == "test-id"
