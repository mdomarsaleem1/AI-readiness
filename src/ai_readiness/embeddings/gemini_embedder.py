"""
Gemini embedding generator using Google's Generative AI API.
"""

import logging
from typing import Optional

import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class GeminiEmbedder:
    """Generate embeddings using Google Gemini API."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "models/embedding-001",
        task_type: str = "retrieval_document",
    ):
        """
        Initialize Gemini embedder.

        Args:
            api_key: Google API key for Gemini
            model_name: Embedding model name
            task_type: Task type for embedding (retrieval_document, retrieval_query, etc.)
        """
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError(
                "google-generativeai is required. Install with: pip install google-generativeai"
            )

        self.api_key = api_key
        self.model_name = model_name
        self.task_type = task_type

        # Configure the API
        genai.configure(api_key=api_key)
        self.genai = genai

        # Get embedding dimension
        self._dimension: Optional[int] = None

    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        if self._dimension is None:
            # Generate a test embedding to get dimension
            test_embedding = self.embed_text("test")
            self._dimension = len(test_embedding)
        return self._dimension

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def embed_text(self, text: str, task_type: Optional[str] = None) -> np.ndarray:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed
            task_type: Override default task type

        Returns:
            Embedding vector as numpy array
        """
        if not text.strip():
            raise ValueError("Cannot embed empty text")

        # Truncate very long texts (Gemini has token limits)
        max_chars = 25000
        if len(text) > max_chars:
            text = text[:max_chars]
            logger.debug(f"Truncated text to {max_chars} characters")

        task = task_type or self.task_type

        try:
            result = self.genai.embed_content(
                model=self.model_name,
                content=text,
                task_type=task,
            )
            embedding = np.array(result["embedding"], dtype=np.float32)
            return embedding
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def embed_texts(
        self,
        texts: list[str],
        task_type: Optional[str] = None,
        batch_size: int = 100,
    ) -> np.ndarray:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed
            task_type: Override default task type
            batch_size: Number of texts to embed per API call

        Returns:
            Array of embeddings with shape (n_texts, dimension)
        """
        if not texts:
            raise ValueError("Cannot embed empty list of texts")

        task = task_type or self.task_type
        all_embeddings = []

        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            # Filter and truncate
            processed_batch = []
            for text in batch:
                if text.strip():
                    if len(text) > 25000:
                        text = text[:25000]
                    processed_batch.append(text)
                else:
                    # Use placeholder for empty texts
                    processed_batch.append(" ")

            try:
                # Embed batch
                results = []
                for text in processed_batch:
                    result = self.genai.embed_content(
                        model=self.model_name,
                        content=text,
                        task_type=task,
                    )
                    results.append(result["embedding"])

                batch_embeddings = np.array(results, dtype=np.float32)
                all_embeddings.append(batch_embeddings)

                logger.debug(f"Embedded batch {i // batch_size + 1}, size: {len(batch)}")

            except Exception as e:
                logger.error(f"Failed to embed batch: {e}")
                raise

        return np.vstack(all_embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a search query.

        Uses retrieval_query task type for better search results.

        Args:
            query: Search query text

        Returns:
            Query embedding vector
        """
        return self.embed_text(query, task_type="retrieval_query")

    def embed_document(self, document: str) -> np.ndarray:
        """
        Generate embedding for a document.

        Uses retrieval_document task type.

        Args:
            document: Document text

        Returns:
            Document embedding vector
        """
        return self.embed_text(document, task_type="retrieval_document")


class MockEmbedder:
    """Mock embedder for testing without API calls."""

    def __init__(self, dimension: int = 768):
        """Initialize mock embedder with specified dimension."""
        self.dimension = dimension

    def embed_text(self, text: str, task_type: Optional[str] = None) -> np.ndarray:
        """Generate random embedding for testing."""
        # Use hash of text for reproducible results
        seed = hash(text) % (2**32)
        rng = np.random.RandomState(seed)
        embedding = rng.randn(self.dimension).astype(np.float32)
        # Normalize
        embedding = embedding / np.linalg.norm(embedding)
        return embedding

    def embed_texts(
        self,
        texts: list[str],
        task_type: Optional[str] = None,
        batch_size: int = 100,
    ) -> np.ndarray:
        """Generate random embeddings for testing."""
        embeddings = [self.embed_text(text) for text in texts]
        return np.vstack(embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate query embedding."""
        return self.embed_text(query)

    def embed_document(self, document: str) -> np.ndarray:
        """Generate document embedding."""
        return self.embed_text(document)
