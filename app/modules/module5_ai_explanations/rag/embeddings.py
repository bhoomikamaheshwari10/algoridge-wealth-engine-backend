from functools import lru_cache
from typing import Any

from sentence_transformers import SentenceTransformer

from app.core.config import settings


class EmbeddingServiceError(Exception):
    """Raised when text embedding generation fails."""


class EmbeddingService:
    """Generates normalized semantic embeddings using Sentence Transformers."""

    def __init__(self, model: Any = None):
        self._model = model

    @property
    def model(self):
        """Load the embedding model only when it is first needed."""
        if self._model is None:
            try:
                self._model = SentenceTransformer(
                    settings.EMBEDDING_MODEL,
                    device=settings.EMBEDDING_DEVICE,
                )
            except Exception as exc:
                raise EmbeddingServiceError(
                    "Unable to load the embedding model."
                ) from exc

        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embeddings for a batch of texts."""

        if not texts:
            return []

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("All input texts must be non-empty strings.")

        try:
            embeddings = self.model.encode(
                texts,
                batch_size=settings.EMBEDDING_BATCH_SIZE,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            vectors = embeddings.tolist()

            if len(vectors) != len(texts):
                raise EmbeddingServiceError(
                    "Embedding model returned an unexpected number of vectors."
                )

            expected_dimension = 384

            if any(len(vector) != expected_dimension for vector in vectors):
                raise EmbeddingServiceError(
                    "Embedding model returned an unexpected vector dimension."
                )

            return vectors

        except EmbeddingServiceError:
            raise
        except Exception as exc:
            raise EmbeddingServiceError(
                "Unable to generate text embeddings."
            ) from exc

    def embed_query(self, text: str) -> list[float]:
        """Generate a normalized embedding for one search query."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Query text must be a non-empty string.")

        return self.embed_texts([text])[0]


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Return the shared embedding service instance."""
    return EmbeddingService()