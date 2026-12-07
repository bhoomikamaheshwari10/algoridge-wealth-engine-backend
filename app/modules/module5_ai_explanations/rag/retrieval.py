
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.modules.module5_ai_explanations.rag.embeddings import (
    EmbeddingService,
    get_embedding_service,
)


VECTOR_SIZE = 384


class RetrievalServiceError(Exception):
    """Raised when vector storage or retrieval fails."""


class FinancialKnowledgeStore:
    """Persistent vector storage and semantic retrieval for financial documents."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        client: Any = None,
    ):
        self.embedding_service = (
            embedding_service or get_embedding_service()
        )

        if client is not None:
            self.client = client
        else:
            try:
                storage_path = Path(settings.QDRANT_PATH)
                storage_path.mkdir(parents=True, exist_ok=True)

                self.client = QdrantClient(path=str(storage_path))
            except Exception as exc:
                raise RetrievalServiceError(
                    "Unable to initialize the Qdrant database."
                ) from exc

        self.collection_name = settings.QDRANT_COLLECTION
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Create the collection if it does not already exist."""

        try:
            if not self.client.collection_exists(self.collection_name):
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=VECTOR_SIZE,
                        distance=models.Distance.COSINE,
                    ),
                )
        except Exception as exc:
            raise RetrievalServiceError(
                "Unable to initialize the financial knowledge collection."
            ) from exc

    @staticmethod
    def _point_id(chunk: dict[str, Any]) -> str:
        """Generate a stable ID so re-ingesting a chunk replaces it."""

        identity = "|".join(
            [
                str(chunk.get("source", "")),
                str(chunk.get("page", "")),
                str(chunk.get("chunk_index", "")),
                str(chunk.get("text", "")),
            ]
        )

        return str(uuid5(NAMESPACE_URL, identity))

    def index_chunks(self, chunks: list[dict[str, Any]]) -> int:
        """Embed and persist document chunks in Qdrant."""

        if not chunks:
            return 0

        texts = [chunk.get("text") for chunk in chunks]

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every chunk must contain non-empty text.")

        try:
            vectors = self.embedding_service.embed_texts(texts)

            points = []

            for chunk, vector in zip(chunks, vectors):
                payload = {
                    "text": chunk["text"],
                    "source": chunk.get("source"),
                    "page": chunk.get("page"),
                    "file_type": chunk.get("file_type"),
                    "chunk_index": chunk.get("chunk_index"),
                }

                points.append(
                    models.PointStruct(
                        id=self._point_id(chunk),
                        vector=vector,
                        payload=payload,
                    )
                )

            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )

            return len(points)

        except ValueError:
            raise
        except Exception as exc:
            raise RetrievalServiceError(
                "Unable to index financial document chunks."
            ) from exc

    def search(
        self,
        query: str,
        limit: int = 5,
        score_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the most relevant financial document chunks."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must be non-empty.")

        if limit <= 0:
            raise ValueError("Search limit must be greater than zero.")

        if score_threshold is not None and not -1 <= score_threshold <= 1:
            raise ValueError("Score threshold must be between -1 and 1.")

        try:
            query_vector = self.embedding_service.embed_query(query)

            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=limit,
                score_threshold=score_threshold,
                with_payload=True,
            ).points

            return [
                {
                    "text": result.payload.get("text", ""),
                    "source": result.payload.get("source"),
                    "page": result.payload.get("page"),
                    "file_type": result.payload.get("file_type"),
                    "chunk_index": result.payload.get("chunk_index"),
                    "score": result.score,
                }
                for result in results
            ]

        except ValueError:
            raise
        except Exception as exc:
            raise RetrievalServiceError(
                "Unable to retrieve financial knowledge."
            ) from exc

    def close(self) -> None:
        """Close the local Qdrant client."""

        self.client.close()


@lru_cache(maxsize=1)
def get_knowledge_store() -> FinancialKnowledgeStore:
    """Return the shared financial knowledge store."""

    return FinancialKnowledgeStore()
