
import pytest

from app.modules.module5_ai_explanations.rag.ingestion import (
    DocumentIngestionError,
    ingest_document,
)
from app.modules.module5_ai_explanations.rag.retrieval import (
    FinancialKnowledgeStore,
)
from qdrant_client import QdrantClient


class FakeEmbeddingService:
    def embed_texts(self, texts):
        vectors = []

        for text in texts:
            vector = [0.0] * 384
            vector[0 if "risk" in text.lower() else 1] = 1.0
            vectors.append(vector)

        return vectors

    def embed_query(self, text):
        vector = [0.0] * 384
        vector[0 if "risk" in text.lower() else 1] = 1.0
        return vector


@pytest.fixture
def knowledge_store(tmp_path):
    client = QdrantClient(path=str(tmp_path / "ingestion_qdrant"))

    store = FinancialKnowledgeStore(
        embedding_service=FakeEmbeddingService(),
        client=client,
    )

    yield store

    store.close()


def test_ingest_text_document(tmp_path, knowledge_store):
    document = tmp_path / "financial_guide.txt"
    document.write_text(
        "Portfolio risk depends on volatility. " * 100,
        encoding="utf-8",
    )

    result = ingest_document(
        str(document),
        knowledge_store=knowledge_store,
    )

    assert result["status"] == "completed"
    assert result["source"] == "financial_guide.txt"
    assert result["chunks_created"] > 0
    assert result["chunks_indexed"] == result["chunks_created"]


def test_ingested_document_can_be_searched(tmp_path, knowledge_store):
    document = tmp_path / "risk_guide.txt"
    document.write_text(
        "Portfolio risk and volatility analysis. " * 40,
        encoding="utf-8",
    )

    ingest_document(str(document), knowledge_store)

    results = knowledge_store.search("portfolio risk")

    assert len(results) > 0
    assert results[0]["source"] == "risk_guide.txt"


def test_reingestion_does_not_duplicate_chunks(
    tmp_path,
    knowledge_store,
):
    document = tmp_path / "allocation.txt"
    document.write_text(
        "Asset allocation distributes portfolio exposure. " * 40,
        encoding="utf-8",
    )

    first = ingest_document(str(document), knowledge_store)
    second = ingest_document(str(document), knowledge_store)

    count = knowledge_store.client.count(
        collection_name=knowledge_store.collection_name,
        exact=True,
    )

    assert first["chunks_indexed"] == second["chunks_indexed"]
    assert count.count == first["chunks_created"]


def test_missing_document_is_rejected(tmp_path, knowledge_store):
    with pytest.raises(DocumentIngestionError):
        ingest_document(
            str(tmp_path / "missing.txt"),
            knowledge_store,
        )


def test_unsupported_document_type_is_rejected(
    tmp_path,
    knowledge_store,
):
    document = tmp_path / "guide.docx"
    document.write_text("Unsupported document", encoding="utf-8")

    with pytest.raises(DocumentIngestionError):
        ingest_document(str(document), knowledge_store)


def test_oversized_document_is_rejected(
    tmp_path,
    knowledge_store,
    monkeypatch,
):
    document = tmp_path / "large.txt"
    document.write_text("Financial document", encoding="utf-8")

    monkeypatch.setattr(
        "app.modules.module5_ai_explanations.rag.ingestion.MAX_DOCUMENT_SIZE_BYTES",
        10,
    )

    with pytest.raises(DocumentIngestionError):
        ingest_document(str(document), knowledge_store)


def test_empty_document_is_rejected(tmp_path, knowledge_store):
    document = tmp_path / "empty.txt"
    document.write_text("", encoding="utf-8")

    with pytest.raises(DocumentIngestionError):
        ingest_document(str(document), knowledge_store)


def test_indexing_failure_is_wrapped(tmp_path):
    document = tmp_path / "risk.txt"
    document.write_text("Portfolio risk information.", encoding="utf-8")

    class BrokenStore:
        def index_chunks(self, chunks):
            raise RuntimeError("Qdrant unavailable")

    with pytest.raises(DocumentIngestionError):
        ingest_document(str(document), BrokenStore())
