
import pytest

from app.modules.module5_ai_explanations.rag.chunking import (
    chunk_documents,
)


def test_splits_document_into_chunks():
    documents = [
        {
            "text": "A" * 2500,
            "source": "finance.txt",
            "page": None,
            "file_type": "txt",
        }
    ]

    chunks = chunk_documents(
        documents,
        chunk_size=1000,
        chunk_overlap=100,
    )

    assert len(chunks) == 3
    assert len(chunks[0]["text"]) == 1000
    assert len(chunks[1]["text"]) == 1000
    assert len(chunks[2]["text"]) == 700


def test_preserves_document_metadata():
    documents = [
        {
            "text": "Financial risk information.",
            "source": "risk.pdf",
            "page": 5,
            "file_type": "pdf",
        }
    ]

    chunks = chunk_documents(documents)

    assert chunks[0]["source"] == "risk.pdf"
    assert chunks[0]["page"] == 5
    assert chunks[0]["file_type"] == "pdf"
    assert chunks[0]["chunk_index"] == 0


def test_applies_overlap():
    text = "0123456789" * 10

    chunks = chunk_documents(
        [{"text": text}],
        chunk_size=40,
        chunk_overlap=10,
    )

    assert chunks[0]["text"][-10:] == chunks[1]["text"][:10]


def test_skips_empty_documents():
    documents = [
        {"text": ""},
        {"text": "   "},
    ]

    assert chunk_documents(documents) == []


def test_rejects_invalid_chunk_size():
    with pytest.raises(ValueError, match="greater than zero"):
        chunk_documents([], chunk_size=0)


def test_rejects_negative_overlap():
    with pytest.raises(ValueError, match="cannot be negative"):
        chunk_documents([], chunk_overlap=-1)


def test_rejects_overlap_equal_to_chunk_size():
    with pytest.raises(ValueError, match="smaller than chunk_size"):
        chunk_documents([], chunk_size=100, chunk_overlap=100)


def test_handles_multiple_documents():
    documents = [
        {"text": "First financial document.", "source": "first.txt"},
        {"text": "Second financial document.", "source": "second.txt"},
    ]

    chunks = chunk_documents(documents)

    assert len(chunks) == 2
    assert chunks[0]["source"] == "first.txt"
    assert chunks[1]["source"] == "second.txt"
    assert chunks[0]["chunk_index"] == 0
    assert chunks[1]["chunk_index"] == 1
