
from typing import Any


def chunk_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[dict[str, Any]]:
    """
    Split extracted documents into overlapping text chunks.

    Metadata from the original document is preserved.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    chunks = []
    step = chunk_size - chunk_overlap

    for document in documents:
        text = document.get("text", "").strip()

        if not text:
            continue

        for start in range(0, len(text), step):
            chunk_text = text[start:start + chunk_size].strip()

            if not chunk_text:
                continue

            chunks.append(
                {
                    "text": chunk_text,
                    "source": document.get("source"),
                    "page": document.get("page"),
                    "file_type": document.get("file_type"),
                    "chunk_index": len(chunks),
                }
            )

    return chunks
