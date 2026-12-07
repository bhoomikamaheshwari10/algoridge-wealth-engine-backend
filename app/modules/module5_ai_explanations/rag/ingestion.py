
from pathlib import Path

from app.modules.module5_ai_explanations.rag.document_loader import (
    DocumentLoadError,
    load_document,
)
from app.modules.module5_ai_explanations.rag.chunking import (
    chunk_documents,
)
from app.modules.module5_ai_explanations.rag.retrieval import (
    FinancialKnowledgeStore,
    get_knowledge_store,
)


class DocumentIngestionError(Exception):
    """Raised when financial document ingestion fails."""


MAX_DOCUMENT_SIZE_BYTES = 20 * 1024 * 1024


def ingest_document(
    file_path: str,
    knowledge_store: FinancialKnowledgeStore | None = None,
) -> dict:
    """
    Load, chunk, embed, and index a financial reference document.

    The document is stored in the shared financial knowledge collection.
    """

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise DocumentIngestionError("Document does not exist.")

    if path.stat().st_size > MAX_DOCUMENT_SIZE_BYTES:
        raise DocumentIngestionError(
            "Document exceeds the maximum allowed size of 20 MB."
        )

    store = knowledge_store or get_knowledge_store()

    try:
        documents = load_document(str(path))

        chunks = chunk_documents(
            documents,
            chunk_size=1000,
            chunk_overlap=150,
        )

        if not chunks:
            raise DocumentIngestionError(
                "Document did not produce any readable chunks."
            )

        indexed_count = store.index_chunks(chunks)

        return {
            "source": path.name,
            "pages_processed": len(documents),
            "chunks_created": len(chunks),
            "chunks_indexed": indexed_count,
            "status": "completed",
        }

    except DocumentIngestionError:
        raise

    except (DocumentLoadError, ValueError) as exc:
        raise DocumentIngestionError(
            "Unable to process the financial document."
        ) from exc

    except Exception as exc:
        raise DocumentIngestionError(
            "Financial document ingestion failed."
        ) from exc
