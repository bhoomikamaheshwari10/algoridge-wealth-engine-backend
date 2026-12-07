
from pathlib import Path
from typing import Any

from pypdf import PdfReader


class DocumentLoadError(Exception):
    """Raised when a financial reference document cannot be loaded."""


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def load_document(file_path: str) -> list[dict[str, Any]]:
    """
    Load a PDF or TXT document.

    Returns text with source metadata so later RAG stages
    can preserve document and page references.
    """

    path = Path(file_path)

    if not path.exists():
        raise DocumentLoadError("Document does not exist.")

    if not path.is_file():
        raise DocumentLoadError("The supplied path is not a file.")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(
            f"Unsupported document format: {extension}"
        )

    try:
        if extension == ".txt":
            return _load_text_file(path)

        return _load_pdf_file(path)

    except DocumentLoadError:
        raise

    except Exception as exc:
        raise DocumentLoadError(
            "Unable to read the supplied document."
        ) from exc


def _load_text_file(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()

    if not text:
        raise DocumentLoadError("Document contains no readable text.")

    return [
        {
            "text": text,
            "source": path.name,
            "page": None,
            "file_type": "txt",
        }
    ]


def _load_pdf_file(path: Path) -> list[dict[str, Any]]:
    reader = PdfReader(str(path))

    if reader.is_encrypted:
        raise DocumentLoadError(
            "Encrypted PDF documents are not supported."
        )

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()

        if not text:
            continue

        documents.append(
            {
                "text": text,
                "source": path.name,
                "page": page_number,
                "file_type": "pdf",
            }
        )

    if not documents:
        raise DocumentLoadError(
            "PDF contains no extractable text."
        )

    return documents
