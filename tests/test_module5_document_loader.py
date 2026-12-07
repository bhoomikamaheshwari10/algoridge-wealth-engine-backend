
import pytest

from app.modules.module5_ai_explanations.rag import document_loader
from app.modules.module5_ai_explanations.rag.document_loader import (
    load_document,
    DocumentLoadError,
)


def test_load_txt_document(tmp_path):
    file = tmp_path / "finance.txt"
    file.write_text("Diversification helps manage portfolio risk.", encoding="utf-8")

    result = load_document(str(file))

    assert len(result) == 1
    assert result[0]["text"] == "Diversification helps manage portfolio risk."
    assert result[0]["source"] == "finance.txt"
    assert result[0]["page"] is None
    assert result[0]["file_type"] == "txt"


def test_load_pdf_document(tmp_path, monkeypatch):
    file = tmp_path / "finance.pdf"
    file.write_bytes(b"fake pdf")

    class FakePage:
        def extract_text(self):
            return "Annualized volatility measures historical variation."

    class FakeReader:
        is_encrypted = False
        pages = [FakePage(), FakePage()]

    monkeypatch.setattr(document_loader, "PdfReader", lambda path: FakeReader())

    result = load_document(str(file))

    assert len(result) == 2
    assert result[0]["page"] == 1
    assert result[1]["page"] == 2
    assert result[0]["source"] == "finance.pdf"
    assert result[0]["file_type"] == "pdf"


def test_skip_empty_pdf_pages(tmp_path, monkeypatch):
    file = tmp_path / "finance.pdf"
    file.write_bytes(b"fake pdf")

    class EmptyPage:
        def extract_text(self):
            return ""

    class ValidPage:
        def extract_text(self):
            return "Financial reference text."

    class FakeReader:
        is_encrypted = False
        pages = [EmptyPage(), ValidPage()]

    monkeypatch.setattr(document_loader, "PdfReader", lambda path: FakeReader())

    result = load_document(str(file))

    assert len(result) == 1
    assert result[0]["page"] == 2


def test_reject_missing_document(tmp_path):
    file = tmp_path / "missing.txt"

    with pytest.raises(DocumentLoadError, match="does not exist"):
        load_document(str(file))


def test_reject_unsupported_format(tmp_path):
    file = tmp_path / "finance.docx"
    file.write_text("Financial content", encoding="utf-8")

    with pytest.raises(DocumentLoadError, match="Unsupported"):
        load_document(str(file))


def test_reject_empty_txt_document(tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("", encoding="utf-8")

    with pytest.raises(DocumentLoadError, match="no readable text"):
        load_document(str(file))


def test_reject_encrypted_pdf(tmp_path, monkeypatch):
    file = tmp_path / "encrypted.pdf"
    file.write_bytes(b"fake pdf")

    class FakeReader:
        is_encrypted = True

    monkeypatch.setattr(document_loader, "PdfReader", lambda path: FakeReader())

    with pytest.raises(DocumentLoadError, match="Encrypted"):
        load_document(str(file))


def test_reject_pdf_without_extractable_text(tmp_path, monkeypatch):
    file = tmp_path / "image_only.pdf"
    file.write_bytes(b"fake pdf")

    class EmptyPage:
        def extract_text(self):
            return None

    class FakeReader:
        is_encrypted = False
        pages = [EmptyPage()]

    monkeypatch.setattr(document_loader, "PdfReader", lambda path: FakeReader())

    with pytest.raises(DocumentLoadError, match="no extractable text"):
        load_document(str(file))
