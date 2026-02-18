import io

from pypdf import PdfReader
import pdfplumber
from docx import Document


def parse_document(uploaded_file) -> str:
    """
    Accept a Streamlit UploadedFile object.
    Return extracted plain text as a single string.
    """
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.read()

    if name.endswith(".txt"):
        return raw_bytes.decode("utf-8", errors="replace")

    if name.endswith(".pdf"):
        return _parse_pdf(raw_bytes)

    if name.endswith(".docx"):
        return _parse_docx(raw_bytes)

    raise ValueError(f"Unsupported file type: {uploaded_file.name}")


def _parse_pdf(raw_bytes: bytes) -> str:
    """Try pypdf first; fall back to pdfplumber for complex layouts."""
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
        if len(text) > 100:
            return text
    except Exception:
        pass

    with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
        pages = [p.extract_text() or "" for p in pdf.pages]
    return "\n".join(pages)


def _parse_docx(raw_bytes: bytes) -> str:
    doc = Document(io.BytesIO(raw_bytes))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
