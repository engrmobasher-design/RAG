from io import BytesIO
from pathlib import Path
from pypdf import PdfReader
from docx import Document

ALLOWED = {".pdf", ".docx", ".txt"}


def extract(filename: str, data: bytes):
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED:
        raise ValueError("Only PDF, DOCX and TXT files are supported.")
    if not data:
        raise ValueError("The uploaded file is empty.")
    try:
        if ext == ".pdf":
            reader = PdfReader(BytesIO(data), strict=False)
            if reader.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported.")
            pages = [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
        elif ext == ".docx":
            doc = Document(BytesIO(data))
            pieces = [p.text for p in doc.paragraphs]
            for table in doc.tables:
                for row in table.rows:
                    pieces.append(" | ".join(c.text for c in row.cells))
            pages = [(None, "\n".join(pieces))]
        else:
            pages = [(None, data.decode("utf-8-sig"))]
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Unable to read the document. It may be damaged or unsupported.") from exc
    pages = [(page, text.strip()) for page, text in pages if text.strip()]
    if not pages:
        raise ValueError("No extractable text found. Scanned PDFs require OCR, which is not included.")
    return pages
