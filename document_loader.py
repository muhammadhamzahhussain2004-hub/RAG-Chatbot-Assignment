from io import BytesIO
from pathlib import Path
from pypdf import PdfReader

def load_uploaded_file(filename: str, content: bytes) -> list[dict]:
    """Return extracted pages as [{'text': ..., 'page': int|None}]."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise ValueError("This PDF is password protected and could not be opened.") from exc
        pages = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"text": text, "page": page_number})
        if not pages:
            raise ValueError("No extractable text found. Scanned/image-only PDFs need OCR, which is not included in this version.")
        return pages
    if suffix == ".txt":
        try:
            text = content.decode("utf-8-sig").strip()
        except UnicodeDecodeError:
            text = content.decode("latin-1").strip()
        if not text:
            raise ValueError("The TXT file is empty.")
        return [{"text": text, "page": None}]
    raise ValueError("Unsupported file type. Please upload a PDF or TXT file.")
