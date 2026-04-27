"""
Local PDF text extraction.
Tries unstructured first (better quality), falls back to pypdf.
"""
import os
from pathlib import Path
from typing import Iterator
from dataclasses import dataclass

from config import PDF_INPUT_DIR, SUPPORTED_EXTENSIONS


@dataclass
class RawDocument:
    content: str
    metadata: dict  # source, filename, page_count, file_size_kb


def extract_pdf_text(file_path: Path) -> str:
    """Extracts text from a PDF. Tries unstructured, falls back to pypdf."""
    try:
        from unstructured.partition.pdf import partition_pdf
        elements = partition_pdf(filename=str(file_path))
        return "\n\n".join(str(el) for el in elements if str(el).strip())
    except Exception:
        pass

    # fallback: pypdf
    from pypdf import PdfReader
    reader = PdfReader(str(file_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text.strip())
    return "\n\n".join(pages)


def clean_text(text: str) -> str:
    """Removes common noise: double spaces, excessive line breaks, invalid characters."""
    import re
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'[^\x00-\x7F\u00C0-\u024F\u00A0-\u00FF]', '', text)
    return text.strip()


def load_pdfs_from_dir(input_dir: str = PDF_INPUT_DIR) -> Iterator[RawDocument]:
    """Iterates over all PDFs in a directory and yields extracted documents."""
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Directory not found: {input_dir}")

    pdf_files = [
        f for f in input_path.rglob("*")
        if f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not pdf_files:
        print(f"[warning] No PDFs found in: {input_dir}")
        return

    for pdf_file in pdf_files:
        try:
            raw_text = extract_pdf_text(pdf_file)
            clean = clean_text(raw_text)

            if len(clean) < 100:
                print(f"[warning] PDF too short or empty: {pdf_file.name}")
                continue

            yield RawDocument(
                content=clean,
                metadata={
                    "source": "local_pdf",
                    "filename": pdf_file.name,
                    "filepath": str(pdf_file),
                    "file_size_kb": round(pdf_file.stat().st_size / 1024, 1),
                }
            )
            print(f"[ok] Extracted: {pdf_file.name} ({len(clean)} chars)")

        except Exception as e:
            print(f"[error] Failed to process {pdf_file.name}: {e}")
