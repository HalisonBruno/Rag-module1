"""
Extração de texto de PDFs locais.
Tenta unstructured primeiro (melhor qualidade), cai para pypdf como fallback.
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
    """Extrai texto de um PDF. Tenta unstructured, fallback para pypdf."""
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
    """Remove ruído comum: espaços duplos, quebras excessivas, caracteres inválidos."""
    import re
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'[^\x00-\x7F\u00C0-\u024F\u00A0-\u00FF]', '', text)
    return text.strip()


def load_pdfs_from_dir(input_dir: str = PDF_INPUT_DIR) -> Iterator[RawDocument]:
    """Itera sobre todos os PDFs do diretório e retorna documentos extraídos."""
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Diretório não encontrado: {input_dir}")

    pdf_files = [
        f for f in input_path.rglob("*")
        if f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not pdf_files:
        print(f"[aviso] Nenhum PDF encontrado em: {input_dir}")
        return

    for pdf_file in pdf_files:
        try:
            raw_text = extract_pdf_text(pdf_file)
            clean = clean_text(raw_text)

            if len(clean) < 100:
                print(f"[aviso] PDF muito curto ou vazio: {pdf_file.name}")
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
            print(f"[ok] Extraído: {pdf_file.name} ({len(clean)} chars)")

        except Exception as e:
            print(f"[erro] Falha ao processar {pdf_file.name}: {e}")
