"""
Text chunking for RAG.
Uses RecursiveCharacterTextSplitter with token counting via tiktoken.
"""
from dataclasses import dataclass
from typing import Iterator

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_MIN_LENGTH, EMBEDDING_MODEL
from src.ingestion.pdf_loader import RawDocument


@dataclass
class Chunk:
    content: str
    metadata: dict  # inherited from document + chunk_index, chunk_total, token_count


def count_tokens(text: str, model: str = "text-embedding-3-small") -> int:
    """Counts tokens in a text using the OpenAI tokenizer."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def build_splitter() -> RecursiveCharacterTextSplitter:
    """Creates the splitter with token-based counting."""
    try:
        enc = tiktoken.encoding_for_model(EMBEDDING_MODEL)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")

    def token_length(text: str) -> int:
        return len(enc.encode(text))

    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=token_length,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


_splitter = build_splitter()


def chunk_document(doc: RawDocument) -> Iterator[Chunk]:
    """
    Splits a RawDocument into chunks, discarding chunks that are too short.
    Each chunk inherits the metadata from the original document.
    """
    raw_chunks = _splitter.split_text(doc.content)
    valid_chunks = [c for c in raw_chunks if len(c.strip()) >= CHUNK_MIN_LENGTH]

    total = len(valid_chunks)
    for idx, text in enumerate(valid_chunks):
        yield Chunk(
            content=text.strip(),
            metadata={
                **doc.metadata,
                "chunk_index": idx,
                "chunk_total": total,
                "token_count": count_tokens(text),
            }
        )


def chunk_documents(docs: list[RawDocument]) -> list[Chunk]:
    """Chunks a list of documents and returns all chunks."""
    all_chunks = []
    for doc in docs:
        chunks = list(chunk_document(doc))
        all_chunks.extend(chunks)
        print(f"[chunking] {doc.metadata['filename']} → {len(chunks)} chunks")
    return all_chunks
