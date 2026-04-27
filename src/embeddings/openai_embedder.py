"""
Geração de embeddings via OpenAI text-embedding-3-small.
Processa em batches e tem retry automático em caso de rate limit.
"""
import time
from typing import Iterator

from openai import OpenAI

from config import OPENAI_API_KEY, EMBEDDING_MODEL, EMBEDDING_DIMENSIONS
from src.ingestion.chunker import Chunk

client = OpenAI(api_key=OPENAI_API_KEY)

BATCH_SIZE = 100        # máximo de textos por requisição
RETRY_ATTEMPTS = 3
RETRY_DELAY = 5         # segundos entre tentativas


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Gera embeddings para uma lista de textos.
    Retorna lista de vetores na mesma ordem.
    """
    for attempt in range(RETRY_ATTEMPTS):
        try:
            response = client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts,
                dimensions=EMBEDDING_DIMENSIONS,
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            if attempt < RETRY_ATTEMPTS - 1:
                wait = RETRY_DELAY * (attempt + 1)
                print(f"[retry] Tentativa {attempt + 1} falhou: {e}. Aguardando {wait}s...")
                time.sleep(wait)
            else:
                raise


def embed_chunks_batched(chunks: list[Chunk]) -> Iterator[tuple[Chunk, list[float]]]:
    """
    Gera embeddings para uma lista de Chunks em batches.
    Yield: (chunk, embedding_vector)
    """
    total = len(chunks)
    processed = 0

    for i in range(0, total, BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        texts = [c.content for c in batch]

        embeddings = embed_texts(texts)

        for chunk, vector in zip(batch, embeddings):
            yield chunk, vector

        processed += len(batch)
        print(f"[embedding] {processed}/{total} chunks processados")
        
        # pequena pausa entre batches para evitar rate limit
        if processed < total:
            time.sleep(0.5)
