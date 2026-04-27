"""
Interface pública do Módulo 1.

Esta é a única função que o Módulo 2 precisa importar:

    from src.retriever import buscar

    resultados = buscar("como solicitar reembolso?", top_k=5)
"""
from typing import Optional

from src.embeddings.openai_embedder import embed_texts
from src.vectordb.supabase_client import search


def buscar(
    query: str,
    top_k: int = 5,
    threshold: float = 0.7,
    filtro_fonte: Optional[str] = None,
) -> list[dict]:
    """
    Busca os trechos mais relevantes para uma query em linguagem natural.

    Args:
        query:        pergunta ou texto da busca
        top_k:        número máximo de resultados (padrão: 5)
        threshold:    score mínimo de similaridade 0–1 (padrão: 0.7)
        filtro_fonte: filtra por fonte — "local_pdf" | "google_drive" | None

    Returns:
        Lista de dicts ordenada por relevância:
        [
            {
                "content":    "trecho do documento...",
                "similarity": 0.92,
                "metadata": {
                    "filename":    "manual_rh.pdf",
                    "source":      "local_pdf",
                    "chunk_index": 3,
                    ...
                }
            },
            ...
        ]

    Exemplo de uso no Módulo 2:
        contexto = buscar("política de férias", top_k=3)
        trechos  = [r["content"] for r in contexto]
        prompt   = f"Responda com base nos trechos:\\n{'---'.join(trechos)}"
    """
    filter_meta = {"source": filtro_fonte} if filtro_fonte else None

    [query_embedding] = embed_texts([query])

    results = search(
        query_embedding=query_embedding,
        top_k=top_k,
        threshold=threshold,
        filter_metadata=filter_meta,
    )

    return results
