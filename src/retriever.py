"""
Public interface for Module 1.

This is the only function Module 2 needs to import:

    from src.retriever import search

    results = search("how to request a reimbursement?", top_k=5)
"""
from typing import Optional

from src.embeddings.openai_embedder import embed_texts
from src.vectordb.supabase_client import search as _search


def search(
    query: str,
    top_k: int = 5,
    threshold: float = 0.7,
    source_filter: Optional[str] = None,
) -> list[dict]:
    """
    Searches for the most relevant chunks for a natural language query.

    Args:
        query:         question or search text
        top_k:         maximum number of results (default: 5)
        threshold:     minimum similarity score 0–1 (default: 0.7)
        source_filter: filter by source — "local_pdf" | "google_drive" | None

    Returns:
        List of dicts sorted by relevance:
        [
            {
                "content":    "document excerpt...",
                "similarity": 0.92,
                "metadata": {
                    "filename":    "manual.pdf",
                    "source":      "local_pdf",
                    "chunk_index": 3,
                    ...
                }
            },
            ...
        ]

    Usage in Module 2:
        context = search("vacation policy", top_k=3)
        chunks  = [r["content"] for r in context]
        prompt  = f"Answer based on the following excerpts:\\n{'---'.join(chunks)}"
    """
    filter_meta = {"source": source_filter} if source_filter else None

    [query_embedding] = embed_texts([query])

    return _search(
        query_embedding=query_embedding,
        top_k=top_k,
        threshold=threshold,
        filter_metadata=filter_meta,
    )
