"""
Cliente Supabase para armazenamento e busca vetorial.
Usa pgvector para busca por similaridade coseno.
"""
from typing import Optional

from supabase import create_client, Client

from config import SUPABASE_URL, SUPABASE_SERVICE_KEY, VECTOR_TABLE, EMBEDDING_DIMENSIONS
from src.ingestion.chunker import Chunk


def get_client() -> Client:
    return create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)


SETUP_SQL = f"""
create extension if not exists vector;

create table if not exists {VECTOR_TABLE} (
    id          bigserial primary key,
    content     text        not null,
    embedding   vector({EMBEDDING_DIMENSIONS}),
    metadata    jsonb       default '{{}}'::jsonb,
    created_at  timestamptz default now()
);

create index if not exists {VECTOR_TABLE}_embedding_idx
    on {VECTOR_TABLE}
    using hnsw (embedding vector_cosine_ops)
    with (m = 16, ef_construction = 64);

create or replace function search_documents(
    query_embedding vector({EMBEDDING_DIMENSIONS}),
    match_threshold float default 0.7,
    match_count     int   default 5
)
returns table (
    id        bigint,
    content   text,
    metadata  jsonb,
    similarity float
)
language sql stable
as $$
    select
        id,
        content,
        metadata,
        1 - (embedding <=> query_embedding) as similarity
    from {VECTOR_TABLE}
    where 1 - (embedding <=> query_embedding) > match_threshold
    order by similarity desc
    limit match_count;
$$;
"""


def insert_chunks(chunks_with_embeddings: list[tuple[Chunk, list[float]]]) -> int:
    client = get_client()
    rows = []

    for chunk, embedding in chunks_with_embeddings:
        rows.append({
            "content": chunk.content,
            "embedding": embedding,
            "metadata": chunk.metadata,
        })

    BATCH = 50
    total_inserted = 0

    for i in range(0, len(rows), BATCH):
        batch = rows[i : i + BATCH]
        result = client.table(VECTOR_TABLE).insert(batch).execute()
        total_inserted += len(result.data)

    return total_inserted


def search(
    query_embedding: list[float],
    top_k: int = 5,
    threshold: float = 0.7,
    filter_metadata: Optional[dict] = None,
) -> list[dict]:
    client = get_client()

    response = client.rpc(
        "search_documents",
        {
            "query_embedding": query_embedding,
            "match_threshold": threshold,
            "match_count": top_k,
        },
    ).execute()

    results = response.data or []

    if filter_metadata:
        filtered = []
        for row in results:
            meta = row.get("metadata", {})
            if all(meta.get(k) == v for k, v in filter_metadata.items()):
                filtered.append(row)
        return filtered

    return results


def delete_by_source(source: str) -> int:
    client = get_client()
    result = (
        client.table(VECTOR_TABLE)
        .delete()
        .eq("metadata->>source", source)
        .execute()
    )
    return len(result.data)


def get_stats() -> dict:
    client = get_client()
    result = client.table(VECTOR_TABLE).select("id, metadata", count="exact").execute()
    total = result.count or 0

    sources = {}
    for row in result.data:
        src = row.get("metadata", {}).get("source", "unknown")
        sources[src] = sources.get(src, 0) + 1

    return {"total_chunks": total, "by_source": sources}