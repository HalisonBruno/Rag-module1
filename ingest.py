"""
Script principal de ingestão.

Uso:
    # Ingerir PDFs locais
    python ingest.py --source local

    # Ingerir do Google Drive
    python ingest.py --source drive --folder-id SEU_FOLDER_ID

    # Ingerir ambas as fontes
    python ingest.py --source all --folder-id SEU_FOLDER_ID

    # Reindexar (apaga antes de reinserir)
    python ingest.py --source local --reindex
"""
import argparse
import sys
from pathlib import Path

# garante que o diretório raiz está no path
sys.path.insert(0, str(Path(__file__).parent))

from src.ingestion.pdf_loader import load_pdfs_from_dir
from src.ingestion.drive_loader import load_pdfs_from_drive
from src.ingestion.chunker import chunk_documents
from src.embeddings.openai_embedder import embed_chunks_batched
from src.vectordb.supabase_client import insert_chunks, delete_by_source, get_stats


def ingest_local(reindex: bool = False) -> int:
    if reindex:
        deleted = delete_by_source("local_pdf")
        print(f"[reindex] {deleted} chunks removidos (local_pdf)")

    print("\n--- Carregando PDFs locais ---")
    docs = list(load_pdfs_from_dir())
    if not docs:
        print("[aviso] Nenhum documento encontrado.")
        return 0

    print(f"\n--- Chunking ({len(docs)} docs) ---")
    chunks = chunk_documents(docs)
    print(f"Total: {len(chunks)} chunks")

    print("\n--- Gerando embeddings ---")
    chunks_with_embeddings = list(embed_chunks_batched(chunks))

    print("\n--- Inserindo no Supabase ---")
    inserted = insert_chunks(chunks_with_embeddings)
    print(f"[ok] {inserted} chunks inseridos")
    return inserted


def ingest_drive(folder_id: str, reindex: bool = False) -> int:
    if reindex:
        deleted = delete_by_source("google_drive")
        print(f"[reindex] {deleted} chunks removidos (google_drive)")

    print(f"\n--- Carregando do Google Drive (folder: {folder_id}) ---")
    docs = list(load_pdfs_from_drive(folder_id))
    if not docs:
        print("[aviso] Nenhum documento encontrado.")
        return 0

    print(f"\n--- Chunking ({len(docs)} docs) ---")
    chunks = chunk_documents(docs)
    print(f"Total: {len(chunks)} chunks")

    print("\n--- Gerando embeddings ---")
    chunks_with_embeddings = list(embed_chunks_batched(chunks))

    print("\n--- Inserindo no Supabase ---")
    inserted = insert_chunks(chunks_with_embeddings)
    print(f"[ok] {inserted} chunks inseridos")
    return inserted


def main():
    parser = argparse.ArgumentParser(description="Ingestão de documentos para RAG")
    parser.add_argument(
        "--source",
        choices=["local", "drive", "all"],
        default="local",
        help="Fonte dos documentos",
    )
    parser.add_argument(
        "--folder-id",
        type=str,
        help="ID da pasta no Google Drive (obrigatório se --source=drive ou all)",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Apaga chunks existentes antes de reinserir",
    )
    args = parser.parse_args()

    total = 0

    if args.source in ("local", "all"):
        total += ingest_local(reindex=args.reindex)

    if args.source in ("drive", "all"):
        if not args.folder_id:
            print("[erro] --folder-id é obrigatório para ingestão do Drive")
            sys.exit(1)
        total += ingest_drive(args.folder_id, reindex=args.reindex)

    print("\n--- Resumo do índice ---")
    stats = get_stats()
    print(f"Total no banco: {stats['total_chunks']} chunks")
    for src, count in stats["by_source"].items():
        print(f"  {src}: {count}")
    print(f"\nIngestão concluída. {total} chunks adicionados nesta execução.")


if __name__ == "__main__":
    main()
