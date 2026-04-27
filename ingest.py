"""
Main ingestion script.

Usage:
    # Ingest local PDFs
    python ingest.py --source local

    # Ingest from Google Drive
    python ingest.py --source drive --folder-id YOUR_FOLDER_ID

    # Ingest both sources
    python ingest.py --source all --folder-id YOUR_FOLDER_ID

    # Re-index (deletes existing chunks before reinserting)
    python ingest.py --source local --reindex
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.ingestion.pdf_loader import load_pdfs_from_dir
from src.ingestion.drive_loader import load_pdfs_from_drive
from src.ingestion.chunker import chunk_documents
from src.embeddings.openai_embedder import embed_chunks_batched
from src.vectordb.supabase_client import insert_chunks, delete_by_source, get_stats


def ingest_local(reindex: bool = False) -> int:
    if reindex:
        deleted = delete_by_source("local_pdf")
        print(f"[reindex] {deleted} chunks removed (local_pdf)")

    print("\n--- Loading local PDFs ---")
    docs = list(load_pdfs_from_dir())
    if not docs:
        print("[warning] No documents found.")
        return 0

    print(f"\n--- Chunking ({len(docs)} docs) ---")
    chunks = chunk_documents(docs)
    print(f"Total: {len(chunks)} chunks")

    print("\n--- Generating embeddings ---")
    chunks_with_embeddings = list(embed_chunks_batched(chunks))

    print("\n--- Inserting into Supabase ---")
    inserted = insert_chunks(chunks_with_embeddings)
    print(f"[ok] {inserted} chunks inserted")
    return inserted


def ingest_drive(folder_id: str, reindex: bool = False) -> int:
    if reindex:
        deleted = delete_by_source("google_drive")
        print(f"[reindex] {deleted} chunks removed (google_drive)")

    print(f"\n--- Loading from Google Drive (folder: {folder_id}) ---")
    docs = list(load_pdfs_from_drive(folder_id))
    if not docs:
        print("[warning] No documents found.")
        return 0

    print(f"\n--- Chunking ({len(docs)} docs) ---")
    chunks = chunk_documents(docs)
    print(f"Total: {len(chunks)} chunks")

    print("\n--- Generating embeddings ---")
    chunks_with_embeddings = list(embed_chunks_batched(chunks))

    print("\n--- Inserting into Supabase ---")
    inserted = insert_chunks(chunks_with_embeddings)
    print(f"[ok] {inserted} chunks inserted")
    return inserted


def main():
    parser = argparse.ArgumentParser(description="Document ingestion for RAG")
    parser.add_argument(
        "--source",
        choices=["local", "drive", "all"],
        default="local",
        help="Document source",
    )
    parser.add_argument(
        "--folder-id",
        type=str,
        help="Google Drive folder ID (required if --source=drive or all)",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Delete existing chunks before reinserting",
    )
    args = parser.parse_args()

    total = 0

    if args.source in ("local", "all"):
        total += ingest_local(reindex=args.reindex)

    if args.source in ("drive", "all"):
        if not args.folder_id:
            print("[error] --folder-id is required for Drive ingestion")
            sys.exit(1)
        total += ingest_drive(args.folder_id, reindex=args.reindex)

    print("\n--- Index summary ---")
    stats = get_stats()
    print(f"Total in database: {stats['total_chunks']} chunks")
    for src, count in stats["by_source"].items():
        print(f"  {src}: {count}")
    print(f"\nIngestion complete. {total} chunks added in this run.")


if __name__ == "__main__":
    main()
