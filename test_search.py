"""
Tests the Module 1 search function.

Usage:
    python test_search.py "how to request an expense reimbursement?"
    python test_search.py "vacation policy" --top-k 3
    python test_search.py "onboarding manual" --fonte local_pdf
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.retriever import search


def main():
    parser = argparse.ArgumentParser(description="Test RAG search")
    parser.add_argument("query", type=str, help="Search query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--fonte", type=str, default=None,
                        help="local_pdf | google_drive")
    args = parser.parse_args()

    print(f"\nQuery: \"{args.query}\"")
    print(f"top_k={args.top_k}  threshold={args.threshold}  source={args.fonte or 'all'}")
    print("-" * 60)

    results = search(
        query=args.query,
        top_k=args.top_k,
        threshold=args.threshold,
        source_filter=args.fonte,
    )

    if not results:
        print("[no results] Try lowering the threshold or re-indexing your documents.")
        return

    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        sim = r.get("similarity", 0)
        print(f"\n[{i}] score: {sim:.3f} | {meta.get('filename', '?')} "
              f"(chunk {meta.get('chunk_index', '?')}/{meta.get('chunk_total', '?')})")
        print(f"     source: {meta.get('source', '?')}")
        print(f"     excerpt: {r['content'][:300]}...")


if __name__ == "__main__":
    main()
