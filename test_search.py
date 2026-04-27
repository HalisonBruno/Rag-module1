"""
Testa a função de busca do Módulo 1.

Uso:
    python test_search.py "como solicitar reembolso de despesas?"
    python test_search.py "política de férias" --top-k 3
    python test_search.py "manual onboarding" --fonte local_pdf
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.retriever import buscar


def main():
    parser = argparse.ArgumentParser(description="Testa a busca RAG")
    parser.add_argument("query", type=str, help="Pergunta para buscar")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--fonte", type=str, default=None,
                        help="local_pdf | google_drive")
    args = parser.parse_args()

    print(f"\nQuery: \"{args.query}\"")
    print(f"top_k={args.top_k}  threshold={args.threshold}  fonte={args.fonte or 'todas'}")
    print("-" * 60)

    resultados = buscar(
        query=args.query,
        top_k=args.top_k,
        threshold=args.threshold,
        filtro_fonte=args.fonte,
    )

    if not resultados:
        print("[nenhum resultado] Tente reduzir o threshold ou reindexar os documentos.")
        return

    for i, r in enumerate(resultados, 1):
        meta = r.get("metadata", {})
        sim = r.get("similarity", 0)
        print(f"\n[{i}] score: {sim:.3f} | {meta.get('filename', '?')} "
              f"(chunk {meta.get('chunk_index', '?')}/{meta.get('chunk_total', '?')})")
        print(f"     fonte: {meta.get('source', '?')}")
        print(f"     trecho: {r['content'][:300]}...")


if __name__ == "__main__":
    main()
