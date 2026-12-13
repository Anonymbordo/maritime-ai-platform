"""Dokümanları indeksler: python -m teknik_asistan.ingest [--no-emb]"""
import argparse

from .rag import DOCS_DIR, INDEX_DIR, build_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-emb", action="store_true", help="sadece BM25 (model indirmeden)")
    a = ap.parse_args()
    r = build_index(DOCS_DIR, INDEX_DIR, use_embeddings=not a.no_emb)
    print(f"{len(r.chunks)} parça indekslendi -> {INDEX_DIR} (embedding: {'var' if r.emb is not None else 'yok'})")


if __name__ == "__main__":
    main()
