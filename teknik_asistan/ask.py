"""Komut satırından soru: python -m teknik_asistan.ask "soru" [--no-llm]"""
import argparse

from .rag import Retriever, answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--no-emb", action="store_true")
    a = ap.parse_args()
    r = Retriever.load(use_embeddings=not a.no_emb)
    res = answer(r, a.query, k=a.k, use_llm=not a.no_llm)
    print(res["answer"], "\n\nKaynaklar:")
    for s in res["sources"]:
        print(f"  [{s['n']}] {s['doc']} / {s['section']}  (skor {s['score']})")


if __name__ == "__main__":
    main()
