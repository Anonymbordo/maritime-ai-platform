"""Kaynak bulma başarımı: doğru bölüm ilk k sonuç içinde mi? (hit@1, hit@3, MRR)

python -m teknik_asistan.evaluate [--no-emb]
"""
import argparse
import json
from pathlib import Path

from .rag import Retriever


def evaluate(retriever: Retriever, eval_path: Path, k: int = 3, verbose: bool = True) -> dict:
    items = json.loads(eval_path.read_text(encoding="utf-8"))
    hit1 = hitk = 0
    rr = 0.0
    for it in items:
        hits = retriever.search(it["q"], k=10)
        rank = None
        for pos, (c, _) in enumerate(hits):
            if c.doc == it["doc"] and it["section"].lower() in c.section.lower():
                rank = pos + 1
                break
        hit1 += rank == 1
        hitk += rank is not None and rank <= k
        rr += 1 / rank if rank else 0
        if verbose:
            mark = "OK " if rank and rank <= k else "XX "
            print(f"{mark} rank={rank}  {it['q']}")
    n = len(items)
    res = {"n": n, "hit@1": hit1 / n, f"hit@{k}": hitk / n, "mrr": rr / n}
    print(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-emb", action="store_true")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    r = Retriever.load(use_embeddings=not a.no_emb)
    evaluate(r, Path(__file__).parent / "eval_set.json", k=a.k)


if __name__ == "__main__":
    main()
