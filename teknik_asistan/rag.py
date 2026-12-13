"""Hibrit arama (BM25 + çok dilli embedding) ve cevap üretimi.

- BM25 her zaman çalışır (internet/model gerektirmez).
- Embedding modeli (varsayılan: intfloat/multilingual-e5-small) yüklenebilirse
  BM25 ile Reciprocal Rank Fusion (RRF) üzerinden birleştirilir. Bu, Türkçe
  sorudan İngilizce dokümana gibi diller arası aramayı mümkün kılar.
- Cevap yerel LLM (Ollama) ile üretilir; LLM yoksa ilgili bölümler kaynaklı
  olarak döndürülür. Hiçbir veri dışarı çıkmaz.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).parent
DOCS_DIR = Path(os.getenv("TA_DOCS_DIR", ROOT / "docs"))
INDEX_DIR = Path(os.getenv("TA_INDEX_DIR", ROOT / "index"))
EMB_MODEL = os.getenv("TA_EMB_MODEL", "intfloat/multilingual-e5-small")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")

_TR_MAP = str.maketrans("İIŞĞÜÖÇ", "iışğüöç")


@dataclass
class Chunk:
    id: str
    doc: str
    section: str
    text: str


# ---------- parçalama ----------
def chunk_markdown(path: Path) -> list[Chunk]:
    """'## ' başlıklarına göre böler; her bölüm başlığıyla birlikte bir parça olur.
    Tablolar satır satır ayrı parçalara bölünür (parça numarası araması için)."""
    raw = path.read_text(encoding="utf-8")
    title = next((l[2:].strip() for l in raw.splitlines() if l.startswith("# ")), path.stem)
    parts = re.split(r"^## ", raw, flags=re.M)
    chunks: list[Chunk] = []
    head = parts[0]
    table_rows = [l for l in head.splitlines() if l.startswith("| ") and not l.startswith("|--")]
    if len(table_rows) > 1:
        header = table_rows[0]
        for i, row in enumerate(table_rows[1:]):
            if set(row.replace("|", "").strip()) <= {"-", " "}:
                continue
            chunks.append(Chunk(f"{path.name}#tablo{i}", path.name, "Parça tablosu",
                                f"{title}\n{header}\n{row}"))
    for p in parts[1:]:
        section, _, body = p.partition("\n")
        text = f"{title} — {section.strip()}\n{body.strip()}"
        chunks.append(Chunk(f"{path.name}#{section.strip()[:40]}", path.name, section.strip(), text))
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    out: list[Chunk] = []
    for p in sorted(docs_dir.glob("*.md")) + sorted(docs_dir.glob("*.txt")):
        out.extend(chunk_markdown(p))
    return out


# ---------- tokenizasyon ----------
def tokenize(text: str) -> list[str]:
    text = text.translate(_TR_MAP).lower()
    toks = re.findall(r"[a-z0-9çğıöşü]+(?:-[a-z0-9]+)*", text)
    out = []
    for t in toks:
        out.append(t)
        # kaba Türkçe kök: uzun kelimelerin ilk 5 harfi (ek farklılıklarını yumuşatır)
        if len(t) > 6 and not any(ch.isdigit() for ch in t):
            out.append(t[:5])
    return out


# ---------- indeks ----------
class Retriever:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray | None = None, emb_model=None):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        self.emb = embeddings
        self.emb_model = emb_model

    # -- kaydet / yükle --
    def save(self, index_dir: Path = INDEX_DIR):
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False, indent=1), encoding="utf-8")
        if self.emb is not None:
            np.save(index_dir / "emb.npy", self.emb)

    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR, use_embeddings: bool = True) -> "Retriever":
        chunks = [Chunk(**d) for d in json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))]
        emb, model = None, None
        if use_embeddings and (index_dir / "emb.npy").exists():
            model = load_emb_model()
            if model is not None:
                emb = np.load(index_dir / "emb.npy")
        return cls(chunks, emb, model)

    # -- arama --
    def search(self, query: str, k: int = 4, rrf_k: int = 60) -> list[tuple[Chunk, float]]:
        bm = self.bm25.get_scores(tokenize(query))
        rank_lists = [np.argsort(-bm)]
        if self.emb is not None and self.emb_model is not None:
            q = self.emb_model.encode([f"query: {query}"], normalize_embeddings=True)[0]
            rank_lists.append(np.argsort(-(self.emb @ q)))
        fused = np.zeros(len(self.chunks))
        for ranks in rank_lists:
            for pos, idx in enumerate(ranks):
                fused[idx] += 1.0 / (rrf_k + pos + 1)
        top = np.argsort(-fused)[:k]
        return [(self.chunks[i], float(fused[i])) for i in top]


def load_emb_model():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMB_MODEL)
    except Exception as e:  # model indirilemezse BM25 ile devam
        print(f"[uyarı] embedding modeli yüklenemedi ({type(e).__name__}); sadece BM25 kullanılacak.")
        return None


def build_index(docs_dir: Path = DOCS_DIR, index_dir: Path = INDEX_DIR, use_embeddings: bool = True) -> Retriever:
    chunks = load_chunks(docs_dir)
    emb, model = None, None
    if use_embeddings:
        model = load_emb_model()
        if model is not None:
            emb = model.encode([f"passage: {c.text}" for c in chunks], normalize_embeddings=True,
                               show_progress_bar=False)
    r = Retriever(chunks, emb, model)
    r.save(index_dir)
    return r


# ---------- cevap ----------
SYSTEM_PROMPT = (
    "Sen bir deniz aracı teknik destek asistanısın. SADECE verilen kaynak bölümlerine dayanarak cevap ver. "
    "Kaynakta olmayan bilgi uydurma; emin değilsen 'Kılavuzda bu bilgi yok' de. "
    "Parça numaralarını, tork ve basınç değerlerini kaynaktaki gibi aynen yaz. "
    "Güvenlik uyarılarını mutlaka belirt. Kullanıcının dilinde cevap ver. "
    "Her bilginin sonunda köşeli parantezle kaynak numarasını ver, örn. [1]."
)


def build_prompt(query: str, hits: list[tuple[Chunk, float]]) -> str:
    ctx = "\n\n".join(f"[{i + 1}] ({c.doc} / {c.section})\n{c.text}" for i, (c, _) in enumerate(hits))
    return f"KAYNAKLAR:\n{ctx}\n\nSORU: {query}\nCEVAP:"


def ask_llm(prompt: str, timeout: int = 120) -> str | None:
    try:
        import requests
        r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=timeout, json={
            "model": OLLAMA_MODEL, "stream": False, "options": {"temperature": 0.1},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt}],
        })
        r.raise_for_status()
        return r.json()["message"]["content"]
    except Exception:
        return None


def answer(retriever: Retriever, query: str, k: int = 4, use_llm: bool = True) -> dict:
    hits = retriever.search(query, k=k)
    sources = [{"n": i + 1, "doc": c.doc, "section": c.section, "score": round(s, 4), "text": c.text}
               for i, (c, s) in enumerate(hits)]
    text = ask_llm(build_prompt(query, hits)) if use_llm else None
    mode = "llm"
    if text is None:
        mode = "extractive"
        top = hits[0][0]
        text = f"(Yerel LLM kapalı — en ilgili bölüm gösteriliyor) [1]\n\n{top.text}"
    return {"query": query, "answer": text, "mode": mode, "sources": sources}
