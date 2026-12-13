"""REST API: uvicorn teknik_asistan.api:app --port 8001"""
from fastapi import FastAPI
from pydantic import BaseModel

from .rag import INDEX_DIR, Retriever, answer, build_index

app = FastAPI(title="Teknik Asistan", version="0.1")
_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever.load() if (INDEX_DIR / "chunks.json").exists() else build_index()
    return _retriever


class Question(BaseModel):
    query: str
    k: int = 4
    use_llm: bool = True


@app.post("/ask")
def ask(q: Question):
    return answer(get_retriever(), q.query, k=q.k, use_llm=q.use_llm)


@app.post("/reindex")
def reindex():
    global _retriever
    _retriever = build_index()
    return {"chunks": len(_retriever.chunks)}


@app.get("/health")
def health():
    return {"ok": True}
