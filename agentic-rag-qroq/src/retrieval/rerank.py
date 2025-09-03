import os
from typing import List, Dict, Any

_RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
_model = None

def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder(_RERANKER_MODEL, max_length=512)
    return _model

def rerank(question: str, sims: List[Dict[str, Any]], top_k: int = 4) -> List[Dict[str, Any]]:
    if not sims:
        return sims
    model = _get_model()
    pairs = [(question, s.get("text", "")) for s in sims]
    scores = model.predict(pairs, convert_to_numpy=True, show_progress_bar=False)
    enriched = []
    for s, sc in zip(sims, scores):
        s2 = dict(s)
        s2["rerank_score"] = float(sc)
        enriched.append(s2)
    enriched.sort(key=lambda x: x["rerank_score"], reverse=True)
    return enriched[:max(1, top_k)]
