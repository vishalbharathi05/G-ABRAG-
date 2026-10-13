"""
Hybrid retrieval + cross-encoder reranking, refactored from the original
``baseline/experiments/04_adaptive_loop.py`` (class ``Retriever``) and
``01b_open_retrieval.py``. The ranking logic is kept line-for-line equivalent:

    BM25 top-20  U  dense(bge-large) top-20  ->  RRF(k=60)  ->  cross-encoder rerank

What is added:
  * corpus embeddings and the per-question reranked pools are cached on disk,
    so every later stage (generation, signals, replay) sees *identical*
    evidence and never needs the retrieval models again;
  * the intermediate rankings are returned so Recall@k can be computed for
    BM25 / dense / hybrid / reranked from one pass.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import CACHE_DIR, CONFIG
from .io import build_corpus, load_rows, sha


def tok(s: str) -> list[str]:
    """Whitespace tokeniser used by the original BM25 index."""
    return s.lower().split()


@dataclass
class Pool:
    """Reranked candidate pool of one question (best first)."""
    pids: list[str]
    scores: list[float]
    texts: list[str]
    latency_s: float = 0.0

    def top(self, k: int) -> tuple[list[str], list[str], list[float]]:
        return self.pids[:k], self.texts[:k], self.scores[:k]


class Retriever:
    """Builds the shared BM25 + FAISS indexes once, then ranks and reranks per query."""

    def __init__(self, corpus: list[dict], device: str = "cuda", cache_tag: str | None = None):
        import faiss
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.cpids = [p["pid"] for p in corpus]
        self.ctexts = [p["text"] for p in corpus]
        self.pid2idx = {pid: i for i, pid in enumerate(self.cpids)}
        self.embedder = SentenceTransformer(CONFIG["embed_model"], device=device)
        self.reranker = CrossEncoder(CONFIG["reranker_model"], device=device)
        self.bm25 = BM25Okapi([tok(t) for t in self.ctexts],
                              k1=CONFIG["bm25_k1"], b=CONFIG["bm25_b"])
        emb = self._corpus_embeddings(cache_tag)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb.astype(np.float32))

    def _corpus_embeddings(self, cache_tag: str | None) -> np.ndarray:
        path = None
        if cache_tag:
            key = sha(CONFIG["embed_model"], self.cpids)
            path = CACHE_DIR / "emb" / f"{cache_tag}_{key}.npy"
            if path.exists():
                return np.load(path)
        emb = self.embedder.encode(self.ctexts, normalize_embeddings=True,
                                   show_progress_bar=True, batch_size=32)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, emb)
        return emb

    def rank_all(self, question: str, depth: int | None = None) -> dict:
        """All four rankings for one question (pids, best first) plus reranker scores."""
        depth = depth or CONFIG["pool_depth"]
        t0 = time.perf_counter()
        bm_scores = self.bm25.get_scores(tok(question))
        bm_pids = [self.cpids[i] for i in np.argsort(bm_scores)[::-1][:depth]]
        q_emb = self.embedder.encode([CONFIG["bge_query_prefix"] + question],
                                     normalize_embeddings=True, show_progress_bar=False)
        _, idx = self.index.search(q_emb.astype(np.float32), min(depth, len(self.cpids)))
        dn_pids = [self.cpids[i] for i in idx[0]]
        fused: dict[str, float] = {}
        for pids in (bm_pids[:CONFIG["bm25_topk"]], dn_pids[:CONFIG["dense_topk"]]):
            for rank, pid in enumerate(pids):
                fused[pid] = fused.get(pid, 0.0) + 1.0 / (CONFIG["rrf_k"] + rank + 1)
        hy_pids = sorted(fused, key=fused.get, reverse=True)
        pool = hy_pids[:depth]
        pairs = [[question, self.ctexts[self.pid2idx[pid]]] for pid in pool]
        ce = self.reranker.predict(pairs, show_progress_bar=False)
        order = np.argsort(ce)[::-1]
        return {
            "bm25": bm_pids, "dense": dn_pids, "hybrid": hy_pids,
            "reranked": [pool[i] for i in order],
            "rerank_scores": [float(ce[i]) for i in order],
            "latency_s": time.perf_counter() - t0,
        }


def recall_at_k(ranked_pids: list[str], gold_pids: list[str], k: int) -> float:
    return len(set(ranked_pids[:k]) & set(gold_pids)) / len(gold_pids)


class PoolStore:
    """
    Disk-backed store of reranked pools for one (dataset, n) corpus.

    The file is the single source of evidence for every downstream stage.
    Pools are computed lazily (GPU retrieval models are only loaded on a miss).
    """

    def __init__(self, dataset: str, n: int, device: str = "cuda"):
        self.dataset, self.n, self.device = dataset, n, device
        self.rows = load_rows(dataset, n)
        self.corpus = build_corpus(self.rows)
        self.pid2text = {p["pid"]: p["text"] for p in self.corpus}
        self.path = CACHE_DIR / "pools" / f"{dataset}_n{n}.jsonl"
        self._retriever: Retriever | None = None
        self._pools: dict[str, dict] = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    self._pools[d["qid"]] = d

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(self.corpus, device=self.device,
                                        cache_tag=f"{self.dataset}_n{self.n}")
        return self._retriever

    def release(self) -> None:
        """Free the retrieval models (needed before loading an LLM on a 4 GB GPU)."""
        self._retriever = None
        try:
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        except ImportError:
            pass

    def raw(self, row: dict) -> dict:
        qid = row["qid"]
        if qid not in self._pools:
            r = self.retriever.rank_all(row["question"])
            rec = {"qid": qid, "bm25": r["bm25"][:50], "dense": r["dense"][:50],
                   "hybrid": r["hybrid"], "reranked": r["reranked"],
                   "rerank_scores": r["rerank_scores"],
                   "latency_s": round(r["latency_s"], 4)}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            self._pools[qid] = rec
        return self._pools[qid]

    def pool(self, row: dict) -> Pool:
        d = self.raw(row)
        return Pool(pids=d["reranked"], scores=d["rerank_scores"],
                    texts=[self.pid2text[p] for p in d["reranked"]],
                    latency_s=d.get("latency_s", 0.0))

    def build_all(self, progress: bool = True) -> None:
        missing = [r for r in self.rows if r["qid"] not in self._pools]
        if not missing:
            return
        from tqdm import tqdm
        for r in tqdm(missing, desc=f"retrieval {self.dataset} n={self.n}", disable=not progress):
            self.raw(r)
