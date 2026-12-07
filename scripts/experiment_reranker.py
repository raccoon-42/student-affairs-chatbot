"""Does a reranker earn its cost here? Quality, latency and cost per question.

Production sends each collection's top_k of an RRF ranking (dense + BM25)
to the answer call, and RRF scores only compare within one collection. A
reranker scores every (question, chunk) pair on one scale, so it can
reorder a collection and also compare chunks across collections. Per eval
case, searched the way production searches (the rewrite plus the
student's words):

  production  retrieve_all as it runs (the baseline's view)
  pool        retrieve_all with every top_k times POOL and routing off,
              reranked against the rewrite, one call per model
  reordered   each collection sends as many chunks as production sends,
              now the reranker's best of the pool: the reorder alone
  best n      the n best chunks of the pool across all collections: the
              reranker in place of top_k and routing

Rerank calls go to OpenRouter's /rerank; prices come from its model list.
Responses are cached in data/eval_cache/rerank.json with the latency
measured, so a rerun costs nothing and reports the first run's latency.

Run: uv run python scripts/experiment_reranker.py [--models ...] [--limit 20]
"""
import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
from scripts.eval_retrieval import (COLLECTIONS, SOURCES, CachedEmbedder,  # noqa: E402
                                    load_cases, matches, score)

# the newest rerankers OpenRouter lists (2026-12-04); mongodb/* are Voyage's
MODELS = ("cohere/rerank-5-pro", "cohere/rerank-5-fast", "mongodb/rerank-3",
          "mongodb/rerank-3-lite")
POOL = 2  # the pool asks each collection for this many times its top_k
BUDGETS = (8, 12, 16, 20, 24)
CACHE = ROOT / "data" / "eval_cache" / "rerank.json"


class Reranker:
    """OpenRouter's /rerank, cached on disk by model, query and documents."""

    def __init__(self, path=CACHE):
        self._path = path
        self._cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self._lock = threading.Lock()
        self.calls = 0

    def rerank(self, model, query, documents):
        """{"scores": one per document in input order, "tokens", "units", "seconds"}"""
        key = hashlib.sha1(json.dumps([model, query, documents]).encode()).hexdigest()
        if key not in self._cache:
            result = self._request(model, query, documents)
            with self._lock:
                self._cache[key] = result
                self.calls += 1
        return self._cache[key]

    def _request(self, model, query, documents, attempts=3):
        for attempt in range(attempts):
            start = time.perf_counter()
            try:
                response = requests.post(
                    f"{settings.OPENROUTER_BASE_URL}/rerank",
                    headers={"Authorization": f"Bearer {settings.OPENROUTER_API_KEY}"},
                    json={"model": model, "query": query, "documents": documents},
                    timeout=60,
                )
            except requests.RequestException:
                if attempt == attempts - 1:
                    raise
                continue
            seconds = time.perf_counter() - start
            if response.status_code == 200:
                data = response.json()
                scores = [0.0] * len(documents)
                for result in data["results"]:
                    scores[result["index"]] = result["relevance_score"]
                usage = data.get("usage") or {}
                return {"scores": scores, "tokens": usage.get("total_tokens") or 0,
                        "units": usage.get("search_units") or 0, "seconds": seconds}
            if response.status_code in (429, 500, 502, 503) and attempt < attempts - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"{model} error {response.status_code}: {response.text[:300]}")

    def save(self):
        if self.calls:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._cache), encoding="utf-8")


def prices(models):
    """(USD per token, USD per search unit) of each model, from OpenRouter's list."""
    # the plain list holds text models only; rerankers need every modality
    listed = requests.get(f"{settings.OPENROUTER_BASE_URL}/models",
                          params={"output_modalities": "all"}, timeout=30).json()["data"]
    pricing = {m["id"]: m.get("pricing") or {} for m in listed}
    missing = [model for model in models if model not in pricing]
    if missing:
        sys.exit(f"not on OpenRouter: {', '.join(missing)}")
    return {model: (float(pricing[model].get("prompt") or 0),
                    float(pricing[model].get("request") or 0)) for model in models}


def pool_retriever():
    """A Retriever whose retrieve_all asks every collection for POOL times
    its top_k; the rest (calendar filters, list tiers, FAQ dedupe) is
    production's."""
    from app.retrieval import Retriever

    class Pool(Retriever):
        pass

    for name in COLLECTIONS:
        def deeper(self, query, top_k, *args, _method=f"retrieve_{name}", **kwargs):
            return getattr(Retriever, _method)(self, query, top_k * POOL, *args, **kwargs)
        setattr(Pool, f"retrieve_{name}", deeper)
    return Pool


def by_score(chunks, scores):
    """[(name, text, metadata)] best first; ties keep the pool's order."""
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    return [chunks[i] for i in order]


def reordered(chunks, scores, counts):
    """Each collection's counts[name] best chunks of the reranked pool."""
    kept = {}
    for name, text, metadata in by_score(chunks, scores):
        if len(kept.setdefault(name, [])) < counts.get(name, 0):
            kept[name].append((text, metadata))
    return kept


def best_n(chunks, scores, n):
    """The n best chunks across collections, grouped by collection in score order."""
    kept = {}
    for name, text, metadata in by_score(chunks, scores)[:n]:
        kept.setdefault(name, []).append((text, metadata))
    return kept


def first_relevant(case, ranked):
    """0-based rank of the first chunk a label matches in [(name, text, metadata)], or None."""
    return next((rank for rank, (name, text, metadata) in enumerate(ranked)
                 if any(p["collection"] == name and matches(p, text, metadata)
                        for p in case["relevant"])), None)


def measure(cases, client, embedder, reranker, models):
    from app.retrieval import QdrantVectorStore, Retriever, normalize_query

    store = QdrantVectorStore(client=client)
    pool_class = pool_retriever()
    gap = settings.ROUTE_GAP
    rows = []
    for i, case in enumerate(cases, 1):
        def today(d=case["as_of"]):
            return d
        query = case.get("rewritten") or case["query"]
        also = [case["query"]] if case.get("rewritten") else []
        sent = Retriever(store, embedder, today=today).retrieve_all(query, also=also)
        settings.ROUTE_GAP = None
        try:
            pool = pool_class(store, embedder, today=today).retrieve_all(query, also=also)
        finally:
            settings.ROUTE_GAP = gap
        chunks = [(name, r["text"], r["metadata"]) for name in COLLECTIONS
                  for r in pool.get(name, [])]
        documents = [text for _, text, _ in chunks]
        with ThreadPoolExecutor(max_workers=len(models)) as threads:
            results = threads.map(
                lambda model: reranker.rerank(model, normalize_query(query), documents), models)
            reranked = dict(zip(models, results))
        rows.append({
            "case": case, "chunks": chunks, "reranked": reranked,
            "production": {name: [(r["text"], r["metadata"]) for r in sent.get(name, [])]
                           for name in COLLECTIONS},
        })
        print(f"\r{i}/{len(cases)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return rows


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * q / 100))]


def chars(rankings):
    return sum(len(text) for ranking in rankings.values() for text, _ in ranking)


def report(rows, models, price):
    n = len(rows)
    in_pool = sum(first_relevant(r["case"], r["chunks"]) is not None for r in rows)
    print(f"{n} cases; pool {sum(len(r['chunks']) for r in rows) / n:.0f} chunks per question "
          f"({POOL}x top_k, routing off), a labelled chunk in it for {in_pool}/{n}\n")

    print("each collection sends as many chunks as production sends (hit@1 and MRR "
          "within the collection)")
    print(f"{'system':<24}{'hit@1':>7}{'hit@k':>7}{'MRR':>7}{'R@k':>7}{'chunks':>8}{'chars':>9}")
    views = {"production": [r["production"] for r in rows]}
    for model in models:
        views[model] = [reordered(r["chunks"], r["reranked"][model]["scores"],
                                  {name: len(kept) for name, kept in r["production"].items()})
                        for r in rows]
    hits = {}
    for system, rankings in views.items():
        scored = [score(r["case"], ranking, sent=True) for r, ranking in zip(rows, rankings)]
        hits[system] = [s["hit@k"] for s in scored]
        cells = [sum(s[m] for s in scored) / n for m in ("hit@1", "hit@k", "rr", "recall@k")]
        sent = sum(sum(len(k) for k in ranking.values()) for ranking in rankings) / n
        print(f"{system:<24}" + "".join(f"{c:>7.3f}" for c in cells)
              + f"{sent:>8.1f}{sum(chars(k) for k in rankings) / n:>9,.0f}")
    for model in models:
        gained = [r["case"]["id"] for r, was, now in zip(rows, hits["production"], hits[model])
                  if now and not was]
        lost = [r["case"]["id"] for r, was, now in zip(rows, hits["production"], hits[model])
                if was and not now]
        if gained or lost:
            print(f"  {model}: gained {gained or '-'}, lost {lost or '-'}")

    print("\nthe n best chunks across all collections (hit@k = a labelled chunk among them)")
    print(f"{'model':<24}{'n':>4}{'hit@k':>7}{'R@k':>7}{'chars':>9}")
    for model in models:
        for budget in BUDGETS:
            kept = [best_n(r["chunks"], r["reranked"][model]["scores"], budget) for r in rows]
            scored = [score(r["case"], k, sent=True) for r, k in zip(rows, kept)]
            print(f"{model:<24}{budget:>4}{sum(s['hit@k'] for s in scored) / n:>7.3f}"
                  f"{sum(s['recall@k'] for s in scored) / n:>7.3f}"
                  f"{sum(chars(k) for k in kept) / n:>9,.0f}")
        ranks = [first_relevant(r["case"], by_score(r["chunks"], r["reranked"][model]["scores"]))
                 for r in rows]
        found = [rank + 1 for rank in ranks if rank is not None]
        if found:
            print(f"{'':<24}first labelled chunk at #" + ", ".join(
                f"p{q} {percentile(found, q)}" for q in (50, 90, 95, 99))
                + f", max {max(found)}")

    print("\nper question, rerank call only (latency as first measured, from this machine)")
    print(f"{'model':<24}{'p50 s':>7}{'p95 s':>7}{'tokens':>8}{'USD':>10}{'USD/1k':>8}")
    for model in models:
        calls = [r["reranked"][model] for r in rows]
        seconds = [c["seconds"] for c in calls]
        per_token, per_unit = price[model]
        usd = sum(c["tokens"] * per_token + c["units"] * per_unit for c in calls) / n
        cost = (f"{usd:>10.5f}{usd * 1000:>8.2f}" if any(c["tokens"] or c["units"] for c in calls)
                else f"{'no usage reported':>18}")
        print(f"{model:<24}{percentile(seconds, 50):>7.2f}{percentile(seconds, 95):>7.2f}"
              f"{sum(c['tokens'] for c in calls) / n:>8,.0f}{cost}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--limit", type=int, help="only the first n cases (a cheap trial)")
    args = parser.parse_args()

    from app.embeddings import default_embedder
    from app.retrieval import qdrant_client

    cases = load_cases(args.source)[:args.limit]
    if not cases:
        sys.exit("no cases")
    price = prices(args.models)
    embedder = CachedEmbedder(default_embedder())
    reranker = Reranker()
    try:
        rows = measure(cases, qdrant_client(check_compatibility=False), embedder, reranker,
                       args.models)
    finally:
        embedder.save()
        reranker.save()
    print(f"{embedder.misses} new embeddings, {reranker.calls} new rerank calls")
    report(rows, args.models, price)


if __name__ == "__main__":
    main()
