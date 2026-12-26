"""Retrieval — embed a query, return top-K chunks from pgvector.

This is the function the agent's `search_docs` tool calls. It owns the
embedding-and-search path so the agent code doesn't have to know about
embedders, dimensions, or psycopg quirks.

Returns structured `RetrievedChunk` objects, not raw strings, so the
agent (and later the eval harness) can introspect provenance per chunk.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from functools import lru_cache
from threading import Lock

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from app.db import get_conn
from app.config import openai_key, settings
from app.indexer import EMBED_MODEL  # share the model so embeddings are comparable
from app.tracing import span  # context manager; no-op if Langfuse env unset

load_dotenv()
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """One row returned from retrieval, with all the provenance the agent
    or the eval harness might want."""

    source_url: str
    source_title: str | None
    heading_path: tuple[str, ...]
    text: str
    distance: float       # cosine distance, 0=identical, 2=opposite
    chunk_index: int
    rerank_score: float | None = None  # set only when two-stage retrieval ran
    corpus_id: str | None = None
    graph_id: str | None = None
    bundle_id: str | None = None
    chunk_key: str | None = None
    content_hash: str | None = None
    retrieval_paths: tuple[str, ...] = ()
    citation_id: str | None = None


@lru_cache(maxsize=1)
def _embedder() -> OpenAI:
    """Single shared embedding client (cached). Same construction as the
    indexer — points at the LLM proxy's OpenAI mount."""
    return OpenAI(
        api_key=openai_key(), base_url=settings().openai_url,
        timeout=settings().provider_timeout_s,max_retries=0,
    )


_local_embed_lock = Lock()


@lru_cache(maxsize=2)
def _local_embedder(model_name: str):
    from sentence_transformers import SentenceTransformer
    from app.serving_bundles import SUPPORTED_EMBEDDERS

    spec = SUPPORTED_EMBEDDERS[model_name]
    device = os.environ.get("RAG_EMBEDDING_DEVICE", "cpu")
    log.info("loading local embedding model %s@%s on %s", model_name, spec["revision"][:10], device)
    model = SentenceTransformer(
        model_name,
        revision=spec["revision"],
        device=device,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    model.max_seq_length = 640
    return model


def _embed_query(query: str, *, model: str = EMBED_MODEL, dimension: int | None = None) -> np.ndarray:
    from app.runtime import check_run,CURRENT
    from app.serving_bundles import SUPPORTED_EMBEDDERS
    check_run()
    control = CURRENT.get()
    spec = SUPPORTED_EMBEDDERS.get(model)
    if spec and spec.get('provider') == 'sentence_transformers':
        key = ('local_st', model, dimension, query)
        if control and key in control.embeddings:
            return control.embeddings[key].copy()
        kw = {'batch_size': 1, 'normalize_embeddings': True, 'show_progress_bar': False}
        if spec.get('query_prompt_name'):
            kw['prompt_name'] = spec['query_prompt_name']
        if dimension is not None:
            kw['truncate_dim'] = dimension
        with _local_embed_lock:
            vec = _local_embedder(model).encode([query], **kw)[0]
        vector = np.asarray(vec, dtype=np.float32)
        if control:
            with control.ledger.lock:
                control.ledger.events.append({
                    'stage': 'embedding',
                    'model': model,
                    'provider': 'local_sentence_transformers',
                    'public_rate_usd': 0.0,
                    'estimated': False,
                })
            if len(control.embeddings) < 64:
                control.embeddings[key] = vector.copy()
            control.ledger.notify()
        check_run()
        return vector

    key = (settings().openai_url,model,query)
    if control and key in control.embeddings:
        return control.embeddings[key].copy()
    reserved = (len(query.encode())+32)*.02/1_000_000
    if control:
        control.ledger.reserve(reserved)
    try:
        resp = _embedder().embeddings.create(model=model,input=[query],encoding_format='float')
    except Exception as error:
        if control:
            control.ledger.events.append({'stage':'embedding','public_rate_usd':reserved,'estimated':True})
            control.ledger.notify()
            if control.outage:
                control.outage.failure('embedding',error)
        raise
    vector = np.asarray(resp.data[0].embedding,dtype=np.float32)
    if control:
        tokens = getattr(getattr(resp,'usage',None),'total_tokens',None)
        actual = tokens*.02/1_000_000 if tokens is not None else reserved
        with control.ledger.lock:
            control.ledger.spent_usd += actual-reserved
            control.ledger.events.append({'stage':'embedding','tokens':tokens,'public_rate_usd':actual,'estimated':tokens is None})
        if len(control.embeddings) < 64:
            control.embeddings[key] = vector.copy()
        control.ledger.notify()
        if control.outage:
            control.outage.success('embedding')
    check_run()
    return vector


# Cross-encoder reranker. Loaded lazily because the model is ~600MB and
# cold-load is 5-10s — we don't want to pay that on `import app.retrieval`.
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
_rerank_lock = Lock()


@lru_cache(maxsize=1)
def _reranker():
    """Lazy-loaded cross-encoder. Imports sentence_transformers inside the
    function so the import cost is only paid when rerank=True is actually
    used (the eval-only / vector-only paths shouldn't trigger a torch load)."""
    from sentence_transformers import CrossEncoder  # local import; heavy

    log.info("loading reranker model %s@%s (one-time, ~5-10s)", RERANKER_MODEL, RERANKER_REVISION[:10])
    return CrossEncoder(
        RERANKER_MODEL,
        revision=RERANKER_REVISION,
        trust_remote_code=False,
        model_kwargs={'use_safetensors': True},
    )


def warmup() -> None:
    """Pre-load the reranker, active local embedder, and BM25 lexical index."""
    log.info("warming up reranker (model load + JIT)")
    with _rerank_lock:
        model = _reranker()
        model.predict([("warmup", "warmup")])
    if os.environ.get("DATABASE_URL"):
        try:
            from app.agent import pin_bundle
            from app.serving_bundles import SUPPORTED_EMBEDDERS

            bundle = pin_bundle()
            reader = (bundle or {}).get("reader") or {}
            emb_model = reader.get("embedding_model")
            spec = SUPPORTED_EMBEDDERS.get(emb_model or "")
            if spec and spec.get("provider") == "sentence_transformers":
                kw = {"batch_size": 1, "normalize_embeddings": True, "show_progress_bar": False}
                if spec.get("query_prompt_name"):
                    kw["prompt_name"] = spec["query_prompt_name"]
                if reader.get("embedding_dimension"):
                    kw["truncate_dim"] = reader["embedding_dimension"]
                with _local_embed_lock:
                    _local_embedder(emb_model).encode(["warmup"], **kw)
            if settings().experimental_lexical and bundle and bundle.get("corpus_id"):
                from app.lexical_retrieval import _index
                _index(str(bundle["corpus_id"]))
        except Exception as exc:
            log.warning("optional embedder/BM25 warmup skipped (%s)", type(exc).__name__)
    log.info("retrieval warmup complete")


# Path substrings to filter out of retrieval. The indexer in
# scripts/index_docs.py already excludes /api/ at index time (the canonical
# fix — HNSW + WHERE-filter combinations on a highly-selective filter
# correlated with the embedding distribution are pathological; the index
# returns ef_search candidates that all get filtered out). This default
# is kept as defense-in-depth in case someone re-indexes /api/ pages
# directly, but in normal operation it filters nothing.
DEFAULT_EXCLUDE_PATH_SUBSTRINGS: tuple[str, ...] = ()
DEFAULT_CANDIDATE_N = 30


def search(
    query: str,
    k: int = 5,
    *,
    rerank: bool = True,
    candidate_n: int = DEFAULT_CANDIDATE_N,
    exclude_path_substrings: tuple[str, ...] = DEFAULT_EXCLUDE_PATH_SUBSTRINGS,
    query_embedding: np.ndarray | None = None,
) -> list[RetrievedChunk]:
    """Embed `query`, return the top-`k` chunks.

    Two-stage retrieval by default:
      1. Vector recall: fetch the top `candidate_n` by cosine distance.
      2. Rerank: a cross-encoder scores (query, chunk) pairs and we
         keep the top `k`. Cross-encoders read query+doc jointly so they
         catch relevance that bi-encoders (the embedding step) miss — at
         the cost of being too slow to run over the whole corpus. The
         two-stage pattern is the standard fix.

    Pass `rerank=False` to skip stage 2 entirely (no model load) and
    return the top-`k` by raw vector distance. Useful for A/B comparison
    or when you don't want the ~600MB model download.

    Cosine via the `<=>` operator. Pass numpy not list (psycopg's pgvector
    adapter encodes numpy arrays as `vector`; lists become `double[]` and
    fail the type check).

    `exclude_path_substrings` filters out source URLs containing any of
    the given substrings BEFORE ranking. In normal operation the indexer
    already excludes /api/ pages, so the default is a no-op; the knob is
    kept as defense-in-depth.
    """
    with span(
        "retrieval.search",
        input={"query": query, "k": k},
        metadata={
            "rerank": rerank,
            "candidate_n": candidate_n,
            "exclude_path_substrings": list(exclude_path_substrings),
        },
    ) as outer:
        with span("retrieval.embed_query", input={"query": query}) as s_embed:
            q_emb = _embed_query(query) if query_embedding is None else query_embedding
            s_embed.update(metadata={"dim": int(q_emb.shape[0])})

        # How many candidates to pull from pgvector. When reranking, fetch a
        # wider net than `k` so the cross-encoder has material to rerank.
        fetch_n = candidate_n if rerank else k

        # Filter excluded paths with one `NOT LIKE %s` clause per substring.
        # We compose the SQL — the substrings come from code-controlled
        # configuration, not user input, so dynamic clause assembly is safe.
        where_clauses: list[str] = []
        params: list = [q_emb]
        for sub in exclude_path_substrings:
            where_clauses.append("strpos(source_url, %s) = 0")
            params.append(sub)
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        params.append(fetch_n)

        sql = f"""
            SELECT
                source_url,
                source_title,
                heading_path,
                chunk_index,
                text,
                embedding <=> %s AS distance
            FROM chunks
            {where_sql}
            ORDER BY distance ASC
            LIMIT %s;
        """

        with span(
            "retrieval.pgvector_query",
            metadata={"fetch_n": fetch_n, "where_clauses": len(where_clauses)},
        ) as s_pg:
            with get_conn() as conn:
                rows = conn.execute(sql, params).fetchall()
            s_pg.update(metadata={"rows_returned": len(rows)})

        candidates = [
            RetrievedChunk(
                source_url=url,
                source_title=title,
                heading_path=tuple(path) if path else (),
                text=text,
                distance=float(dist),
                chunk_index=idx,
            )
            for url, title, path, idx, text, dist in rows
        ]
        from app.runtime import observe_pipeline,candidate_observations
        from hashlib import sha256
        observe_pipeline('vector_candidates',query_sha256=sha256(query.encode()).hexdigest(),
                         reader='legacy',candidates=candidate_observations(candidates))

        if not rerank or not candidates:
            result = candidates[:k]
            outer.update(
                output={"n_returned": len(result)},
                metadata={"reranked": False, "n_candidates": len(candidates)},
            )
            return result

        result = rerank_chunks(query, candidates, k=k)
        outer.update(
            output={"n_returned": len(result), "top_score": result[0].rerank_score if result else None},
            metadata={"reranked": True, "n_candidates": len(candidates)},
        )
        return result


def rerank_chunks(query: str, candidates: list[RetrievedChunk], *, k: int = 5) -> list[RetrievedChunk]:
    if not candidates:
        return []
    from app.runtime import CURRENT,check_run
    from app.experiments import fingerprint
    check_run()
    control = CURRENT.get()
    key = fingerprint([RERANKER_MODEL,query,[(chunk.corpus_id,chunk.chunk_key,chunk.text) for chunk in candidates]])
    with span("retrieval.rerank", metadata={"model": RERANKER_MODEL, "n_pairs": len(candidates)}) as observation:
        if control and key in control.rerank_scores:
            scores = control.rerank_scores[key]
            observation.update(metadata={'request_cache_hit':True})
        else:
            with _rerank_lock:
                scores = _reranker().predict([(query, chunk.text) for chunk in candidates])
            if control and len(control.rerank_scores) < 32:
                control.rerank_scores[key] = scores.copy()
        observation.update(metadata={"score_max": float(scores.max()), "score_min": float(scores.min())})
    check_run()
    scored = [replace(chunk, rerank_score=float(score)) for chunk, score in zip(candidates, scores, strict=True)]
    scored.sort(key=lambda chunk: chunk.rerank_score, reverse=True)
    from app.runtime import observe_pipeline,candidate_observations
    from hashlib import sha256
    observe_pipeline('reranked_candidates',query_sha256=sha256(query.encode()).hexdigest(),
                     candidates=candidate_observations(scored),selected_keys=[c.chunk_key for c in scored[:k]])
    return scored[:k]


def format_for_prompt(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as a single block to inject into the agent's
    next message. Each chunk gets a numeric label so the LLM can cite it.

    The agent's system prompt instructs it to cite by URL, but during
    development we found numeric labels (`[1]`, `[2]`) help the LLM
    correlate retrieved chunks with citations more reliably than relying
    on URL-shaped strings inline.
    """
    return "\n\n".join(format_chunks_for_prompt(chunks)) if chunks else "(no results)"


def format_chunks_for_prompt(chunks: list[RetrievedChunk]) -> list[str]:
    """Keep exact chunk boundaries without splitting document text on markers."""
    lines: list[str] = []
    for i, c in enumerate(chunks, start=1):
        path = " > ".join(c.heading_path) if c.heading_path else "(top)"
        lines.append(
            f"[{i}] {c.source_title or '(untitled)'} :: {path}\n"
            + (f"    SOURCE_ID: {c.citation_id}\n" if c.citation_id else '')
            +
            f"    URL: {c.source_url}\n"
            f"    {c.text}"
        )
    return lines
