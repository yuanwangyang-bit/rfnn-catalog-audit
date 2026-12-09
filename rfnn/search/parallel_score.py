"""Result-preserving parallel hard scoring for architecture search.

Speeds up stage_hybrid without changing *what* is searched: same
candidates, same ``evaluate_and_score`` math.  Only the wall-clock
scheduling changes (thread pool + optional in-run content cache).
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from typing import Any, Callable

import torch

from rfnn.search.candidate_generator import Candidate
from rfnn.search.scoring import CandidateScore, evaluate_and_score, evaluate_and_score_batch
from rfnn.search.spec import DesignSpec


def score_workers_default() -> int:
    """Worker count for parallel hard eval (override with RFNN_SCORE_WORKERS)."""
    env = os.environ.get("RFNN_SCORE_WORKERS", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    n = os.cpu_count() or 4
    return max(1, min(8, n))


def graph_content_key(graph_dict: dict[str, Any]) -> str:
    blob = json.dumps(graph_dict, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def _retarget_score(score: CandidateScore, cand: Candidate) -> CandidateScore:
    """Reuse cached metrics under the new candidate's identity/knobs."""
    return replace(
        score,
        name=cand.name,
        family=cand.family,
        key_knobs=dict(cand.key_knobs),
        graph_dict=cand.graph.to_dict(),
    )


def score_candidates_parallel(
    items: list[tuple[Candidate, dict[str, Any]]],
    spec: DesignSpec,
    *,
    resolution: int,
    cache: dict[str, CandidateScore] | None = None,
    workers: int | None = None,
    on_scored: Callable[[CandidateScore, dict[str, Any]], None] | None = None,
) -> list[tuple[CandidateScore | None, dict[str, Any], str | None]]:
    """Score ``(candidate, meta)`` items; return ``(score|None, meta, error)``.

    * Simple isomorphic PLL chains share a tensor batch when possible.
    * Everything else is evaluated with ``evaluate_and_score`` on a
      thread pool (order of returned rows matches ``items``).
    * ``cache`` maps ``graph_content_key`` → score for exact duplicates.
    """
    if not items:
        return []

    from rfnn.search.batch_eval import simple_pll_batch_key

    n_workers = int(workers) if workers is not None else score_workers_default()
    cache = cache if cache is not None else {}
    out: list[tuple[CandidateScore | None, dict[str, Any], str | None]] = [
        (None, meta, None) for _c, meta in items
    ]

    # ---- cache hits -------------------------------------------------
    need: list[int] = []
    for i, (cand, meta) in enumerate(items):
        key = graph_content_key(cand.graph.to_dict())
        meta = {**meta, "content_key": key}
        items[i] = (cand, meta)
        hit = cache.get(key)
        if hit is not None:
            sc = _retarget_score(hit, cand)
            out[i] = (sc, meta, None)
            if on_scored is not None:
                on_scored(sc, {**meta, "cache_hit": True})
        else:
            need.append(i)

    if not need:
        return out

    # ---- partition: tensor-batchable PLL vs general -----------------
    pll_buckets: dict[str, list[int]] = {}
    general: list[int] = []
    for i in need:
        cand, _meta = items[i]
        bkey = simple_pll_batch_key(cand.graph.to_dict())
        if bkey is not None:
            pll_buckets.setdefault(bkey, []).append(i)
        else:
            general.append(i)

    # Tensor batch path (same math as evaluate_and_score_batch).
    for _bkey, idxs in pll_buckets.items():
        cands = [items[i][0] for i in idxs]
        scores: list[CandidateScore] | None = None
        try:
            if len(idxs) == 1:
                scores = [
                    evaluate_and_score(
                        cands[0], spec,
                        resolution=resolution, keep_pn_curve=False,
                    )
                ]
            else:
                scores = evaluate_and_score_batch(
                    cands, spec, resolution=resolution, keep_pn_curve=False,
                )
        except Exception:  # noqa: BLE001
            # Fall back to per-candidate scoring (still result-equivalent).
            scores = None
        if scores is None:
            general.extend(idxs)
            continue
        for i, sc in zip(idxs, scores):
            key = items[i][1]["content_key"]
            cache[key] = sc
            out[i] = (sc, items[i][1], None)
            if on_scored is not None:
                on_scored(sc, {**items[i][1], "batched": len(idxs) > 1})

    if not general:
        return out

    # ---- parallel general hard eval ---------------------------------
    def _one(i: int) -> tuple[int, CandidateScore | None, str | None]:
        cand = items[i][0]
        try:
            sc = evaluate_and_score(
                cand, spec, resolution=resolution, keep_pn_curve=False,
            )
            return i, sc, None
        except Exception as exc:  # noqa: BLE001
            return i, None, f"{type(exc).__name__}: {exc}"

    prev_threads = torch.get_num_threads()
    # Avoid oversubscription: N worker threads × M torch intra-op threads.
    per = max(1, prev_threads // max(n_workers, 1))
    try:
        torch.set_num_threads(per)
        if n_workers <= 1 or len(general) == 1:
            for i in general:
                i2, sc, err = _one(i)
                if sc is not None:
                    cache[items[i2][1]["content_key"]] = sc
                    out[i2] = (sc, items[i2][1], None)
                    if on_scored is not None:
                        on_scored(sc, {**items[i2][1], "parallel": False})
                else:
                    out[i2] = (None, items[i2][1], err)
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(_one, i) for i in general]
                for fut in as_completed(futs):
                    i2, sc, err = fut.result()
                    if sc is not None:
                        cache[items[i2][1]["content_key"]] = sc
                        out[i2] = (sc, items[i2][1], None)
                        if on_scored is not None:
                            on_scored(sc, {**items[i2][1], "parallel": True})
                    else:
                        out[i2] = (None, items[i2][1], err)
    finally:
        torch.set_num_threads(prev_threads)

    return out
