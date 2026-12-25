"""
app/rag/reranker.py

Cross-encoder reranker using BAAI/bge-reranker-large (or the model
configured in settings.reranker_model).

The cross-encoder scores each (query, passage) pair jointly, giving much
higher relevance precision than bi-encoder cosine similarity alone.

Model is loaded once as a lazy singleton; inference is synchronous (CPU-safe).
"""

from __future__ import annotations

import atexit
import json
import logging
import subprocess
import sys
import threading
from typing import List

from config.settings import PROJECT_ROOT, settings

logger = logging.getLogger(__name__)

_worker: subprocess.Popen | None = None
_worker_lock = threading.Lock()


def _start_worker() -> subprocess.Popen:
    """Start the isolated model process and wait for its ready signal."""
    global _worker
    if _worker is not None:
        if _worker.poll() is None:
            return _worker
        raise RuntimeError(
            f"Reranker worker exited unexpectedly with code {_worker.returncode}."
        )

    logger.info("Starting isolated reranker worker for %s.", settings.reranker_model)
    _worker = subprocess.Popen(
        [sys.executable, "-m", "app.rag.reranker_worker"],
        cwd=str(PROJECT_ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    if _worker.stdout is None:
        raise RuntimeError("Reranker worker stdout was not available.")

    ready_line = _worker.stdout.readline()
    if not ready_line:
        exit_code = _worker.poll()
        _worker = None
        raise RuntimeError(
            f"Reranker worker exited before becoming ready (exit code {exit_code})."
        )

    ready = json.loads(ready_line)
    if ready.get("error"):
        exit_code = _worker.poll()
        _worker = None
        raise RuntimeError(
            f"Reranker worker failed to load its model (exit code {exit_code}): "
            f"{ready['error']}"
        )
    if ready.get("ready") is not True:
        raise RuntimeError("Reranker worker returned an invalid ready response.")

    logger.info("Reranker worker is ready.")
    return _worker


def _score_passages(query: str, passages: List[str]) -> List[float]:
    with _worker_lock:
        worker = _start_worker()
        if worker.stdin is None or worker.stdout is None:
            raise RuntimeError("Reranker worker pipes were not available.")

        try:
            worker.stdin.write(
                json.dumps({"query": query, "passages": passages}) + "\n"
            )
            worker.stdin.flush()
            result_line = worker.stdout.readline()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError("Could not communicate with the reranker worker.") from exc

        if not result_line:
            raise RuntimeError(
                "Reranker worker stopped before returning passage scores "
                f"(exit code {worker.poll()})."
            )

        result = json.loads(result_line)
        if result.get("error"):
            raise RuntimeError(f"Reranker worker failed: {result['error']}")

        scores = result.get("scores")
        if not isinstance(scores, list) or len(scores) != len(passages):
            raise RuntimeError("Reranker worker returned an invalid score list.")
        return [float(score) for score in scores]


def _stop_worker() -> None:
    global _worker
    with _worker_lock:
        if _worker is None:
            return
        if _worker.poll() is None:
            try:
                if _worker.stdin is not None:
                    _worker.stdin.write('{"shutdown": true}\n')
                    _worker.stdin.flush()
                    _worker.stdin.close()
            except (BrokenPipeError, OSError) as exc:
                logger.debug("Reranker worker input was already closed: %s", exc)
            try:
                _worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger.warning("Reranker worker did not stop cleanly; terminating it.")
                _worker.terminate()
                try:
                    _worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    logger.warning("Reranker worker did not terminate; killing it.")
                    _worker.kill()
                    _worker.wait()
        _worker = None


atexit.register(_stop_worker)


def rerank(query: str, chunks: List[dict], top_k: int | None = None) -> List[dict]:
    """
    Rerank a list of retrieved chunks using the cross-encoder.

    Args:
        query:   The user's question.
        chunks:  List of dicts produced by hybrid_search (must have "text" key).
        top_k:   Number of chunks to return after reranking.

    Returns:
        Top-k chunks sorted by reranker score (highest first), each with an
        added "rerank_score" key.
    """
    k = top_k or settings.rerank_top_k

    if not chunks:
        return []

    scores = _score_passages(query, [chunk["text"] for chunk in chunks])

    # Attach scores and sort
    scored_chunks = [
        {**chunk, "rerank_score": float(score)}
        for chunk, score in zip(chunks, scores)
    ]
    scored_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)

    top = scored_chunks[:k]
    logger.debug(
        "Reranked %d chunks → top %d. Top score: %.4f",
        len(chunks),
        len(top),
        top[0]["rerank_score"] if top else 0.0,
    )
    return top
