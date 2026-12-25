"""
app/embeddings/embedder.py

Azure OpenAI embedding wrapper with batching and retry logic.
Produces normalised vectors suitable for cosine similarity via FAISS IndexFlatIP.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
from openai import AzureOpenAI, OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import settings

logger = logging.getLogger(__name__)

# Lazy model-provider client.
_client: AzureOpenAI | OpenAI | None = None


def _get_client() -> AzureOpenAI | OpenAI:
    global _client
    if _client is None:
        if settings.resolved_embedding_provider == "ollama":
            _client = OpenAI(
                base_url=settings.ollama_base_url,
                api_key="ollama",
            )
            return _client
        if not settings.azure_endpoint or not settings.api_key:
            raise RuntimeError("Azure OpenAI embedding credentials are not configured.")
        _client = AzureOpenAI(
            azure_endpoint=settings.azure_endpoint,
            api_key=settings.api_key,
            api_version=settings.api_version,
        )
    return _client


# Maximum texts per API call.
_BATCH_SIZE = 512


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def _embed_batch(texts: List[str], *, is_query: bool = False) -> List[List[float]]:
    """Call the selected embedding API for a single batch of texts."""
    model = (
        settings.ollama_embedding_model
        if settings.resolved_embedding_provider == "ollama"
        else settings.embedding_deployment
    )
    if (
        settings.resolved_embedding_provider == "ollama"
        and "nomic-embed-text" in model.lower()
    ):
        prefix = "search_query: " if is_query else "search_document: "
        texts = [f"{prefix}{text}" for text in texts]

    response = _get_client().embeddings.create(
        model=model,
        input=texts,
    )
    return [item.embedding for item in response.data]


def _embed(texts: List[str], *, is_query: bool = False) -> np.ndarray:
    """
    Embed a list of texts and return L2-normalised vectors as a float32 ndarray.

    Shape: (len(texts), embedding_dim)
    Normalised vectors allow dot-product search (IndexFlatIP) to act as cosine similarity.
    """
    all_embeddings: List[List[float]] = []

    batch_size = (
        64 if settings.resolved_embedding_provider == "ollama" else _BATCH_SIZE
    )
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        logger.debug("Embedding batch %d–%d of %d texts.", i, i + len(batch), len(texts))
        all_embeddings.extend(_embed_batch(batch, is_query=is_query))

    vectors = np.array(all_embeddings, dtype=np.float32)

    # L2-normalise each vector so dot product == cosine similarity
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-10, norms)  # avoid division by zero
    vectors = vectors / norms

    return vectors


def embed_texts(texts: List[str]) -> np.ndarray:
    """Embed document texts and return L2-normalised float32 vectors."""
    if not texts:
        raise ValueError("embed_texts received an empty list.")
    return _embed(texts)


def embed_query(query: str) -> np.ndarray:
    """
    Embed a single query string.

    Returns a 2-D ndarray of shape (1, embedding_dim) for FAISS compatibility.
    """
    if not query.strip():
        raise ValueError("embed_query received an empty query.")
    return _embed([query], is_query=True)
