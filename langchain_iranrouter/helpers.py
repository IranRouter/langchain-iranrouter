"""Factory helpers for connecting LangChain ChatOpenAI and OpenAIEmbeddings to IranRouter."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from typing import Any

from langchain_iranrouter.config import (
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    IranRouterConfigError,
    normalize_base_url,
    validate_api_key,
    validate_model_id,
    validate_timeout,
)

_PROTECTED_EXTRA_KEYS = frozenset({"api_key", "base_url", "openai_api_key", "openai_api_base"})


def _check_extra_keys(extra: dict[str, Any]) -> None:
    overlap = _PROTECTED_EXTRA_KEYS.intersection(extra)
    if overlap:
        names = ", ".join(sorted(overlap))
        raise IranRouterConfigError(f"Pass {names} via explicit parameters, not extra kwargs.")


def build_chat_kwargs(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    streaming: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    **extra: Any,
) -> dict[str, Any]:
    """Validate and construct keyword arguments for langchain_openai.ChatOpenAI."""
    resolved_key = validate_api_key(api_key if api_key is not None else os.environ.get("IRANROUTER_API_KEY"))
    resolved_url = normalize_base_url(
        base_url if base_url is not None else os.environ.get("IRANROUTER_BASE_URL")
    )
    raw_model = model if model is not None else os.environ.get("IRANROUTER_MODEL")
    resolved_model = (
        DEFAULT_MODEL
        if raw_model is None or (isinstance(raw_model, str) and not raw_model.strip())
        else validate_model_id(raw_model, field="model")
    )
    resolved_timeout = validate_timeout(timeout)
    _check_extra_keys(extra)

    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "api_key": resolved_key,
        "base_url": resolved_url,
        "timeout": resolved_timeout,
        "streaming": bool(streaming),
    }

    if temperature is not None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise IranRouterConfigError("temperature must be a number between 0 and 2.")
        if not math.isfinite(temperature) or temperature < 0 or temperature > 2:
            raise IranRouterConfigError("temperature must be a number between 0 and 2.")
        kwargs["temperature"] = float(temperature)

    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise IranRouterConfigError("max_tokens must be a positive integer.")
        kwargs["max_tokens"] = max_tokens

    kwargs.update(extra)
    return kwargs


def create_chat_model(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    streaming: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    model_cls: Callable[..., Any] | None = None,
    **extra: Any,
) -> Any:
    """Create a ChatOpenAI instance pre-configured for IranRouter."""
    kwargs = build_chat_kwargs(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=streaming,
        timeout=timeout,
        **extra,
    )
    if model_cls is None:
        from langchain_openai import ChatOpenAI

        model_cls = ChatOpenAI
    return model_cls(**kwargs)


def build_embeddings_kwargs(
    *,
    model: str,
    api_key: str | None = None,
    base_url: str | None = None,
    check_embedding_ctx_length: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    **extra: Any,
) -> dict[str, Any]:
    """Validate and construct kwargs for OpenAIEmbeddings on OpenAI-compatible gateways."""
    resolved_key = validate_api_key(api_key if api_key is not None else os.environ.get("IRANROUTER_API_KEY"))
    resolved_url = normalize_base_url(
        base_url if base_url is not None else os.environ.get("IRANROUTER_BASE_URL")
    )
    resolved_model = validate_model_id(model, field="embedding model ID")
    resolved_timeout = validate_timeout(timeout)
    _check_extra_keys(extra)

    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "api_key": resolved_key,
        "base_url": resolved_url,
        "check_embedding_ctx_length": bool(check_embedding_ctx_length),
        "timeout": resolved_timeout,
    }
    kwargs.update(extra)
    return kwargs


def create_embeddings(
    *,
    model: str,
    api_key: str | None = None,
    base_url: str | None = None,
    check_embedding_ctx_length: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    embeddings_cls: Callable[..., Any] | None = None,
    **extra: Any,
) -> Any:
    """Create an OpenAIEmbeddings instance pre-configured for IranRouter."""
    kwargs = build_embeddings_kwargs(
        model=model,
        api_key=api_key,
        base_url=base_url,
        check_embedding_ctx_length=check_embedding_ctx_length,
        timeout=timeout,
        **extra,
    )
    if embeddings_cls is None:
        from langchain_openai import OpenAIEmbeddings

        embeddings_cls = OpenAIEmbeddings
    return embeddings_cls(**kwargs)


def chunk_text(text: str, *, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into overlapping windows suitable for minimal RAG pipelines."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length numeric vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have the same length.")
    for a, b in zip(vec_a, vec_b, strict=True):
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("Vectors must contain only finite numbers.")
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve_top_k(
    query_vec: Sequence[float],
    documents: Sequence[str],
    doc_vecs: Sequence[Sequence[float]],
    *,
    k: int = 3,
) -> list[tuple[str, float]]:
    """Rank documents by cosine similarity and return the top-k (text, score) pairs."""
    if len(documents) != len(doc_vecs):
        raise ValueError("documents and doc_vecs must have the same length.")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be positive.")
    scored = [(doc, cosine_similarity(query_vec, vec)) for doc, vec in zip(documents, doc_vecs, strict=True)]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:k]
