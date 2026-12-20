"""LangChain helpers, security guards, and examples for IranRouter (iranrouter.com)."""

from langchain_iranrouter.client import SafeRedirectHandler, list_accessible_models
from langchain_iranrouter.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    IranRouterConfig,
    IranRouterConfigError,
    IranRouterError,
    explain_http_error,
    load_config,
    normalize_base_url,
    redact_secret,
    validate_api_key,
    validate_model_id,
    validate_timeout,
)
from langchain_iranrouter.helpers import (
    build_chat_kwargs,
    build_embeddings_kwargs,
    chunk_text,
    cosine_similarity,
    create_chat_model,
    create_embeddings,
    retrieve_top_k,
)

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "IranRouterConfig",
    "IranRouterConfigError",
    "IranRouterError",
    "SafeRedirectHandler",
    "build_chat_kwargs",
    "build_embeddings_kwargs",
    "chunk_text",
    "cosine_similarity",
    "create_chat_model",
    "create_embeddings",
    "explain_http_error",
    "list_accessible_models",
    "load_config",
    "normalize_base_url",
    "redact_secret",
    "retrieve_top_k",
    "validate_api_key",
    "validate_model_id",
    "validate_timeout",
]
