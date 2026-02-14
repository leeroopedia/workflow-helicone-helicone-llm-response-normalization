"""
Mapper Type Detection

Determines which mapper to use for a given LLM request by examining the
request URL path, target provider, model name, and response structure.

This is Step 1 of the LLM Response Normalization workflow. The detection
maps to one of 20+ mapper types: openai-chat, anthropic-chat, gemini-chat,
openai-image, openai-embedding, etc.

Mirrors Helicone's getMapperType() from packages/llm-mapper/utils/getMapperType.ts
"""

from __future__ import annotations

import re
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def get_mapper_type_from_request(
    request_body: dict[str, Any],
    response_body: dict[str, Any],
    model: str,
    provider: str,
    request_path: str = "",
    target_url: Optional[str] = None,
    request_referrer: Optional[str] = None,
    response_status: int = 200,
) -> str:
    """
    Detect the mapper type from a full request context.

    This is the high-level entry point that checks special types first
    (vector_db, tool, data, AI gateway), then delegates to get_mapper_type
    for model/provider-based detection.

    Args:
        request_body: The raw request body dict.
        response_body: The raw response body dict.
        model: The model name string.
        provider: The provider name (e.g., "OPENAI", "ANTHROPIC").
        request_path: The URL path of the request.
        target_url: The full target URL.
        request_referrer: The request referrer header.
        response_status: HTTP response status code.

    Returns:
        A MapperType string identifying the correct mapper.
    """
    # Check special event types first
    req_type = request_body.get("_type")
    if req_type == "vector_db":
        return "vector-db"
    if req_type == "tool":
        return "tool"
    if req_type == "data":
        return "data"

    # Check for AI Gateway routing
    if request_referrer == "ai-gateway":
        body_mapping = request_body.get("ai_gateway_body_mapping")
        if body_mapping == "RESPONSES":
            return "ai-gateway-responses"
        elif body_mapping == "OPENAI":
            return "ai-gateway-chat"

    # Check for OpenAI Assistant responses
    if response_body:
        if (
            response_body.get("object") == "thread.run"
            or response_body.get("assistant_id")
            or response_body.get("thread_id")
        ):
            return "openai-assistant"

        # Check for realtime responses
        if response_body.get("object") == "realtime.session":
            return "openai-realtime"

    # Check if it's an assistant request
    is_assistant = _is_assistant_request(request_body, response_body)

    return get_mapper_type(
        model=model,
        provider=provider,
        path=request_path,
        is_assistant=is_assistant,
        target_url=target_url,
        request_referrer=request_referrer,
    )


def get_mapper_type(
    model: str,
    provider: str,
    path: Optional[str] = None,
    is_assistant: bool = False,
    target_url: Optional[str] = None,
    request_referrer: Optional[str] = None,
) -> str:
    """
    Detect mapper type based on model name and provider.

    Uses a priority-ordered chain of checks:
    1. Google with OpenAI-compatible endpoint -> openai-chat
    2. Vercel provider -> vercel-chat
    3. Missing/invalid model -> openai-chat (default)
    4. OpenAI Responses API path -> openai-response
    5. DeepSeek models -> openai-chat (OpenAI-compatible)
    6. Special model prefixes (vector_db, tool:, data:)
    7. GPT instruct models
    8. Black Forest Labs image models
    9. Pattern matching for GPT, Mistral, Meta-Llama models
    10. Claude/Anthropic models
    11. Llama API models
    12. Gemini/Google models
    13. DALL-E/image generation models
    14. Moderation and embedding models
    15. Default fallback: openai-chat

    Args:
        model: The model name string.
        provider: The provider name.
        path: The request URL path.
        is_assistant: Whether it's an OpenAI assistant thread.
        target_url: The full target URL.
        request_referrer: The request referrer.

    Returns:
        A MapperType string.
    """
    # Google with OpenAI-compatible chat/completions endpoint
    if target_url and "chat/completions" in target_url and provider == "GOOGLE":
        return "openai-chat"

    if provider == "VERCEL":
        return "vercel-chat"

    if not model or not isinstance(model, str):
        return "openai-chat"

    # OpenAI Responses API
    if target_url and "/v1/response" in target_url and provider == "OPENAI":
        return "openai-response"

    # DeepSeek uses OpenAI-compatible format
    if "deepseek" in model:
        return "openai-chat"

    if model == "vector_db":
        return "vector-db"

    if model.startswith("tool:"):
        return "tool"

    if model.startswith("data:"):
        return "data"

    # GPT-3.5-turbo-instruct
    if re.match(r"^gpt-3\.5-turbo-instruct", model):
        return "openai-instruct"

    # Black Forest Labs FLUX image model
    if model == "black-forest-labs/FLUX.1-schnell":
        return "black-forest-labs-image"

    # OpenAI-compatible providers and specific model patterns
    openai_compatible = _is_openai_compatible(model, provider, path)
    if openai_compatible is not None:
        return openai_compatible

    # Anthropic/Claude models (regardless of provider)
    if _is_anthropic_model(model, provider):
        return "anthropic-chat"

    if provider == "NVIDIA":
        return "openai-chat"

    # Llama API models
    if re.match(r"^Llama", model) or "Llama" in model or provider == "LLAMA":
        return "llama-chat"

    if is_assistant:
        return "openai-assistant"

    # Gemini/Google models
    if model.lower().find("gemini") >= 0 or provider == "GOOGLE":
        if provider == "OPENAI":
            return "openai-chat"
        return "gemini-chat"

    # DALL-E and image generation
    if model in ("dall-e-3", "dall-e-2") or model.startswith("gpt-image-1"):
        return "openai-image"

    # Text moderation
    if re.match(r"^text-moderation(-[\w+]|-\d+)?$", model):
        return "openai-moderation"

    # Text embeddings
    if re.match(r"^text-embedding", model):
        return "openai-embedding"

    # Default: most providers use OpenAI-compatible format
    logger.debug("Defaulting to openai-chat for model=%s provider=%s", model, provider)
    return "openai-chat"


def _is_assistant_request(
    request_body: dict[str, Any], response_body: dict[str, Any]
) -> bool:
    """Check if the request is an OpenAI Assistant request."""
    if not request_body or not response_body:
        return False
    return (
        "assistant_id" in request_body
        or "metadata" in request_body
        or "metadata" in response_body
        or (
            isinstance(response_body.get("data"), list)
            and any("metadata" in item for item in response_body["data"])
        )
    )


def _is_openai_compatible(
    model: str, provider: str, path: Optional[str]
) -> Optional[str]:
    """
    Check if the model/provider combination uses OpenAI-compatible format.

    Returns "openai-chat", "anthropic-chat", or None if not matched.
    """
    is_mistral = bool(re.match(r"^mistralai/Mistral-7B-Instruct-v\d+\.\d+$", model))
    is_gpt = bool(
        re.match(
            r"^(ft:)?gpt-(4|3\.5|35)(?!-turbo-instruct)(-turbo)?(-\d{2}k)?(-\d{4})?",
            model,
        )
    )
    is_o1 = bool(re.match(r"^o1-(preview|mini)(-\d{4}-\d{2}-\d{2})?$", model))
    is_meta_llama = bool(re.match(r"^meta-llama/.*", model, re.IGNORECASE))
    is_vision = model in ("gpt-4-vision-preview", "gpt-4-1106-vision-preview")
    is_openai_compat_provider = provider in (
        "OPENROUTER",
        "CUSTOM",
        "GROQ",
        "TOGETHER",
        "TOGETHERAI",
    )
    has_oai2ant_path = path and "oai2ant" in path

    if any(
        [
            is_mistral,
            is_gpt,
            is_o1,
            is_meta_llama,
            is_openai_compat_provider,
            has_oai2ant_path,
            is_vision,
        ]
    ):
        # Special case: Claude model on CUSTOM provider
        if provider == "CUSTOM" and re.match(r"^claude", model):
            return "anthropic-chat"
        return "openai-chat"

    return None


def _is_anthropic_model(model: str, provider: str) -> bool:
    """Check if the model is an Anthropic/Claude model."""
    return (
        bool(re.match(r"^claude", model))
        or "claude" in model
        or "anthropic" in model
        or provider == "ANTHROPIC"
        or (provider == "AWS" and ("claude" in model or "anthropic" in model))
    )
