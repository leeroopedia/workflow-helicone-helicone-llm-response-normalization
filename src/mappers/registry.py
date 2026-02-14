"""
Mapper registry and orchestration.

Central registry mapping MapperType strings to their corresponding mapper
functions. The get_mapped_content() function is the main entry point for
normalizing any LLM request/response pair.

Mirrors Helicone's MAPPERS registry from packages/llm-mapper/utils/getMappedContent.ts
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

from src.types.schema import LlmSchema, LLMRequestBody, LLMResponseBody, Message
from src.types.mapper import LLMPreview, MappedLLMRequest
from src.mappers.base import MapperResult, MAX_PREVIEW_LENGTH, message_to_text
from src.mappers.openai.chat import map_openai_request
from src.mappers.anthropic.chat import map_anthropic_request
from src.mappers.gemini.chat import map_gemini_request
from src.detection.mapper_type import get_mapper_type_from_request

logger = logging.getLogger(__name__)

# Type alias for mapper functions
MapperFnType = Callable[[Any, Any, int, str], MapperResult]

# Registry of all supported mapper types and their implementations.
# Many types fall back to the OpenAI mapper since they use compatible formats.
MAPPERS: dict[str, MapperFnType] = {
    "ai-gateway-chat": map_openai_request,
    "ai-gateway-responses": map_openai_request,
    "openai-chat": map_openai_request,
    "openai-response": map_openai_request,
    "anthropic-chat": map_anthropic_request,
    "gemini-chat": map_gemini_request,
    "llama-chat": map_openai_request,      # Llama uses OpenAI-compatible format
    "vercel-chat": map_openai_request,     # Vercel AI SDK is OpenAI-compatible
    "openai-assistant": map_openai_request,
    "openai-image": map_openai_request,
    "openai-moderation": map_openai_request,
    "openai-embedding": map_openai_request,
    "openai-instruct": map_openai_request,
    "openai-realtime": map_openai_request,
    "black-forest-labs-image": map_openai_request,
    "vector-db": map_openai_request,
    "tool": map_openai_request,
    "data": map_openai_request,
    "unknown": map_openai_request,
}


def get_mapped_content(
    request_body: dict[str, Any],
    response_body: dict[str, Any],
    model: str,
    provider: str,
    status_code: int = 200,
    request_path: str = "",
    target_url: str | None = None,
    request_referrer: str | None = None,
    request_id: str = "",
    mapper_type: str | None = None,
) -> MappedLLMRequest:
    """
    Normalize an LLM request/response pair into a MappedLLMRequest.

    This is the main entry point for the normalization workflow:
    1. Detect the mapper type (or use the provided one)
    2. Apply the corresponding mapper
    3. Sanitize the output
    4. Return the complete MappedLLMRequest

    Args:
        request_body: Raw request body from the provider.
        response_body: Raw response body from the provider.
        model: Model name string.
        provider: Provider name (e.g., "OPENAI", "ANTHROPIC").
        status_code: HTTP response status code.
        request_path: The URL path of the request.
        target_url: The full target URL.
        request_referrer: The request referrer header.
        request_id: Unique request identifier.
        mapper_type: Override mapper type detection.

    Returns:
        MappedLLMRequest with normalized schema, preview, and metadata.
    """
    request_body = request_body or {}
    response_body = response_body or {}

    # Step 1: Detect mapper type
    if mapper_type is None:
        mapper_type = get_mapper_type_from_request(
            request_body=request_body,
            response_body=response_body,
            model=model,
            provider=provider,
            request_path=request_path,
            target_url=target_url,
            request_referrer=request_referrer,
            response_status=status_code,
        )

    # Step 2: Get the mapper function
    mapper = MAPPERS.get(mapper_type, MAPPERS["unknown"])

    # Step 3: Apply the mapper with error handling
    try:
        result = mapper(request_body, response_body, status_code, model)
    except Exception as e:
        logger.error("Mapper %s failed: %s", mapper_type, e)
        result = MapperResult(
            schema=LlmSchema(
                request=LLMRequestBody(prompt=f"Error: {e}"),
                response=None,
            ),
            preview=LLMPreview(
                request=json.dumps(request_body)[:MAX_PREVIEW_LENGTH],
                response=json.dumps(response_body)[:MAX_PREVIEW_LENGTH],
            ),
        )

    # Step 4: Sanitize
    sanitized_preview = _sanitize_preview(result.preview)

    return MappedLLMRequest(
        _type=mapper_type,
        id=request_id,
        schema=result.schema,
        preview=sanitized_preview,
        model=model,
        raw={"request": request_body, "response": response_body},
    )


def _sanitize_preview(preview: LLMPreview) -> LLMPreview:
    """Sanitize preview text for display."""
    return LLMPreview(
        request=(
            preview.request.replace("\n", " ")[:MAX_PREVIEW_LENGTH]
            if isinstance(preview.request, str)
            else str(preview.request)[:MAX_PREVIEW_LENGTH]
        ),
        response=(
            preview.response.replace("\n", " ")[:MAX_PREVIEW_LENGTH]
            if isinstance(preview.response, str)
            else str(preview.response)[:MAX_PREVIEW_LENGTH]
        ),
        concatenated_messages=preview.concatenated_messages,
    )
