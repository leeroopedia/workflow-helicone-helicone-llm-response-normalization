"""
Mapper type definitions and provider enumerations.

Defines the MapperType union identifying which mapper to use for a given
request, the Provider enumeration of supported LLM providers, and the
MappedLLMRequest container that holds the complete normalized result.

Mirrors Helicone's MapperType, Provider, and MappedLLMRequest types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

from src.types.schema import LlmSchema, Message

# All supported mapper types, corresponding to different provider API formats
MapperType = Literal[
    "openai-chat",
    "openai-response",
    "anthropic-chat",
    "gemini-chat",
    "llama-chat",
    "vercel-chat",
    "black-forest-labs-image",
    "openai-assistant",
    "openai-image",
    "openai-moderation",
    "openai-embedding",
    "openai-instruct",
    "openai-realtime",
    "ai-gateway-chat",
    "ai-gateway-responses",
    "vector-db",
    "tool",
    "data",
    "unknown",
]

# All supported LLM providers
Provider = Literal[
    "OPENAI",
    "ANTHROPIC",
    "GOOGLE",
    "AZURE",
    "AWS",
    "GROQ",
    "TOGETHER",
    "OPENROUTER",
    "CUSTOM",
    "NVIDIA",
    "LLAMA",
    "VERCEL",
    "DEEPSEEK",
    "MISTRAL",
    "COHERE",
    "FIREWORKS",
    "PERPLEXITY",
    "REPLICATE",
    "ANYSCALE",
]


@dataclass
class LLMPreview:
    """Text preview summaries for quick display."""

    request: str = ""
    response: str = ""
    concatenated_messages: list[Message] = field(default_factory=list)
    full_request_text: Optional[Callable[[bool], str]] = None
    full_response_text: Optional[Callable[[bool], str]] = None


@dataclass
class HeliconeMetadata:
    """Telemetry and observability metadata."""

    request_id: str = ""
    path: str = ""
    country_code: Optional[str] = None
    cache_enabled: bool = False
    created_at: str = ""
    total_tokens: Optional[int] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    latency: Optional[int] = None
    user: Optional[str] = None
    status_code: int = 0
    status_type: str = "unknown"
    cost: Optional[float] = None
    provider: str = ""


@dataclass
class MappedLLMRequest:
    """
    The complete result of mapping a provider-specific request/response.

    Contains the normalized schema, preview text, raw payloads, and metadata.
    """

    _type: str
    id: str
    schema: LlmSchema
    preview: LLMPreview
    model: str
    raw: dict[str, Any] = field(default_factory=dict)
    helicone_metadata: Optional[HeliconeMetadata] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "_type": self._type,
            "id": self.id,
            "schema": self.schema.to_dict(),
            "preview": {
                "request": self.preview.request,
                "response": self.preview.response,
            },
            "model": self.model,
        }
