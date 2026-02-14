"""
LLM Response Normalization Library

Normalizes heterogeneous LLM provider request/response formats into a unified
schema and transforms between provider formats for cross-provider routing.

Based on Helicone's llm-mapper package architecture.
"""

from src.types.schema import LlmSchema, Message, LLMRequestBody, LLMResponseBody
from src.types.mapper import MapperType, Provider, MappedLLMRequest
from src.detection.mapper_type import get_mapper_type, get_mapper_type_from_request
from src.mappers.registry import get_mapped_content, MAPPERS
from src.path_mapper.builder import MapperBuilder
from src.path_mapper.core import PathMapper
from src.transforms.openai_to_anthropic import to_anthropic
from src.transforms.openai_to_google import to_google
from src.transforms.anthropic_to_openai import anthropic_response_to_openai
from src.transforms.google_to_openai import google_response_to_openai

__version__ = "1.0.0"

__all__ = [
    "LlmSchema",
    "Message",
    "LLMRequestBody",
    "LLMResponseBody",
    "MapperType",
    "Provider",
    "MappedLLMRequest",
    "get_mapper_type",
    "get_mapper_type_from_request",
    "get_mapped_content",
    "MAPPERS",
    "MapperBuilder",
    "PathMapper",
    "to_anthropic",
    "to_google",
    "anthropic_response_to_openai",
    "google_response_to_openai",
]
