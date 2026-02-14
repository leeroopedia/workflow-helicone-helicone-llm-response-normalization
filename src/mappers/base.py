"""
Base mapper types and utilities shared across all provider mappers.

A MapperFn receives a request/response pair and returns a normalized
LlmSchema and LLMPreview.
"""

from __future__ import annotations

from typing import Any, Protocol

from src.types.schema import LlmSchema, Message
from src.types.mapper import LLMPreview


class MapperResult:
    """Result returned by a mapper function."""

    def __init__(self, schema: LlmSchema, preview: LLMPreview):
        self.schema = schema
        self.preview = preview


class MapperFn(Protocol):
    """Protocol for mapper functions."""

    def __call__(
        self,
        request: Any,
        response: Any,
        status_code: int,
        model: str,
    ) -> MapperResult: ...


def get_formatted_content(content: Any) -> str:
    """Format message content to a string, handling various types."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(item.get("text", ""))
                elif item.get("type") == "image_url":
                    parts.append("[Image]")
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return " ".join(parts)
    return str(content)


def message_to_text(message: Message) -> str:
    """Convert a Message to plain text for previews."""
    parts: list[str] = []

    if message.content_array:
        for sub in message.content_array:
            parts.append(message_to_text(sub).strip())

    if message.content:
        parts.append(message.content.strip())

    if message.tool_calls:
        for tc in message.tool_calls:
            parts.append(str(tc.arguments).strip())
            if tc.name:
                parts.append(tc.name.strip())

    if message.role:
        parts.append(message.role)
    if message.name:
        parts.append(message.name)

    return " ".join(p for p in parts if p)


MAX_PREVIEW_LENGTH = 1000
