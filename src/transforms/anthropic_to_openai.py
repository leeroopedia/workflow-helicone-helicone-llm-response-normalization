"""
Anthropic to OpenAI response transformation.

Converts Anthropic Messages API responses back to OpenAI Chat Completions
format. Used by the AI Gateway when routing to Anthropic but returning
responses in OpenAI format to the client.

Mirrors Helicone's toOpenAI from
packages/llm-mapper/transform/providers/anthropic/response/toOpenai.ts
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


def anthropic_response_to_openai(
    anthropic_response: dict[str, Any],
) -> dict[str, Any]:
    """
    Convert an Anthropic Messages API response to OpenAI Chat Completions format.

    Handles:
    - Content blocks (text, tool_use, thinking) -> choices[0].message
    - Usage mapping (input_tokens/output_tokens -> prompt_tokens/completion_tokens)
    - Finish reason mapping (end_turn -> stop, tool_use -> tool_calls, etc.)
    - Tool call format conversion

    Args:
        anthropic_response: Anthropic Messages API response body.

    Returns:
        OpenAI Chat Completions response body dict.

    Example:
        >>> anthropic_resp = {
        ...     "id": "msg_123",
        ...     "type": "message",
        ...     "role": "assistant",
        ...     "content": [{"type": "text", "text": "Hello!"}],
        ...     "model": "claude-3-5-sonnet-20241022",
        ...     "stop_reason": "end_turn",
        ...     "usage": {"input_tokens": 10, "output_tokens": 5},
        ... }
        >>> openai_resp = anthropic_response_to_openai(anthropic_resp)
        >>> openai_resp["choices"][0]["message"]["content"]
        'Hello!'
    """
    if not anthropic_response:
        return _empty_response()

    # Handle error responses
    if anthropic_response.get("error"):
        return {
            "error": {
                "message": anthropic_response["error"].get("message", "Unknown error"),
                "type": anthropic_response["error"].get("type", "api_error"),
            }
        }

    # Extract content blocks
    content_blocks = anthropic_response.get("content", [])
    if not isinstance(content_blocks, list):
        content_blocks = []

    # Build the message
    text_parts: list[str] = []
    tool_calls: list[dict] = []

    for block in content_blocks:
        if not isinstance(block, dict):
            continue

        block_type = block.get("type", "text")

        if block_type == "text":
            text_parts.append(block.get("text", ""))
        elif block_type == "thinking":
            # Extended thinking - include as reasoning in a compatible way
            pass  # OpenAI doesn't have a direct equivalent
        elif block_type == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input", {})),
                    },
                }
            )

    # Build the choice message
    message: dict[str, Any] = {
        "role": "assistant",
        "content": "\n".join(text_parts) if text_parts else None,
    }

    if tool_calls:
        message["tool_calls"] = tool_calls
        if not message["content"]:
            message["content"] = None

    # Map finish reason
    finish_reason = _map_finish_reason(anthropic_response.get("stop_reason"))

    # Map usage
    usage = _map_usage(anthropic_response.get("usage", {}))

    return {
        "id": f"chatcmpl-{anthropic_response.get('id', '')}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": anthropic_response.get("model", ""),
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }


def _map_finish_reason(stop_reason: str | None) -> str:
    """Map Anthropic stop_reason to OpenAI finish_reason."""
    mapping = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "tool_use": "tool_calls",
    }
    return mapping.get(stop_reason or "", "stop")


def _map_usage(anthropic_usage: dict[str, Any]) -> dict[str, int]:
    """Map Anthropic usage to OpenAI usage format."""
    input_tokens = anthropic_usage.get("input_tokens", 0)
    output_tokens = anthropic_usage.get("output_tokens", 0)
    cache_read = anthropic_usage.get("cache_read_input_tokens", 0)
    cache_creation = anthropic_usage.get("cache_creation_input_tokens", 0)

    return {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cache_read,
        },
    }


def _empty_response() -> dict[str, Any]:
    """Return an empty OpenAI-format response."""
    return {
        "id": "chatcmpl-empty",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "",
        "choices": [],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }
