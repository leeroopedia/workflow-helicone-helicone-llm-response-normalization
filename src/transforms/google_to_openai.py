"""
Google Gemini to OpenAI response transformation.

Converts Google Gemini generateContent responses back to OpenAI Chat
Completions format. Used by the AI Gateway when routing to Google but
returning responses in OpenAI format.

Mirrors Helicone's toOpenAI from
packages/llm-mapper/transform/providers/google/response/toOpenai.ts
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


def google_response_to_openai(
    gemini_response: dict[str, Any],
) -> dict[str, Any]:
    """
    Convert a Gemini generateContent response to OpenAI Chat Completions format.

    Handles:
    - Candidates with parts -> choices[0].message
    - Function call parts -> tool_calls
    - usageMetadata -> usage
    - Finish reason mapping

    Args:
        gemini_response: Gemini generateContent response body.

    Returns:
        OpenAI Chat Completions response body dict.

    Example:
        >>> gemini_resp = {
        ...     "candidates": [{
        ...         "content": {"parts": [{"text": "Hello!"}], "role": "model"},
        ...         "finishReason": "STOP",
        ...     }],
        ...     "usageMetadata": {
        ...         "promptTokenCount": 10,
        ...         "candidatesTokenCount": 5,
        ...         "totalTokenCount": 15,
        ...     },
        ... }
        >>> openai_resp = google_response_to_openai(gemini_resp)
        >>> openai_resp["choices"][0]["message"]["content"]
        'Hello!'
    """
    if not gemini_response:
        return _empty_response()

    # Handle error responses
    if gemini_response.get("error"):
        return {
            "error": {
                "message": gemini_response["error"].get("message", "Unknown error"),
                "type": "api_error",
            }
        }

    candidates = gemini_response.get("candidates", [])
    choices: list[dict] = []

    for i, candidate in enumerate(candidates):
        content = candidate.get("content", {})
        parts = content.get("parts", [])

        text_parts: list[str] = []
        tool_calls: list[dict] = []

        for part in parts:
            if not isinstance(part, dict):
                continue

            if "text" in part:
                text_parts.append(part["text"])
            elif "functionCall" in part or "function_call" in part:
                fc = part.get("functionCall") or part.get("function_call", {})
                tool_calls.append(
                    {
                        "id": f"call_{i}_{len(tool_calls)}",
                        "type": "function",
                        "function": {
                            "name": fc.get("name", ""),
                            "arguments": json.dumps(fc.get("args", {})),
                        },
                    }
                )

        message: dict[str, Any] = {
            "role": "assistant",
            "content": "\n".join(text_parts) if text_parts else None,
        }

        if tool_calls:
            message["tool_calls"] = tool_calls

        finish_reason = _map_finish_reason(candidate.get("finishReason"))

        choices.append(
            {
                "index": i,
                "message": message,
                "finish_reason": finish_reason,
            }
        )

    # Map usage
    usage_metadata = gemini_response.get("usageMetadata", {})
    usage = {
        "prompt_tokens": usage_metadata.get("promptTokenCount", 0),
        "completion_tokens": usage_metadata.get("candidatesTokenCount", 0),
        "total_tokens": usage_metadata.get("totalTokenCount", 0),
    }

    return {
        "id": f"chatcmpl-gemini-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": gemini_response.get("modelVersion", ""),
        "choices": choices,
        "usage": usage,
    }


def _map_finish_reason(gemini_reason: str | None) -> str:
    """Map Gemini finishReason to OpenAI finish_reason."""
    mapping = {
        "STOP": "stop",
        "MAX_TOKENS": "length",
        "SAFETY": "content_filter",
        "RECITATION": "content_filter",
        "OTHER": "stop",
        "BLOCKLIST": "content_filter",
        "PROHIBITED_CONTENT": "content_filter",
        "SPII": "content_filter",
    }
    return mapping.get(gemini_reason or "", "stop")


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
