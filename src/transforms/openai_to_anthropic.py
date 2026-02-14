"""
OpenAI to Anthropic request transformation.

Converts OpenAI Chat Completions request format to Anthropic Messages API
format. Handles message restructuring, tool conversion, system message
extraction, reasoning/thinking blocks, and image format conversion.

Mirrors Helicone's toAnthropic from
packages/llm-mapper/transform/providers/openai/request/toAnthropic.ts
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)


def to_anthropic(
    openai_body: dict[str, Any],
    provider_model_id: Optional[str] = None,
    options: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Convert an OpenAI Chat Completions request to Anthropic Messages format.

    Handles:
    - System message extraction and consolidation
    - Message array restructuring (OpenAI messages -> Anthropic messages)
    - Tool/function definition conversion
    - max_completion_tokens -> max_tokens
    - stop_sequences mapping
    - tool_choice mapping (auto/none/specific)
    - Image content format conversion (data URIs)
    - Reasoning/thinking configuration

    Args:
        openai_body: OpenAI Chat Completions request body.
        provider_model_id: Optional model ID override for the Anthropic request.
        options: Optional dict with keys like 'include_cache_breakpoints'.

    Returns:
        Anthropic Messages API request body dict.

    Example:
        >>> openai_req = {
        ...     "model": "claude-3-5-sonnet-20241022",
        ...     "messages": [
        ...         {"role": "system", "content": "You are helpful."},
        ...         {"role": "user", "content": "Hello!"},
        ...     ],
        ...     "max_tokens": 1024,
        ... }
        >>> anthropic_req = to_anthropic(openai_req)
        >>> anthropic_req["system"]
        'You are helpful.'
        >>> anthropic_req["messages"][0]["role"]
        'user'
    """
    options = options or {}
    result: dict[str, Any] = {}

    # Model
    model = provider_model_id or openai_body.get("model", "")
    result["model"] = model

    # Extract system messages
    system_parts: list[str] = []
    non_system_messages: list[dict] = []

    for msg in openai_body.get("messages", []):
        if msg.get("role") in ("system", "developer"):
            content = msg.get("content", "")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        system_parts.append(part.get("text", ""))
                    elif isinstance(part, str):
                        system_parts.append(part)
            elif isinstance(content, str):
                system_parts.append(content)
        else:
            non_system_messages.append(msg)

    if system_parts:
        result["system"] = "\n\n".join(system_parts)

    # Convert messages
    result["messages"] = [
        _convert_message(msg) for msg in non_system_messages
    ]

    # Max tokens: OpenAI uses max_tokens or max_completion_tokens
    max_tokens = openai_body.get("max_completion_tokens") or openai_body.get("max_tokens")
    if max_tokens is not None:
        result["max_tokens"] = max_tokens
    else:
        # Anthropic requires max_tokens, default to a reasonable value
        result["max_tokens"] = 4096

    # Temperature
    if openai_body.get("temperature") is not None:
        result["temperature"] = openai_body["temperature"]

    # Top-p
    if openai_body.get("top_p") is not None:
        result["top_p"] = openai_body["top_p"]

    # Stop sequences: OpenAI uses string|string[], Anthropic uses string[]
    stop = openai_body.get("stop")
    if stop is not None:
        if isinstance(stop, str):
            result["stop_sequences"] = [stop]
        elif isinstance(stop, list):
            result["stop_sequences"] = stop

    # Stream
    if openai_body.get("stream") is not None:
        result["stream"] = openai_body["stream"]

    # Tools
    if openai_body.get("tools"):
        result["tools"] = [_convert_tool(tool) for tool in openai_body["tools"]]

    # Tool choice
    tool_choice = openai_body.get("tool_choice")
    if tool_choice is not None:
        result["tool_choice"] = _convert_tool_choice(tool_choice)

    # Reasoning / thinking (for extended thinking models)
    reasoning_effort = openai_body.get("reasoning_effort")
    if reasoning_effort:
        budget_map = {
            "low": 1024,
            "medium": 4096,
            "high": 16384,
        }
        result["thinking"] = {
            "type": "enabled",
            "budget_tokens": budget_map.get(reasoning_effort, 4096),
        }

    # Metadata
    if openai_body.get("user"):
        result["metadata"] = {"user_id": openai_body["user"]}

    return result


def _convert_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Convert a single OpenAI message to Anthropic format."""
    role = msg.get("role", "user")

    # Map OpenAI roles to Anthropic roles
    if role in ("function", "tool"):
        anthropic_msg: dict[str, Any] = {"role": "user"}
        content = msg.get("content", "")
        anthropic_msg["content"] = [
            {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": content if isinstance(content, str) else json.dumps(content),
            }
        ]
        return anthropic_msg

    anthropic_role = "assistant" if role == "assistant" else "user"
    content = msg.get("content")

    # Handle tool calls (assistant with function calls)
    if msg.get("tool_calls"):
        blocks: list[dict] = []
        if content:
            blocks.append({"type": "text", "text": str(content)})
        for tc in msg["tool_calls"]:
            func = tc.get("function", tc)
            args = func.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, TypeError):
                    args = {"raw": args}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.get("id", ""),
                    "name": func.get("name", ""),
                    "input": args,
                }
            )
        return {"role": anthropic_role, "content": blocks}

    # Handle array content (vision, multi-part)
    if isinstance(content, list):
        blocks = []
        for part in content:
            if not isinstance(part, dict):
                blocks.append({"type": "text", "text": str(part)})
                continue
            if part.get("type") == "text":
                blocks.append({"type": "text", "text": part.get("text", "")})
            elif part.get("type") == "image_url":
                img_url = part.get("image_url", {})
                url = img_url.get("url", "") if isinstance(img_url, dict) else str(img_url)
                # Convert data URI to Anthropic base64 format
                if url.startswith("data:"):
                    match = re.match(r"data:([^;]+);base64,(.*)", url)
                    if match:
                        blocks.append(
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": match.group(1),
                                    "data": match.group(2),
                                },
                            }
                        )
                    else:
                        blocks.append({"type": "text", "text": "[Unsupported image format]"})
                else:
                    blocks.append(
                        {
                            "type": "image",
                            "source": {"type": "url", "url": url},
                        }
                    )
            else:
                blocks.append({"type": "text", "text": json.dumps(part)})
        return {"role": anthropic_role, "content": blocks}

    # Simple text message
    return {
        "role": anthropic_role,
        "content": str(content or ""),
    }


def _convert_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """Convert an OpenAI tool definition to Anthropic format."""
    func = tool.get("function", tool)
    return {
        "name": func.get("name", ""),
        "description": func.get("description", ""),
        "input_schema": func.get("parameters", {"type": "object", "properties": {}}),
    }


def _convert_tool_choice(
    tool_choice: Any,
) -> dict[str, Any]:
    """Convert OpenAI tool_choice to Anthropic tool_choice."""
    if isinstance(tool_choice, str):
        mapping = {
            "auto": {"type": "auto"},
            "none": {"type": "auto"},  # Anthropic doesn't have "none", use auto
            "required": {"type": "any"},
        }
        return mapping.get(tool_choice, {"type": "auto"})

    if isinstance(tool_choice, dict):
        func = tool_choice.get("function", {})
        return {
            "type": "tool",
            "name": func.get("name", ""),
        }

    return {"type": "auto"}
