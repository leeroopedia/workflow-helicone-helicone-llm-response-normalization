"""
Anthropic Messages API mapper.

Normalizes Anthropic's Messages API format (including AWS Bedrock variants)
into the unified LlmSchema. Handles content arrays with text, tool_use,
tool_result blocks, thinking blocks, system prompts, and citations.

Mirrors Helicone's mapAnthropicRequest from packages/llm-mapper/mappers/anthropic/chat.ts
"""

from __future__ import annotations

import json
import logging
from typing import Any

from src.types.schema import (
    FunctionCall,
    LlmSchema,
    LLMRequestBody,
    LLMResponseBody,
    Message,
    Tool,
)
from src.types.mapper import LLMPreview
from src.mappers.base import MapperResult, get_formatted_content

logger = logging.getLogger(__name__)


def map_anthropic_request(
    request: Any,
    response: Any,
    status_code: int = 200,
    model: str = "",
) -> MapperResult:
    """
    Map an Anthropic Messages API request/response to LlmSchema.

    Args:
        request: Raw Anthropic request body dict.
        response: Raw Anthropic response body dict.
        status_code: HTTP response status code.
        model: Model name override.

    Returns:
        MapperResult with normalized schema and preview.
    """
    request = request or {}
    response = response or {}

    request_messages = _get_request_messages(request)
    response_data = _get_response_schema(response)

    # Normalize tools (Anthropic uses input_schema instead of parameters)
    tools = None
    if request.get("tools"):
        tools = [
            Tool(
                name=tool.get("name", ""),
                description=tool.get("description"),
                parameters=tool.get("input_schema"),
            )
            for tool in request["tools"]
        ]

    request_body = LLMRequestBody(
        model=request.get("model") or model,
        messages=request_messages,
        max_tokens=request.get("max_tokens"),
        tools=tools,
        tool_choice=request.get("tool_choice"),
    )

    schema = LlmSchema(request=request_body, response=response_data)

    req_preview = _get_request_text(request)
    resp_preview = _get_response_text(response, status_code)

    concatenated = list(request_messages)
    if response_data and response_data.messages:
        concatenated.extend(response_data.messages)

    preview = LLMPreview(
        request=req_preview,
        response=resp_preview,
        concatenated_messages=concatenated,
    )

    return MapperResult(schema=schema, preview=preview)


def _get_request_messages(request: dict[str, Any]) -> list[Message]:
    """
    Extract and normalize Anthropic request messages.

    Anthropic separates system prompt from messages, so we add it as
    a system role message if present.
    """
    messages: list[Message] = []

    # Anthropic system prompt is separate from the messages array
    system = request.get("system")
    if system:
        if isinstance(system, str):
            messages.append(
                Message(_type="message", role="system", content=system)
            )
        elif isinstance(system, list):
            # System can be an array of content blocks
            text_parts = []
            for block in system:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif isinstance(block, str):
                    text_parts.append(block)
            if text_parts:
                messages.append(
                    Message(_type="message", role="system", content="\n".join(text_parts))
                )

    for msg in request.get("messages", []):
        messages.append(_anthropic_msg_to_message(msg))

    return messages


def _anthropic_msg_to_message(msg: dict[str, Any]) -> Message:
    """Convert a single Anthropic message to unified format."""
    role = msg.get("role", "user")
    content = msg.get("content")

    # String content -> simple text message
    if isinstance(content, str):
        return Message(_type="message", role=role, content=content)

    # Array content -> may contain text, tool_use, tool_result, image, thinking
    if isinstance(content, list):
        sub_messages: list[Message] = []
        text_parts: list[str] = []

        for block in content:
            if not isinstance(block, dict):
                text_parts.append(str(block))
                continue

            block_type = block.get("type", "text")

            if block_type == "text":
                text_parts.append(block.get("text", ""))

            elif block_type == "thinking":
                # Extended thinking blocks
                text_parts.append(block.get("thinking", ""))

            elif block_type == "tool_use":
                # Tool call from the model
                sub_messages.append(
                    Message(
                        _type="functionCall",
                        role=role,
                        content="",
                        tool_calls=[
                            FunctionCall(
                                id=block.get("id"),
                                name=block.get("name", ""),
                                arguments=block.get("input", {}),
                            )
                        ],
                    )
                )

            elif block_type == "tool_result":
                # Tool result from the user
                result_content = block.get("content", "")
                if isinstance(result_content, list):
                    result_content = " ".join(
                        item.get("text", str(item))
                        if isinstance(item, dict)
                        else str(item)
                        for item in result_content
                    )
                sub_messages.append(
                    Message(
                        _type="function",
                        role=role,
                        content=str(result_content),
                        tool_call_id=block.get("tool_use_id"),
                    )
                )

            elif block_type == "image":
                source = block.get("source", {})
                if source.get("type") == "base64":
                    data_uri = f"data:{source.get('media_type', 'image/png')};base64,{source.get('data', '')}"
                    sub_messages.append(
                        Message(_type="image", role=role, content="", image_url=data_uri)
                    )
                elif source.get("type") == "url":
                    sub_messages.append(
                        Message(
                            _type="image",
                            role=role,
                            content="",
                            image_url=source.get("url", ""),
                        )
                    )

        # Combine text parts with sub-messages
        if text_parts and sub_messages:
            all_items: list[Message] = [
                Message(_type="message", role=role, content="\n".join(text_parts))
            ]
            all_items.extend(sub_messages)
            return Message(_type="contentArray", role=role, content_array=all_items)
        elif sub_messages:
            if len(sub_messages) == 1:
                return sub_messages[0]
            return Message(_type="contentArray", role=role, content_array=sub_messages)
        else:
            return Message(
                _type="message", role=role, content="\n".join(text_parts)
            )

    return Message(_type="message", role=role, content=str(content or ""))


def _get_response_schema(response: dict[str, Any]) -> LLMResponseBody:
    """Extract normalized response from Anthropic format."""
    if not response:
        return LLMResponseBody()

    if response.get("error"):
        return LLMResponseBody(
            error={"heliconeMessage": response["error"].get("message", str(response["error"]))}
        )

    messages: list[Message] = []

    # Handle AWS Bedrock Anthropic format
    bedrock_content = (
        response.get("output", {}).get("message", {}).get("content")
        if isinstance(response.get("output"), dict)
        else None
    )

    # Standard Anthropic format: content array at top level
    content = bedrock_content or response.get("content")

    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue

            block_type = block.get("type", "text")

            if block_type == "text":
                messages.append(
                    Message(
                        _type="message",
                        role="assistant",
                        content=block.get("text", ""),
                    )
                )
            elif block_type == "thinking":
                messages.append(
                    Message(
                        _type="message",
                        role="assistant",
                        content="",
                        reasoning=block.get("thinking", ""),
                    )
                )
            elif block_type == "tool_use":
                messages.append(
                    Message(
                        _type="functionCall",
                        role="assistant",
                        content="",
                        tool_calls=[
                            FunctionCall(
                                id=block.get("id"),
                                name=block.get("name", ""),
                                arguments=block.get("input", {}),
                            )
                        ],
                    )
                )

    # Legacy format: completion field
    elif response.get("completion"):
        messages.append(
            Message(
                _type="message",
                role="assistant",
                content=response["completion"],
            )
        )

    return LLMResponseBody(
        messages=messages,
        model=response.get("model"),
    )


def _get_request_text(request: dict[str, Any]) -> str:
    """Extract preview text from Anthropic request."""
    if request.get("tooLarge"):
        return "Helicone Message: Input too large"

    if request.get("prompt"):
        return str(request["prompt"])

    messages = request.get("messages")
    if isinstance(messages, list) and messages:
        last = messages[-1]
        content = last.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, dict):
                    texts.append(item.get("text", str(item)))
                else:
                    texts.append(str(item))
            return " ".join(texts)
    return ""


def _get_response_text(response: dict[str, Any], status_code: int) -> str:
    """Extract preview text from Anthropic response."""
    if not response:
        return ""
    if status_code == 0:
        return ""

    if response.get("error"):
        return response["error"].get("message", "")

    if status_code in (200, 201, -3):
        # Bedrock format
        bedrock_content = (
            response.get("output", {}).get("message", {}).get("content")
            if isinstance(response.get("output"), dict)
            else None
        )
        if bedrock_content and isinstance(bedrock_content, list):
            for item in bedrock_content:
                if isinstance(item, dict) and item.get("text"):
                    return item["text"]

        # Standard content array
        content = response.get("content")
        if isinstance(content, list):
            # Check for tool_use first
            for item in content:
                if isinstance(item, dict) and item.get("type") == "tool_use":
                    return f"{item.get('name', '')}({json.dumps(item.get('input', {}))})"
            # Then text
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text = (item.get("text") or "").strip()
                    if text:
                        return text

        # Legacy completion format
        if response.get("completion"):
            return response["completion"]

    return ""
