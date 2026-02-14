"""
OpenAI Chat Completions mapper.

Normalizes OpenAI Chat Completions API request/response format into the
unified LlmSchema. Handles tool calls, function calls, image content,
array content blocks, streaming chunks, and reasoning fields.

Mirrors Helicone's mapOpenAIRequest from packages/llm-mapper/mappers/openai/chat.ts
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


def map_openai_request(
    request: Any,
    response: Any,
    status_code: int = 200,
    model: str = "",
) -> MapperResult:
    """
    Map an OpenAI Chat Completions request/response to LlmSchema.

    Args:
        request: Raw OpenAI request body dict.
        response: Raw OpenAI response body dict.
        status_code: HTTP response status code.
        model: Model name override.

    Returns:
        MapperResult with normalized schema and preview.
    """
    request = request or {}
    response = response or {}

    request_messages = _get_request_messages(request)
    response_data = _get_response_schema(response)

    # Normalize tools
    tools = None
    if request.get("tools"):
        tools = []
        for tool in request["tools"]:
            func = tool.get("function", tool)
            tools.append(
                Tool(
                    name=func.get("name", tool.get("name", "")),
                    description=func.get("description", tool.get("description")),
                    parameters=func.get("parameters", tool.get("parameters")),
                )
            )

    request_body = LLMRequestBody(
        model=model or request.get("model"),
        messages=request_messages,
        max_tokens=request.get("max_tokens"),
        temperature=request.get("temperature"),
        top_p=request.get("top_p"),
        frequency_penalty=request.get("frequency_penalty"),
        presence_penalty=request.get("presence_penalty"),
        stop=request.get("stop"),
        tools=tools,
        tool_choice=request.get("tool_choice"),
        response_format=request.get("response_format"),
        reasoning_effort=request.get("reasoning_effort"),
    )

    schema = LlmSchema(request=request_body, response=response_data)

    # Build preview text
    req_preview = _get_request_text(request)
    resp_preview = _get_response_text(response, status_code, model)

    concatenated = list(request_messages)
    if response_data and response_data.messages:
        concatenated.extend(response_data.messages)

    preview = LLMPreview(
        request=req_preview,
        response=resp_preview,
        concatenated_messages=concatenated,
    )

    return MapperResult(schema=schema, preview=preview)


def openai_message_to_helicone(msg: dict[str, Any]) -> Message:
    """Convert a single OpenAI message to the unified Message format."""
    # Function call / tool call messages
    if msg.get("function_call") or msg.get("tool_calls"):
        tool_calls = []
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                func = tc.get("function", tc)
                args = func.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        args = {"raw": args}
                tool_calls.append(
                    FunctionCall(
                        id=tc.get("id"),
                        name=func.get("name", ""),
                        arguments=args,
                    )
                )
        elif msg.get("function_call"):
            fc = msg["function_call"]
            args = fc.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, TypeError):
                    args = {"raw": args}
            tool_calls.append(
                FunctionCall(
                    id=None,
                    name=fc.get("name", ""),
                    arguments=args,
                )
            )

        return Message(
            _type="functionCall",
            role=msg.get("role", "assistant"),
            content=get_formatted_content(msg.get("content", "")),
            tool_calls=tool_calls,
        )

    # Tool/function response messages
    if msg.get("role") in ("tool", "function"):
        return Message(
            _type="function",
            role=msg.get("role", "tool"),
            content=get_formatted_content(msg.get("content", "")),
            name=msg.get("name"),
            tool_call_id=msg.get("tool_call_id"),
        )

    # Array content (e.g., vision messages with text + images)
    if isinstance(msg.get("content"), list):
        content_items = []
        for item in msg["content"]:
            if item.get("type") == "text":
                content_items.append(
                    Message(
                        _type="message",
                        role=msg.get("role", "user"),
                        content=item.get("text", ""),
                    )
                )
            elif item.get("type") == "image_url":
                content_items.append(
                    Message(
                        _type="image",
                        role=msg.get("role", "user"),
                        content="",
                        image_url=(
                            item.get("image_url", {}).get("url", "")
                            if isinstance(item.get("image_url"), dict)
                            else item.get("image_url", "")
                        ),
                    )
                )
            else:
                content_items.append(
                    Message(
                        _type="message",
                        role=msg.get("role", "user"),
                        content=json.dumps(item),
                    )
                )
        return Message(
            _type="contentArray",
            role=msg.get("role"),
            content_array=content_items,
        )

    # Single image content
    content = msg.get("content")
    if isinstance(content, dict) and content.get("type") == "image_url":
        img_url = content.get("image_url", {})
        url = img_url.get("url", "") if isinstance(img_url, dict) else str(img_url)
        return Message(
            _type="image",
            role=msg.get("role"),
            content=content.get("text", ""),
            image_url=url,
        )

    # Standard text message
    annotations = None
    if msg.get("annotations"):
        annotations = [
            {
                "type": ann.get("type", "url_citation"),
                "url": (ann.get("url_citation") or {}).get("url", ann.get("url", "")),
                "title": (ann.get("url_citation") or {}).get("title", ann.get("title", "")),
            }
            for ann in msg["annotations"]
        ]

    return Message(
        _type="message",
        role=msg.get("role", "user"),
        content=get_formatted_content(content),
        reasoning=msg.get("reasoning", ""),
        annotations=annotations,
    )


def _get_request_messages(request: dict[str, Any]) -> list[Message]:
    """Extract and normalize request messages."""
    messages = request.get("messages")
    if not isinstance(messages, list):
        return []
    return [openai_message_to_helicone(msg) for msg in messages]


def _get_response_schema(response: dict[str, Any]) -> LLMResponseBody:
    """Extract normalized response data."""
    if not response:
        return LLMResponseBody()

    if "error" in response:
        error_data = response["error"]
        return LLMResponseBody(
            error={
                "heliconeMessage": (
                    error_data.get("heliconeMessage")
                    if isinstance(error_data, dict)
                    else str(error_data)
                )
            }
        )

    choices = response.get("choices")
    if not isinstance(choices, list):
        return LLMResponseBody(model=response.get("model"))

    messages = []
    for choice in choices:
        msg = choice.get("message")
        if msg:
            messages.append(openai_message_to_helicone(msg))

    return LLMResponseBody(
        messages=messages,
        model=response.get("model"),
    )


def _get_request_text(request: dict[str, Any]) -> str:
    """Extract preview text from request."""
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return ""
    last = messages[-1]
    content = last.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [
            item.get("text", "[Image]" if item.get("type") == "image_url" else str(item))
            for item in content
            if isinstance(item, dict)
        ]
        return " ".join(texts)
    return str(content)


def _get_response_text(response: dict[str, Any], status_code: int, model: str) -> str:
    """Extract preview text from response."""
    if not response:
        return ""
    if status_code == 0:
        return ""
    if "error" in response:
        err = response["error"]
        if isinstance(err, dict):
            return err.get("heliconeMessage", err.get("message", ""))
        return str(err)
    if status_code not in (200, 201, -3):
        return response.get("error", {}).get("message", "")

    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message", {})
        content = msg.get("content")
        if content:
            return str(content)
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            parts = []
            for tc in tool_calls:
                func = tc.get("function", tc)
                parts.append(f"{func.get('name', '')}({json.dumps(func.get('arguments', {}))})")
            return "; ".join(parts)
    return ""
