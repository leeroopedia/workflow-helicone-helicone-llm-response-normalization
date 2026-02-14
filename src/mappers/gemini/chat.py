"""
Google Gemini mapper.

Normalizes Google's Gemini generateContent API format into the unified
LlmSchema. Handles the contents/parts structure, function calls,
multi-turn conversations, and safety ratings.

Mirrors Helicone's mapGeminiPro from packages/llm-mapper/mappers/gemini/chat.ts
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


def map_gemini_request(
    request: Any,
    response: Any,
    status_code: int = 200,
    model: str = "",
) -> MapperResult:
    """
    Map a Google Gemini request/response to LlmSchema.

    Args:
        request: Raw Gemini request body dict.
        response: Raw Gemini response body dict.
        status_code: HTTP response status code.
        model: Model name override.

    Returns:
        MapperResult with normalized schema and preview.
    """
    request = request or {}
    response = response or {}

    request_messages = _get_request_messages(request)
    response_data = _get_response_schema(response)

    # Normalize tools (Gemini uses functionDeclarations)
    tools = None
    if request.get("tools"):
        tools = []
        for tool_group in request["tools"]:
            for func_decl in tool_group.get("functionDeclarations", tool_group.get("function_declarations", [])):
                tools.append(
                    Tool(
                        name=func_decl.get("name", ""),
                        description=func_decl.get("description"),
                        parameters=func_decl.get("parameters"),
                    )
                )

    request_body = LLMRequestBody(
        model=model or request.get("model"),
        messages=request_messages,
        temperature=request.get("generationConfig", {}).get("temperature"),
        max_tokens=request.get("generationConfig", {}).get("maxOutputTokens"),
        top_p=request.get("generationConfig", {}).get("topP"),
        tools=tools,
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


def _gemini_parts_to_message(role: str, parts: list[dict]) -> Message:
    """Convert Gemini parts array to a unified Message."""
    sub_messages: list[Message] = []
    text_parts: list[str] = []

    for part in parts:
        if "text" in part:
            text_parts.append(part["text"])
        elif "functionCall" in part or "function_call" in part:
            fc = part.get("functionCall") or part.get("function_call", {})
            sub_messages.append(
                Message(
                    _type="functionCall",
                    role=role,
                    content="",
                    tool_calls=[
                        FunctionCall(
                            name=fc.get("name", ""),
                            arguments=fc.get("args", {}),
                        )
                    ],
                )
            )
        elif "functionResponse" in part or "function_response" in part:
            fr = part.get("functionResponse") or part.get("function_response", {})
            sub_messages.append(
                Message(
                    _type="function",
                    role=role,
                    content=json.dumps(fr.get("response", {})),
                    name=fr.get("name", ""),
                )
            )
        elif "inlineData" in part or "inline_data" in part:
            data = part.get("inlineData") or part.get("inline_data", {})
            mime = data.get("mimeType", data.get("mime_type", "image/png"))
            b64 = data.get("data", "")
            sub_messages.append(
                Message(
                    _type="image",
                    role=role,
                    content="",
                    image_url=f"data:{mime};base64,{b64}",
                )
            )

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
        return Message(_type="message", role=role, content="\n".join(text_parts))


def _get_request_messages(request: dict[str, Any]) -> list[Message]:
    """Extract and normalize Gemini request messages."""
    messages: list[Message] = []

    # System instruction
    sys_inst = request.get("systemInstruction") or request.get("system_instruction")
    if sys_inst:
        parts = sys_inst.get("parts", [])
        text = " ".join(p.get("text", "") for p in parts if isinstance(p, dict))
        if text:
            messages.append(Message(_type="message", role="system", content=text))

    # Content messages
    contents = request.get("contents", [])
    for content_item in contents:
        role_map = {"user": "user", "model": "assistant"}
        role = role_map.get(content_item.get("role", "user"), content_item.get("role", "user"))
        parts = content_item.get("parts", [])
        if parts:
            messages.append(_gemini_parts_to_message(role, parts))

    return messages


def _get_response_schema(response: dict[str, Any]) -> LLMResponseBody:
    """Extract normalized response from Gemini format."""
    if not response:
        return LLMResponseBody()

    if response.get("error"):
        return LLMResponseBody(
            error={"heliconeMessage": response["error"].get("message", str(response["error"]))}
        )

    messages: list[Message] = []

    candidates = response.get("candidates", [])
    for candidate in candidates:
        content = candidate.get("content", {})
        parts = content.get("parts", [])
        if parts:
            messages.append(_gemini_parts_to_message("assistant", parts))

    model_version = response.get("modelVersion")

    return LLMResponseBody(messages=messages, model=model_version)


def _get_request_text(request: dict[str, Any]) -> str:
    """Extract preview text from Gemini request."""
    contents = request.get("contents", [])
    if not contents:
        return ""
    last = contents[-1]
    parts = last.get("parts", [])
    texts = [p.get("text", "") for p in parts if isinstance(p, dict) and "text" in p]
    return " ".join(texts)


def _get_response_text(response: dict[str, Any], status_code: int) -> str:
    """Extract preview text from Gemini response."""
    if not response or status_code == 0:
        return ""
    if response.get("error"):
        return response["error"].get("message", "")
    candidates = response.get("candidates", [])
    if candidates:
        parts = candidates[0].get("content", {}).get("parts", [])
        texts = [p.get("text", "") for p in parts if isinstance(p, dict) and "text" in p]
        return " ".join(texts)
    return ""
