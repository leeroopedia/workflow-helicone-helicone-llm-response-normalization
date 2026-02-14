"""
OpenAI to Google Gemini request transformation.

Converts OpenAI Chat Completions request format to Google Gemini
generateContent format. Handles content parts, thinking config, tool
definitions, response format, and system instructions.

Mirrors Helicone's toGoogle from
packages/llm-mapper/transform/providers/openai/request/toGoogle.ts
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)


def to_google(
    openai_body: dict[str, Any],
    provider_model_id: Optional[str] = None,
) -> dict[str, Any]:
    """
    Convert an OpenAI Chat Completions request to Gemini generateContent format.

    Handles:
    - System message -> systemInstruction
    - Messages array -> contents with parts
    - Tool definitions -> functionDeclarations
    - response_format -> generationConfig
    - Temperature, top_p, max_tokens -> generationConfig
    - Image content parts

    Args:
        openai_body: OpenAI Chat Completions request body.
        provider_model_id: Optional model ID override.

    Returns:
        Google Gemini generateContent request body dict.

    Example:
        >>> openai_req = {
        ...     "model": "gemini-1.5-pro",
        ...     "messages": [
        ...         {"role": "system", "content": "Be concise."},
        ...         {"role": "user", "content": "Explain gravity."},
        ...     ],
        ...     "temperature": 0.7,
        ... }
        >>> gemini_req = to_google(openai_req)
        >>> gemini_req["systemInstruction"]["parts"][0]["text"]
        'Be concise.'
    """
    result: dict[str, Any] = {}

    # Extract system messages -> systemInstruction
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
        result["systemInstruction"] = {
            "parts": [{"text": "\n\n".join(system_parts)}]
        }

    # Convert messages -> contents
    contents: list[dict] = []
    for msg in non_system_messages:
        contents.append(_convert_message(msg))
    result["contents"] = contents

    # Generation config
    gen_config: dict[str, Any] = {}
    if openai_body.get("temperature") is not None:
        gen_config["temperature"] = openai_body["temperature"]
    if openai_body.get("top_p") is not None:
        gen_config["topP"] = openai_body["top_p"]

    max_tokens = openai_body.get("max_completion_tokens") or openai_body.get("max_tokens")
    if max_tokens is not None:
        gen_config["maxOutputTokens"] = max_tokens

    # Stop sequences
    stop = openai_body.get("stop")
    if stop:
        if isinstance(stop, str):
            gen_config["stopSequences"] = [stop]
        elif isinstance(stop, list):
            gen_config["stopSequences"] = stop

    # Response format -> response schema
    resp_format = openai_body.get("response_format")
    if resp_format:
        if resp_format.get("type") == "json_object":
            gen_config["responseMimeType"] = "application/json"
        elif resp_format.get("type") == "json_schema":
            gen_config["responseMimeType"] = "application/json"
            if resp_format.get("json_schema"):
                gen_config["responseSchema"] = resp_format["json_schema"].get("schema", {})

    if gen_config:
        result["generationConfig"] = gen_config

    # Tools -> function declarations
    if openai_body.get("tools"):
        func_decls = []
        for tool in openai_body["tools"]:
            func = tool.get("function", tool)
            decl: dict[str, Any] = {"name": func.get("name", "")}
            if func.get("description"):
                decl["description"] = func["description"]
            if func.get("parameters"):
                decl["parameters"] = func["parameters"]
            func_decls.append(decl)
        result["tools"] = [{"functionDeclarations": func_decls}]

    # Tool choice
    tool_choice = openai_body.get("tool_choice")
    if tool_choice and openai_body.get("tools"):
        if isinstance(tool_choice, str):
            mode_map = {
                "auto": "AUTO",
                "none": "NONE",
                "required": "ANY",
            }
            if tool_choice in mode_map:
                result["toolConfig"] = {
                    "functionCallingConfig": {"mode": mode_map[tool_choice]}
                }
        elif isinstance(tool_choice, dict):
            func_name = tool_choice.get("function", {}).get("name", "")
            if func_name:
                result["toolConfig"] = {
                    "functionCallingConfig": {
                        "mode": "ANY",
                        "allowedFunctionNames": [func_name],
                    }
                }

    # Thinking config for reasoning models
    reasoning_effort = openai_body.get("reasoning_effort")
    if reasoning_effort:
        budget_map = {
            "low": 1024,
            "medium": 4096,
            "high": 16384,
        }
        result["thinkingConfig"] = {
            "thinkingBudget": budget_map.get(reasoning_effort, 4096),
        }

    return result


def _convert_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Convert a single OpenAI message to Gemini format."""
    role_map = {"user": "user", "assistant": "model", "tool": "user", "function": "user"}
    role = role_map.get(msg.get("role", "user"), "user")

    content = msg.get("content")

    # Tool response
    if msg.get("role") in ("tool", "function"):
        response_data = content
        if isinstance(response_data, str):
            try:
                response_data = json.loads(response_data)
            except (json.JSONDecodeError, TypeError):
                response_data = {"result": response_data}
        return {
            "role": role,
            "parts": [
                {
                    "functionResponse": {
                        "name": msg.get("name", msg.get("tool_call_id", "")),
                        "response": response_data if isinstance(response_data, dict) else {"result": str(response_data)},
                    }
                }
            ],
        }

    # Tool calls from assistant
    if msg.get("tool_calls"):
        parts: list[dict] = []
        if content:
            parts.append({"text": str(content)})
        for tc in msg["tool_calls"]:
            func = tc.get("function", tc)
            args = func.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, TypeError):
                    args = {"raw": args}
            parts.append(
                {
                    "functionCall": {
                        "name": func.get("name", ""),
                        "args": args,
                    }
                }
            )
        return {"role": role, "parts": parts}

    # Array content (vision, multi-part)
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                parts.append({"text": str(part)})
                continue
            if part.get("type") == "text":
                parts.append({"text": part.get("text", "")})
            elif part.get("type") == "image_url":
                img_url = part.get("image_url", {})
                url = img_url.get("url", "") if isinstance(img_url, dict) else str(img_url)
                if url.startswith("data:"):
                    match = re.match(r"data:([^;]+);base64,(.*)", url)
                    if match:
                        parts.append(
                            {
                                "inlineData": {
                                    "mimeType": match.group(1),
                                    "data": match.group(2),
                                }
                            }
                        )
                else:
                    parts.append({"text": f"[Image: {url}]"})
            else:
                parts.append({"text": json.dumps(part)})
        return {"role": role, "parts": parts}

    # Simple text
    return {
        "role": role,
        "parts": [{"text": str(content or "")}],
    }
