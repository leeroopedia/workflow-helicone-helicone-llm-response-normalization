"""
Unified LLM schema type definitions.

These types define the normalized, provider-agnostic representation of LLM
request/response pairs. Every provider's native format is mapped into this
schema for consistent storage, display, and analysis.

Mirrors Helicone's LlmSchema from packages/llm-mapper/types.ts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class FunctionCall:
    """A tool/function call made by the model."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: Optional[str] = None


@dataclass
class Tool:
    """A tool definition available to the model."""

    name: str
    description: Optional[str] = None
    parameters: Optional[dict[str, Any]] = None
    strict: Optional[bool] = None


@dataclass
class Message:
    """
    Unified message format across all providers.

    Content types:
      - "message": Regular text message
      - "functionCall": A request for a function/tool call
      - "function": The result of a function/tool call
      - "image": Image content
      - "file": File attachment
      - "audio": Audio content
      - "contentArray": A container of multiple sub-messages
      - "autoInput": Auto-generated input
    """

    _type: str = "message"
    role: Optional[str] = None
    content: Optional[str] = None
    id: Optional[str] = None
    name: Optional[str] = None
    mime_type: Optional[str] = None
    tool_calls: Optional[list[FunctionCall]] = None
    tool_call_id: Optional[str] = None
    image_url: Optional[str] = None
    audio_data: Optional[str] = None
    content_array: Optional[list["Message"]] = None
    reasoning: Optional[str] = None
    annotations: Optional[list[dict[str, Any]]] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary, omitting None values."""
        result: dict[str, Any] = {"_type": self._type}
        if self.role is not None:
            result["role"] = self.role
        if self.content is not None:
            result["content"] = self.content
        if self.id is not None:
            result["id"] = self.id
        if self.name is not None:
            result["name"] = self.name
        if self.tool_calls is not None:
            result["tool_calls"] = [
                {"name": tc.name, "arguments": tc.arguments, "id": tc.id}
                for tc in self.tool_calls
            ]
        if self.tool_call_id is not None:
            result["tool_call_id"] = self.tool_call_id
        if self.image_url is not None:
            result["image_url"] = self.image_url
        if self.audio_data is not None:
            result["audio_data"] = self.audio_data
        if self.content_array is not None:
            result["contentArray"] = [m.to_dict() for m in self.content_array]
        if self.reasoning is not None:
            result["reasoning"] = self.reasoning
        if self.annotations is not None:
            result["annotations"] = self.annotations
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Message":
        """Deserialize from dictionary."""
        tool_calls = None
        if data.get("tool_calls"):
            tool_calls = [
                FunctionCall(
                    name=tc.get("name", ""),
                    arguments=tc.get("arguments", {}),
                    id=tc.get("id"),
                )
                for tc in data["tool_calls"]
            ]

        content_array = None
        if data.get("contentArray"):
            content_array = [cls.from_dict(m) for m in data["contentArray"]]

        return cls(
            _type=data.get("_type", "message"),
            role=data.get("role"),
            content=data.get("content"),
            id=data.get("id"),
            name=data.get("name"),
            mime_type=data.get("mime_type"),
            tool_calls=tool_calls,
            tool_call_id=data.get("tool_call_id"),
            image_url=data.get("image_url"),
            audio_data=data.get("audio_data"),
            content_array=content_array,
            reasoning=data.get("reasoning"),
            annotations=data.get("annotations"),
        )


@dataclass
class LLMRequestBody:
    """
    Normalized request body across all providers.

    Contains the unified representation of model parameters, messages,
    tools, and other request configuration.
    """

    model: Optional[str] = None
    messages: Optional[list[Message]] = None
    prompt: Optional[str] = None
    instructions: Optional[str] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    seed: Optional[int] = None
    stream: Optional[bool] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    stop: Optional[list[str] | str] = None
    reasoning_effort: Optional[str] = None
    tools: Optional[list[Tool]] = None
    tool_choice: Optional[dict[str, Any]] = None
    response_format: Optional[dict[str, Any]] = None
    provider: Optional[str] = None
    llm_type: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.model is not None:
            result["model"] = self.model
        if self.messages is not None:
            result["messages"] = [m.to_dict() for m in self.messages]
        if self.prompt is not None:
            result["prompt"] = self.prompt
        if self.max_tokens is not None:
            result["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            result["temperature"] = self.temperature
        if self.top_p is not None:
            result["top_p"] = self.top_p
        if self.stream is not None:
            result["stream"] = self.stream
        if self.tools is not None:
            result["tools"] = [
                {"name": t.name, "description": t.description, "parameters": t.parameters}
                for t in self.tools
            ]
        if self.tool_choice is not None:
            result["tool_choice"] = self.tool_choice
        if self.stop is not None:
            result["stop"] = self.stop
        if self.response_format is not None:
            result["response_format"] = self.response_format
        if self.reasoning_effort is not None:
            result["reasoning_effort"] = self.reasoning_effort
        return result


@dataclass
class LLMResponseBody:
    """
    Normalized response body across all providers.

    Contains the model's output messages, model identification, and
    any error information.
    """

    messages: Optional[list[Message]] = None
    model: Optional[str] = None
    error: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.messages is not None:
            result["messages"] = [m.to_dict() for m in self.messages]
        if self.model is not None:
            result["model"] = self.model
        if self.error is not None:
            result["error"] = self.error
        return result


@dataclass
class LlmSchema:
    """
    The unified schema combining normalized request and response.

    This is the core type that all provider-specific formats are normalized
    into. It provides a consistent structure regardless of the original
    provider: messages with standardized roles, token usage counts, model
    identification, and metadata.
    """

    request: LLMRequestBody
    response: Optional[LLMResponseBody] = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"request": self.request.to_dict()}
        if self.response is not None:
            result["response"] = self.response.to_dict()
        return result
