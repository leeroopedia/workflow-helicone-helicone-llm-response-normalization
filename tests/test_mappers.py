"""Tests for provider mappers."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.mappers.openai.chat import map_openai_request
from src.mappers.anthropic.chat import map_anthropic_request
from src.mappers.gemini.chat import map_gemini_request
from src.mappers.registry import get_mapped_content


class TestOpenAIMapper:
    """Tests for the OpenAI Chat Completions mapper."""

    def test_basic_chat(self) -> None:
        result = map_openai_request(
            request={
                "model": "gpt-4o",
                "messages": [
                    {"role": "user", "content": "Hello"},
                ],
            },
            response={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Hi there!",
                        }
                    }
                ],
                "model": "gpt-4o-2024-08-06",
            },
            status_code=200,
            model="gpt-4o",
        )

        assert result.schema.request.model == "gpt-4o"
        assert len(result.schema.request.messages) == 1
        assert result.schema.request.messages[0].content == "Hello"
        assert result.schema.response.messages[0].content == "Hi there!"

    def test_tool_call(self) -> None:
        result = map_openai_request(
            request={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Get weather"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather",
                            "parameters": {"type": "object"},
                        },
                    }
                ],
            },
            response={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_123",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"location": "SF"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            status_code=200,
            model="gpt-4o",
        )

        assert result.schema.request.tools is not None
        assert result.schema.request.tools[0].name == "get_weather"
        resp_msg = result.schema.response.messages[0]
        assert resp_msg._type == "functionCall"
        assert resp_msg.tool_calls[0].name == "get_weather"

    def test_error_response(self) -> None:
        result = map_openai_request(
            request={"model": "gpt-4o", "messages": []},
            response={"error": {"message": "Rate limit exceeded"}},
            status_code=429,
            model="gpt-4o",
        )
        assert result.schema.response.error is not None

    def test_system_message(self) -> None:
        result = map_openai_request(
            request={
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": "You are helpful"},
                    {"role": "user", "content": "Hi"},
                ],
            },
            response={"choices": [{"message": {"role": "assistant", "content": "Hello"}}]},
            status_code=200,
            model="gpt-4o",
        )

        assert len(result.schema.request.messages) == 2
        assert result.schema.request.messages[0].role == "system"


class TestAnthropicMapper:
    """Tests for the Anthropic Messages API mapper."""

    def test_basic_chat(self) -> None:
        result = map_anthropic_request(
            request={
                "model": "claude-3-5-sonnet-20241022",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": "Hello"}],
            },
            response={
                "content": [{"type": "text", "text": "Hi there!"}],
                "model": "claude-3-5-sonnet-20241022",
                "stop_reason": "end_turn",
            },
            status_code=200,
            model="claude-3-5-sonnet-20241022",
        )

        assert result.schema.request.model == "claude-3-5-sonnet-20241022"
        assert result.schema.response.messages[0].content == "Hi there!"

    def test_system_prompt(self) -> None:
        result = map_anthropic_request(
            request={
                "model": "claude-3-5-sonnet-20241022",
                "max_tokens": 1024,
                "system": "You are a helpful assistant.",
                "messages": [{"role": "user", "content": "Hi"}],
            },
            response={
                "content": [{"type": "text", "text": "Hello!"}],
                "model": "claude-3-5-sonnet-20241022",
            },
            status_code=200,
            model="claude-3-5-sonnet-20241022",
        )

        # System prompt should be first message
        assert result.schema.request.messages[0].role == "system"
        assert "helpful assistant" in result.schema.request.messages[0].content

    def test_tool_use_response(self) -> None:
        result = map_anthropic_request(
            request={
                "model": "claude-3-5-sonnet-20241022",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": "Get weather"}],
                "tools": [
                    {
                        "name": "get_weather",
                        "description": "Get weather",
                        "input_schema": {"type": "object"},
                    }
                ],
            },
            response={
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_123",
                        "name": "get_weather",
                        "input": {"location": "SF"},
                    }
                ],
                "model": "claude-3-5-sonnet-20241022",
                "stop_reason": "tool_use",
            },
            status_code=200,
            model="claude-3-5-sonnet-20241022",
        )

        resp_msg = result.schema.response.messages[0]
        assert resp_msg._type == "functionCall"
        assert resp_msg.tool_calls[0].name == "get_weather"


class TestGeminiMapper:
    """Tests for the Google Gemini mapper."""

    def test_basic_chat(self) -> None:
        result = map_gemini_request(
            request={
                "contents": [
                    {"role": "user", "parts": [{"text": "Hello"}]}
                ],
            },
            response={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Hi!"}], "role": "model"},
                        "finishReason": "STOP",
                    }
                ],
            },
            status_code=200,
            model="gemini-1.5-pro",
        )

        assert len(result.schema.request.messages) == 1
        assert result.schema.request.messages[0].content == "Hello"
        assert result.schema.response.messages[0].content == "Hi!"

    def test_system_instruction(self) -> None:
        result = map_gemini_request(
            request={
                "systemInstruction": {"parts": [{"text": "Be concise."}]},
                "contents": [
                    {"role": "user", "parts": [{"text": "Hi"}]}
                ],
            },
            response={
                "candidates": [
                    {"content": {"parts": [{"text": "Hello."}], "role": "model"}}
                ],
            },
            status_code=200,
            model="gemini-1.5-pro",
        )

        assert result.schema.request.messages[0].role == "system"
        assert result.schema.request.messages[0].content == "Be concise."


class TestRegistry:
    """Tests for the mapper registry orchestration."""

    def test_openai_end_to_end(self) -> None:
        result = get_mapped_content(
            request_body={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hi"}],
            },
            response_body={
                "choices": [{"message": {"role": "assistant", "content": "Hello"}}],
                "model": "gpt-4o",
            },
            model="gpt-4o",
            provider="OPENAI",
        )

        assert result._type == "openai-chat"
        assert result.schema.response.messages[0].content == "Hello"
        assert result.preview.response == "Hello"

    def test_anthropic_end_to_end(self) -> None:
        result = get_mapped_content(
            request_body={
                "model": "claude-3-5-sonnet-20241022",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": "Hi"}],
            },
            response_body={
                "content": [{"type": "text", "text": "Hello!"}],
                "model": "claude-3-5-sonnet-20241022",
            },
            model="claude-3-5-sonnet-20241022",
            provider="ANTHROPIC",
        )

        assert result._type == "anthropic-chat"
        assert result.schema.response.messages[0].content == "Hello!"

    def test_mapper_error_handling(self) -> None:
        """Mapper errors should be caught and return a fallback result."""
        result = get_mapped_content(
            request_body=None,
            response_body=None,
            model="gpt-4o",
            provider="OPENAI",
        )
        assert result._type == "openai-chat"


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
