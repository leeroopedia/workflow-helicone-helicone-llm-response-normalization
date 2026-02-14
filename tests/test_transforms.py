"""Tests for cross-provider format transformation."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.transforms.openai_to_anthropic import to_anthropic
from src.transforms.openai_to_google import to_google
from src.transforms.anthropic_to_openai import anthropic_response_to_openai
from src.transforms.google_to_openai import google_response_to_openai


class TestOpenAIToAnthropic:
    """Tests for OpenAI -> Anthropic request transformation."""

    def test_basic_conversion(self) -> None:
        openai_req = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello!"},
            ],
            "max_tokens": 1024,
        }

        result = to_anthropic(openai_req)

        assert result["system"] == "You are helpful."
        assert len(result["messages"]) == 1
        assert result["messages"][0]["role"] == "user"
        assert result["messages"][0]["content"] == "Hello!"
        assert result["max_tokens"] == 1024

    def test_tool_conversion(self) -> None:
        openai_req = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [{"role": "user", "content": "Get weather"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather info",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                    },
                }
            ],
        }

        result = to_anthropic(openai_req)

        assert result["tools"][0]["name"] == "get_weather"
        assert result["tools"][0]["input_schema"]["type"] == "object"

    def test_tool_choice_auto(self) -> None:
        result = to_anthropic({
            "messages": [{"role": "user", "content": "test"}],
            "tool_choice": "auto",
        })
        assert result["tool_choice"]["type"] == "auto"

    def test_stop_sequences(self) -> None:
        result = to_anthropic({
            "messages": [{"role": "user", "content": "test"}],
            "stop": ["END", "STOP"],
        })
        assert result["stop_sequences"] == ["END", "STOP"]

    def test_stop_string(self) -> None:
        result = to_anthropic({
            "messages": [{"role": "user", "content": "test"}],
            "stop": "END",
        })
        assert result["stop_sequences"] == ["END"]

    def test_multiple_system_messages(self) -> None:
        openai_req = {
            "messages": [
                {"role": "system", "content": "Rule 1."},
                {"role": "system", "content": "Rule 2."},
                {"role": "user", "content": "Hi"},
            ],
        }
        result = to_anthropic(openai_req)
        assert "Rule 1." in result["system"]
        assert "Rule 2." in result["system"]
        assert len(result["messages"]) == 1

    def test_tool_response_message(self) -> None:
        openai_req = {
            "messages": [
                {"role": "user", "content": "Get weather"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_123",
                            "function": {"name": "get_weather", "arguments": '{"loc": "SF"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_123",
                    "content": "72°F and sunny",
                },
            ],
        }
        result = to_anthropic(openai_req)
        # Tool response should become tool_result
        assert result["messages"][2]["content"][0]["type"] == "tool_result"

    def test_default_max_tokens(self) -> None:
        result = to_anthropic({"messages": [{"role": "user", "content": "Hi"}]})
        assert result["max_tokens"] == 4096


class TestOpenAIToGoogle:
    """Tests for OpenAI -> Google Gemini request transformation."""

    def test_basic_conversion(self) -> None:
        openai_req = {
            "model": "gemini-1.5-pro",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Explain gravity."},
            ],
            "temperature": 0.7,
        }

        result = to_google(openai_req)

        assert result["systemInstruction"]["parts"][0]["text"] == "Be concise."
        assert len(result["contents"]) == 1
        assert result["contents"][0]["parts"][0]["text"] == "Explain gravity."
        assert result["generationConfig"]["temperature"] == 0.7

    def test_tool_conversion(self) -> None:
        openai_req = {
            "messages": [{"role": "user", "content": "search"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "description": "Search the web",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        }

        result = to_google(openai_req)
        func_decls = result["tools"][0]["functionDeclarations"]
        assert func_decls[0]["name"] == "search"

    def test_max_tokens(self) -> None:
        result = to_google({
            "messages": [{"role": "user", "content": "test"}],
            "max_tokens": 500,
        })
        assert result["generationConfig"]["maxOutputTokens"] == 500


class TestAnthropicResponseToOpenAI:
    """Tests for Anthropic -> OpenAI response transformation."""

    def test_basic_response(self) -> None:
        anthropic_resp = {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello!"}],
            "model": "claude-3-5-sonnet-20241022",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }

        result = anthropic_response_to_openai(anthropic_resp)

        assert result["object"] == "chat.completion"
        assert result["choices"][0]["message"]["content"] == "Hello!"
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["usage"]["prompt_tokens"] == 10
        assert result["usage"]["completion_tokens"] == 5

    def test_tool_use_response(self) -> None:
        anthropic_resp = {
            "id": "msg_123",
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
        }

        result = anthropic_response_to_openai(anthropic_resp)

        assert result["choices"][0]["finish_reason"] == "tool_calls"
        tc = result["choices"][0]["message"]["tool_calls"][0]
        assert tc["function"]["name"] == "get_weather"
        assert json.loads(tc["function"]["arguments"]) == {"location": "SF"}

    def test_error_response(self) -> None:
        result = anthropic_response_to_openai({
            "error": {"type": "rate_limit_error", "message": "Rate limited"}
        })
        assert "error" in result
        assert result["error"]["message"] == "Rate limited"


class TestGoogleResponseToOpenAI:
    """Tests for Google Gemini -> OpenAI response transformation."""

    def test_basic_response(self) -> None:
        gemini_resp = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "Hello!"}],
                        "role": "model",
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 5,
                "totalTokenCount": 15,
            },
        }

        result = google_response_to_openai(gemini_resp)

        assert result["object"] == "chat.completion"
        assert result["choices"][0]["message"]["content"] == "Hello!"
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["usage"]["prompt_tokens"] == 10
        assert result["usage"]["total_tokens"] == 15

    def test_function_call_response(self) -> None:
        gemini_resp = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "search",
                                    "args": {"query": "test"},
                                }
                            }
                        ],
                        "role": "model",
                    },
                    "finishReason": "STOP",
                }
            ],
        }

        result = google_response_to_openai(gemini_resp)
        tc = result["choices"][0]["message"]["tool_calls"][0]
        assert tc["function"]["name"] == "search"

    def test_safety_filter(self) -> None:
        gemini_resp = {
            "candidates": [
                {
                    "content": {"parts": [{"text": ""}], "role": "model"},
                    "finishReason": "SAFETY",
                }
            ],
        }

        result = google_response_to_openai(gemini_resp)
        assert result["choices"][0]["finish_reason"] == "content_filter"


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
