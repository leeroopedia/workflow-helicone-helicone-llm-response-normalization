"""Tests for mapper type detection."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.mapper_type import get_mapper_type, get_mapper_type_from_request


class TestGetMapperType:
    """Tests for get_mapper_type()."""

    def test_openai_gpt4(self) -> None:
        result = get_mapper_type(model="gpt-4o", provider="OPENAI")
        assert result == "openai-chat"

    def test_openai_gpt35(self) -> None:
        result = get_mapper_type(model="gpt-3.5-turbo", provider="OPENAI")
        assert result == "openai-chat"

    def test_openai_gpt35_instruct(self) -> None:
        result = get_mapper_type(model="gpt-3.5-turbo-instruct", provider="OPENAI")
        assert result == "openai-instruct"

    def test_anthropic_claude(self) -> None:
        result = get_mapper_type(model="claude-3-5-sonnet-20241022", provider="ANTHROPIC")
        assert result == "anthropic-chat"

    def test_anthropic_claude_on_custom(self) -> None:
        result = get_mapper_type(model="claude-3-5-sonnet-20241022", provider="CUSTOM")
        assert result == "anthropic-chat"

    def test_anthropic_claude_on_aws(self) -> None:
        result = get_mapper_type(model="anthropic.claude-v2", provider="AWS")
        assert result == "anthropic-chat"

    def test_google_gemini(self) -> None:
        result = get_mapper_type(model="gemini-1.5-pro", provider="GOOGLE")
        assert result == "gemini-chat"

    def test_google_with_openai_endpoint(self) -> None:
        result = get_mapper_type(
            model="gemini-1.5-pro",
            provider="GOOGLE",
            target_url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )
        assert result == "openai-chat"

    def test_deepseek(self) -> None:
        result = get_mapper_type(model="deepseek-chat", provider="CUSTOM")
        assert result == "openai-chat"

    def test_dalle(self) -> None:
        result = get_mapper_type(model="dall-e-3", provider="OPENAI")
        assert result == "openai-image"

    def test_embedding(self) -> None:
        result = get_mapper_type(model="text-embedding-ada-002", provider="OPENAI")
        assert result == "openai-embedding"

    def test_moderation(self) -> None:
        result = get_mapper_type(model="text-moderation-007", provider="OPENAI")
        assert result == "openai-moderation"

    def test_openrouter(self) -> None:
        result = get_mapper_type(model="some-model", provider="OPENROUTER")
        assert result == "openai-chat"

    def test_groq(self) -> None:
        result = get_mapper_type(model="mixtral-8x7b", provider="GROQ")
        assert result == "openai-chat"

    def test_vercel(self) -> None:
        result = get_mapper_type(model="gpt-4o", provider="VERCEL")
        assert result == "vercel-chat"

    def test_default_fallback(self) -> None:
        result = get_mapper_type(model="unknown-model", provider="UNKNOWN")
        assert result == "openai-chat"

    def test_no_model(self) -> None:
        result = get_mapper_type(model="", provider="OPENAI")
        assert result == "openai-chat"

    def test_llama_model(self) -> None:
        result = get_mapper_type(model="Llama-3.1-70B", provider="LLAMA")
        assert result == "llama-chat"

    def test_nvidia(self) -> None:
        result = get_mapper_type(model="llama-3.1-70b", provider="NVIDIA")
        assert result == "openai-chat"

    def test_o1_model(self) -> None:
        result = get_mapper_type(model="o1-preview", provider="OPENAI")
        assert result == "openai-chat"

    def test_black_forest_labs(self) -> None:
        result = get_mapper_type(model="black-forest-labs/FLUX.1-schnell", provider="CUSTOM")
        assert result == "black-forest-labs-image"

    def test_openai_responses_api(self) -> None:
        result = get_mapper_type(
            model="gpt-4o",
            provider="OPENAI",
            target_url="https://api.openai.com/v1/responses",
        )
        assert result == "openai-response"


class TestGetMapperTypeFromRequest:
    """Tests for get_mapper_type_from_request()."""

    def test_vector_db(self) -> None:
        result = get_mapper_type_from_request(
            request_body={"_type": "vector_db"},
            response_body={},
            model="vector_db",
            provider="CUSTOM",
        )
        assert result == "vector-db"

    def test_tool(self) -> None:
        result = get_mapper_type_from_request(
            request_body={"_type": "tool"},
            response_body={},
            model="tool:my-tool",
            provider="CUSTOM",
        )
        assert result == "tool"

    def test_data(self) -> None:
        result = get_mapper_type_from_request(
            request_body={"_type": "data"},
            response_body={},
            model="data:my-data",
            provider="CUSTOM",
        )
        assert result == "data"

    def test_assistant_response(self) -> None:
        result = get_mapper_type_from_request(
            request_body={},
            response_body={"object": "thread.run", "assistant_id": "asst_123"},
            model="gpt-4o",
            provider="OPENAI",
        )
        assert result == "openai-assistant"

    def test_realtime_response(self) -> None:
        result = get_mapper_type_from_request(
            request_body={},
            response_body={"object": "realtime.session"},
            model="gpt-4o-realtime",
            provider="OPENAI",
        )
        assert result == "openai-realtime"


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
