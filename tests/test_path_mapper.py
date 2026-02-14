"""Tests for the PathMapper system."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.path_mapper.builder import MapperBuilder
from src.path_mapper.core import PathMapper, PathMapping, _get_value_by_path, _set_value_by_path


class TestPathMapperCore:
    """Tests for PathMapper path operations."""

    def test_simple_get(self) -> None:
        obj = {"model": "gpt-4o", "temperature": 0.7}
        assert _get_value_by_path(obj, "model") == "gpt-4o"
        assert _get_value_by_path(obj, "temperature") == 0.7

    def test_nested_get(self) -> None:
        obj = {"config": {"model": "gpt-4o"}}
        assert _get_value_by_path(obj, "config.model") == "gpt-4o"

    def test_array_get(self) -> None:
        obj = {"messages": [{"role": "user"}, {"role": "assistant"}]}
        assert _get_value_by_path(obj, "messages[0].role") == "user"
        assert _get_value_by_path(obj, "messages[1].role") == "assistant"

    def test_missing_path(self) -> None:
        obj = {"model": "gpt-4o"}
        assert _get_value_by_path(obj, "nonexistent") is None
        assert _get_value_by_path(obj, "a.b.c") is None

    def test_simple_set(self) -> None:
        obj: dict = {}
        _set_value_by_path(obj, "model", "gpt-4o")
        assert obj["model"] == "gpt-4o"

    def test_nested_set(self) -> None:
        obj: dict = {}
        _set_value_by_path(obj, "config.model", "gpt-4o")
        assert obj["config"]["model"] == "gpt-4o"

    def test_array_set(self) -> None:
        obj: dict = {"items": []}
        _set_value_by_path(obj, "items[0]", "first")
        assert obj["items"][0] == "first"


class TestPathMapper:
    """Tests for the PathMapper class."""

    def test_simple_mapping(self) -> None:
        mapper = PathMapper("test", [
            PathMapping("ext_model", "model"),
            PathMapping("ext_temp", "temperature"),
        ])

        external = {"ext_model": "gpt-4o", "ext_temp": 0.7}
        internal = mapper.to_internal(external)
        assert internal["model"] == "gpt-4o"
        assert internal["temperature"] == 0.7

        roundtrip = mapper.to_external(internal)
        assert roundtrip["ext_model"] == "gpt-4o"
        assert roundtrip["ext_temp"] == 0.7

    def test_transform_mapping(self) -> None:
        mapper = PathMapper("test", [
            PathMapping(
                "temp_celsius", "temp_fahrenheit",
                to_internal=lambda c, _: c * 9 / 5 + 32,
                to_external=lambda f, _: (f - 32) * 5 / 9,
            ),
        ])

        internal = mapper.to_internal({"temp_celsius": 100})
        assert internal["temp_fahrenheit"] == 212.0

        external = mapper.to_external({"temp_fahrenheit": 212.0})
        assert abs(external["temp_celsius"] - 100.0) < 0.001

    def test_missing_values_skipped(self) -> None:
        mapper = PathMapper("test", [
            PathMapping("model", "model"),
            PathMapping("optional", "optional"),
        ])

        internal = mapper.to_internal({"model": "gpt-4o"})
        assert internal["model"] == "gpt-4o"
        assert "optional" not in internal


class TestMapperBuilder:
    """Tests for the MapperBuilder fluent API."""

    def test_build_simple(self) -> None:
        mapper = (
            MapperBuilder("test")
            .map("model", "model")
            .map("temperature", "temperature")
            .build()
        )

        assert mapper.mapper_name == "test"
        assert len(mapper.path_pairs) == 2

    def test_build_with_transform(self) -> None:
        mapper = (
            MapperBuilder("test")
            .map("model", "model")
            .map_with_transform(
                "max_output_tokens", "max_tokens",
                to_internal=lambda v, _: v,
                to_external=lambda v, _: v,
                description="Token limit mapping",
            )
            .build()
        )

        external = {"model": "gemini-pro", "max_output_tokens": 1024}
        internal = mapper.to_internal(external)
        assert internal["model"] == "gemini-pro"
        assert internal["max_tokens"] == 1024

    def test_roundtrip(self) -> None:
        mapper = (
            MapperBuilder("test")
            .map("model", "model")
            .map_with_transform(
                "messages", "messages",
                to_internal=lambda msgs, _: [{"normalized": True, **m} for m in msgs],
                to_external=lambda msgs, _: [{k: v for k, v in m.items() if k != "normalized"} for m in msgs],
            )
            .build()
        )

        external = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
        internal = mapper.to_internal(external)
        assert internal["messages"][0]["normalized"] is True

        back = mapper.to_external(internal)
        assert "normalized" not in back["messages"][0]
        assert back["messages"][0]["role"] == "user"


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
