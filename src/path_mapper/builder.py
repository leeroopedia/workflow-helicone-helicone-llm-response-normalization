"""
MapperBuilder - Fluent API for constructing PathMapper instances.

Provides a readable, chainable interface for defining path mappings
between external (provider) and internal (normalized) formats.

Mirrors Helicone's MapperBuilder from packages/llm-mapper/path-mapper/builder.ts

Example:
    mapper = (
        MapperBuilder("openai-chat")
        .map("model", "model")
        .map("temperature", "temperature")
        .map_with_transform(
            "messages", "messages",
            to_internal=convert_openai_messages,
            to_external=convert_to_openai_messages,
            description="Convert message format"
        )
        .build()
    )
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from src.path_mapper.core import PathMapper, PathMapping


class MapperBuilder:
    """
    Fluent builder for PathMapper instances.

    Usage:
        mapper = (
            MapperBuilder("my-mapper")
            .map("external.path", "internal.path")
            .map_with_transform("ext", "int", to_int_fn, to_ext_fn)
            .build()
        )
    """

    def __init__(self, name: str):
        """
        Create a new mapper builder.

        Args:
            name: The name identifier for this mapper.
        """
        self._name = name
        self._mappings: list[PathMapping] = []

    def map(self, external_path: str, internal_path: str) -> "MapperBuilder":
        """
        Add a direct path mapping (no transformation).

        Args:
            external_path: Dot-notation path in the external format.
            internal_path: Dot-notation path in the internal format.

        Returns:
            self, for chaining.
        """
        self._mappings.append(PathMapping(external_path, internal_path))
        return self

    def map_with_transform(
        self,
        external_path: str,
        internal_path: str,
        to_internal: Callable[[Any, dict], Any],
        to_external: Callable[[Any, dict], Any],
        description: Optional[str] = None,
    ) -> "MapperBuilder":
        """
        Add a path mapping with bidirectional value transformation.

        Args:
            external_path: Dot-notation path in the external format.
            internal_path: Dot-notation path in the internal format.
            to_internal: Function to transform external value to internal.
                Receives (value, current_internal_obj) and returns transformed value.
            to_external: Function to transform internal value to external.
                Receives (value, current_external_obj) and returns transformed value.
            description: Optional human-readable description of this mapping.

        Returns:
            self, for chaining.
        """
        self._mappings.append(
            PathMapping(
                external_path,
                internal_path,
                to_internal=to_internal,
                to_external=to_external,
                description=description,
            )
        )
        return self

    def build(self) -> PathMapper:
        """
        Build and return the PathMapper instance.

        Returns:
            A configured PathMapper ready for use.
        """
        return PathMapper(self._name, self._mappings)
