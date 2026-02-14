"""
PathMapper engine for bidirectional format transformation.

Handles transforming between external (provider-specific) and internal
(normalized Helicone) formats using declarative path mappings. Supports
dot-notation paths, bracket-indexed arrays, and optional value transformers.

Mirrors Helicone's PathMapper from packages/llm-mapper/path-mapper/core.ts
"""

from __future__ import annotations

import re
import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class PathMapping:
    """A single mapping between an external path and an internal path."""

    def __init__(
        self,
        external: str,
        internal: str,
        to_internal: Optional[Callable[[Any, dict], Any]] = None,
        to_external: Optional[Callable[[Any, dict], Any]] = None,
        description: Optional[str] = None,
    ):
        self.external = external
        self.internal = internal
        self.to_internal = to_internal
        self.to_external = to_external
        self.description = description


class PathMapper:
    """
    Bidirectional path-based mapper between external and internal formats.

    Supports:
    - Simple property paths: "model", "user.name"
    - Array indexed paths: "messages[0].content"
    - Nested paths: "data.items[2].values[0]"
    - Optional value transformers for each mapping

    Example:
        mapper = PathMapper("openai", [
            PathMapping("model", "model"),
            PathMapping("messages", "messages",
                to_internal=convert_messages_to_internal,
                to_external=convert_messages_to_external),
        ])
        internal = mapper.to_internal(openai_request)
        external = mapper.to_external(internal)
    """

    def __init__(self, name: str, mappings: list[PathMapping]):
        self._name = name
        self._mappings = mappings

    @property
    def mapper_name(self) -> str:
        return self._name

    @property
    def path_pairs(self) -> list[PathMapping]:
        return list(self._mappings)

    def to_internal(self, external: dict[str, Any]) -> dict[str, Any]:
        """
        Transform from external (provider) format to internal (normalized) format.

        Args:
            external: The provider-specific request/response dict.

        Returns:
            A normalized internal dict.
        """
        internal: dict[str, Any] = {}

        for mapping in self._mappings:
            value = _get_value_by_path(external, mapping.external)
            if value is not None:
                if mapping.to_internal is not None:
                    value = mapping.to_internal(value, internal)
                _set_value_by_path(internal, mapping.internal, value)

        return internal

    def to_external(self, internal: dict[str, Any]) -> dict[str, Any]:
        """
        Transform from internal (normalized) format to external (provider) format.

        Args:
            internal: The normalized dict.

        Returns:
            A provider-specific dict.
        """
        external: dict[str, Any] = {}

        for mapping in self._mappings:
            value = _get_value_by_path(internal, mapping.internal)
            if value is not None:
                if mapping.to_external is not None:
                    value = mapping.to_external(value, external)
                _set_value_by_path(external, mapping.external, value)

        return external

    def map(self, internal: dict[str, Any]) -> dict[str, Any]:
        """Convenience alias for to_external()."""
        return self.to_external(internal)


def _parse_path(path: str) -> list[dict[str, Any]]:
    """
    Parse a dot-notation path into segments.

    Examples:
        "model" -> [{"type": "property", "name": "model"}]
        "messages[0].content" -> [
            {"type": "property", "name": "messages"},
            {"type": "array", "index": "0"},
            {"type": "property", "name": "content"},
        ]
    """
    if not path:
        return []

    result: list[dict[str, Any]] = []

    # Split by dots outside of brackets
    segments: list[str] = []
    current = ""
    bracket_depth = 0

    for ch in path:
        if ch == "[":
            bracket_depth += 1
            current += ch
        elif ch == "]":
            bracket_depth -= 1
            current += ch
        elif ch == "." and bracket_depth == 0:
            segments.append(current)
            current = ""
        else:
            current += ch

    if current:
        segments.append(current)

    for segment in segments:
        if not segment:
            continue

        bracket_idx = segment.find("[")
        if bracket_idx == -1:
            result.append({"type": "property", "name": segment})
            continue

        # Add property name before brackets
        prop_name = segment[:bracket_idx]
        if prop_name:
            result.append({"type": "property", "name": prop_name})

        # Process bracket expressions
        for match in re.finditer(r"\[([^\[\]]*)\]", segment):
            idx_val = match.group(1)
            result.append({"type": "array", "index": idx_val})

    return result


def _get_value_by_path(obj: Any, path: str) -> Any:
    """Get a value from a nested object using dot-notation path."""
    if obj is None or not path:
        return None

    parts = _parse_path(path)
    current = obj

    for part in parts:
        if current is None:
            return None

        if part["type"] == "property":
            if isinstance(current, dict):
                current = current.get(part["name"])
            else:
                return None
        elif part["type"] == "array":
            idx = part["index"]
            if idx == "":
                continue
            try:
                numeric_idx = int(idx)
                if isinstance(current, list):
                    current = current[numeric_idx] if numeric_idx < len(current) else None
                elif isinstance(current, dict):
                    current = current.get(idx)
                else:
                    return None
            except (ValueError, IndexError):
                if isinstance(current, dict):
                    current = current.get(idx)
                else:
                    return None

    return current


def _set_value_by_path(obj: dict, path: str, value: Any) -> None:
    """Set a value in a nested object using dot-notation path."""
    if obj is None or not path:
        return

    parts = _parse_path(path)
    current = obj

    for i in range(len(parts) - 1):
        part = parts[i]
        next_part = parts[i + 1]

        if part["type"] == "property":
            if part["name"] not in current or current[part["name"]] is None:
                current[part["name"]] = [] if next_part["type"] == "array" else {}
            current = current[part["name"]]
        elif part["type"] == "array":
            idx = part["index"]
            if idx == "":
                continue
            try:
                numeric_idx = int(idx)
                if isinstance(current, list):
                    while len(current) <= numeric_idx:
                        current.append(None)
                    if current[numeric_idx] is None:
                        current[numeric_idx] = (
                            [] if next_part["type"] == "array" else {}
                        )
                    current = current[numeric_idx]
                elif isinstance(current, dict):
                    if idx not in current or current[idx] is None:
                        current[idx] = [] if next_part["type"] == "array" else {}
                    current = current[idx]
            except ValueError:
                if isinstance(current, dict):
                    if idx not in current or current[idx] is None:
                        current[idx] = [] if next_part["type"] == "array" else {}
                    current = current[idx]

    # Set the final value
    last = parts[-1]
    if last["type"] == "property":
        current[last["name"]] = value
    elif last["type"] == "array":
        idx = last["index"]
        if idx == "":
            if isinstance(value, list):
                for i, v in enumerate(value):
                    if isinstance(current, list):
                        while len(current) <= i:
                            current.append(None)
                        current[i] = v
            return
        try:
            numeric_idx = int(idx)
            if isinstance(current, list):
                while len(current) <= numeric_idx:
                    current.append(None)
                current[numeric_idx] = value
            elif isinstance(current, dict):
                current[idx] = value
        except ValueError:
            if isinstance(current, dict):
                current[idx] = value
