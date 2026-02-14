"""
PathMapper system for declarative, bidirectional field mapping.

The MapperBuilder provides a fluent API for defining path mappings between
external (provider-specific) and internal (normalized) formats. The PathMapper
engine executes these mappings in both directions.
"""

from src.path_mapper.builder import MapperBuilder
from src.path_mapper.core import PathMapper
