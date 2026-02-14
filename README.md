# LLM Response Normalization

> Normalize heterogeneous LLM provider formats into a unified schema and transform between provider formats for cross-provider routing.

## Overview

### What is this?

When building applications that work with multiple LLM providers (OpenAI, Anthropic, Google, etc.), each provider returns data in a different format. This library solves that problem by converting any provider's request/response format into a single, consistent schema — and by transforming requests between providers so you can route to any backend regardless of the client's format.

### Why use this?

Without normalization, you need provider-specific parsing logic everywhere in your codebase: in your logging pipeline, dashboard, analytics, cost tracking, and routing layer. This library centralizes that logic into a single, tested system that handles 20+ provider formats.

### When to use this?

- You're building an LLM observability/monitoring platform
- You need to store and display LLM interactions from multiple providers uniformly
- You're building an AI gateway that routes requests between different providers
- You want to compare outputs across providers using a consistent data model

**Example use cases:**
- Log and display OpenAI, Anthropic, and Gemini requests in a unified dashboard
- Route an OpenAI-formatted client request to Anthropic's API and return the response in OpenAI format
- Normalize token usage and cost metrics across providers for analytics
- Build provider-agnostic evaluation pipelines

---

## Quick Start

### Prerequisites

- Python 3.10+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-helicone-helicone-llm-response-normalization.git
cd workflow-helicone-helicone-llm-response-normalization
pip install -r requirements.txt
```

### Basic Usage

**Normalize a request/response pair:**

```bash
python scripts/normalize.py --input examples/openai_chat.json
python scripts/normalize.py --input examples/anthropic_chat.json
python scripts/normalize.py --input examples/gemini_chat.json
```

**Detect the mapper type for a model:**

```bash
python scripts/detect.py --model gpt-4o --provider OPENAI
# Output: Mapper type: openai-chat

python scripts/detect.py --model claude-3-5-sonnet-20241022 --provider ANTHROPIC
# Output: Mapper type: anthropic-chat
```

**Transform between provider formats:**

```bash
# OpenAI request -> Anthropic format
python scripts/transform.py --input examples/openai_chat.json --target anthropic

# OpenAI request -> Google Gemini format
python scripts/transform.py --input examples/openai_chat.json --target google
```

### Python API

```python
from src.mappers.registry import get_mapped_content
from src.transforms import to_anthropic, to_google
from src.detection import get_mapper_type

# 1. Detect which mapper to use
mapper_type = get_mapper_type(model="gpt-4o", provider="OPENAI")
# -> "openai-chat"

# 2. Normalize a request/response pair
result = get_mapped_content(
    request_body={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
    response_body={"choices": [{"message": {"role": "assistant", "content": "Hello!"}}]},
    model="gpt-4o",
    provider="OPENAI",
)
print(result.schema.response.messages[0].content)  # "Hello!"

# 3. Transform an OpenAI request to Anthropic format
anthropic_req = to_anthropic({
    "model": "claude-3-5-sonnet-20241022",
    "messages": [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello!"},
    ],
    "max_tokens": 1024,
})
# anthropic_req now has "system", "messages" (without system), etc.
```

---

## Project Structure

```
workflow-helicone-helicone-llm-response-normalization/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── providers.yaml          # Provider and mapper type documentation
├── src/
│   ├── __init__.py              # Public API exports
│   ├── types/
│   │   ├── __init__.py
│   │   ├── schema.py            # LlmSchema, Message, LLMRequestBody, LLMResponseBody
│   │   └── mapper.py            # MapperType, Provider, MappedLLMRequest
│   ├── detection/
│   │   ├── __init__.py
│   │   └── mapper_type.py       # get_mapper_type(), model/provider detection
│   ├── mappers/
│   │   ├── __init__.py
│   │   ├── base.py              # MapperFn protocol, shared utilities
│   │   ├── registry.py          # MAPPERS registry, get_mapped_content()
│   │   ├── openai/
│   │   │   ├── __init__.py
│   │   │   └── chat.py          # OpenAI Chat Completions mapper
│   │   ├── anthropic/
│   │   │   ├── __init__.py
│   │   │   └── chat.py          # Anthropic Messages API mapper
│   │   └── gemini/
│   │       ├── __init__.py
│   │       └── chat.py          # Google Gemini mapper
│   ├── path_mapper/
│   │   ├── __init__.py
│   │   ├── builder.py           # MapperBuilder fluent API
│   │   └── core.py              # PathMapper engine (bidirectional)
│   └── transforms/
│       ├── __init__.py
│       ├── openai_to_anthropic.py   # OpenAI -> Anthropic request transform
│       ├── openai_to_google.py      # OpenAI -> Google Gemini request transform
│       ├── anthropic_to_openai.py   # Anthropic -> OpenAI response transform
│       └── google_to_openai.py      # Google -> OpenAI response transform
├── scripts/
│   ├── normalize.py             # CLI: normalize a request/response pair
│   ├── transform.py             # CLI: transform between provider formats
│   └── detect.py                # CLI: detect mapper type for model/provider
├── tests/
│   ├── test_detection.py        # Mapper type detection tests
│   ├── test_mappers.py          # Provider mapper tests
│   ├── test_path_mapper.py      # PathMapper system tests
│   └── test_transforms.py       # Cross-provider transform tests
└── examples/
    ├── openai_chat.json         # OpenAI Chat Completions example
    ├── anthropic_chat.json      # Anthropic Messages API example
    ├── gemini_chat.json         # Google Gemini example
    └── openai_tool_call.json    # OpenAI tool calling example
```

**Why this structure?** This is a data transformation library, so it's organized around the transformation pipeline stages: detection determines *which* mapper to use, mappers convert provider formats to the unified schema, path_mapper provides the declarative mapping engine, and transforms handle cross-provider conversion. Each provider gets its own directory under mappers/ for clean separation.

---

## Configuration

The system uses code-based configuration through the mapper registry and detection rules. The `config/providers.yaml` file documents the supported providers and transform directions.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `provider` | Provider name (OPENAI, ANTHROPIC, GOOGLE, etc.) | Required |
| `model` | Model identifier string | Required |
| `status_code` | HTTP response status code | `200` |
| `target_url` | Full target URL (helps with edge-case detection) | `None` |
| `request_path` | URL path of the request | `""` |

---

## Detailed Usage

### Step-by-Step: The Normalization Pipeline

The workflow follows five steps, matching Helicone's llm-mapper architecture:

**Step 1 — Mapper Type Detection** (`src/detection/mapper_type.py`)
Examines the model name, provider, URL path, and response structure to determine which mapper to use. Returns one of 20+ mapper types like `"openai-chat"`, `"anthropic-chat"`, `"gemini-chat"`.

**Step 2 — Request Parsing** (`src/mappers/*/chat.py`)
The selected mapper extracts structured information from the raw request body: messages with roles, model parameters, tool definitions, etc.

**Step 3 — Response Parsing** (`src/mappers/*/chat.py`)
The mapper processes the response to extract output messages, token usage, finish reason, and error information.

**Step 4 — Schema Mapping** (`src/path_mapper/`)
Request and response data are combined into the unified `LlmSchema` type. The `PathMapper` system supports declarative, bidirectional field mappings using dot-notation paths.

**Step 5 — Cross-Provider Transform** (`src/transforms/`)
When routing to a different provider, the transform layer converts the request format (e.g., OpenAI -> Anthropic) and converts the response back.

### Using the PathMapper for Custom Mappings

```python
from src.path_mapper.builder import MapperBuilder

mapper = (
    MapperBuilder("my-custom-mapper")
    .map("model", "model")
    .map("temperature", "temperature")
    .map_with_transform(
        "max_output_tokens", "max_tokens",
        to_internal=lambda v, _: v,
        to_external=lambda v, _: v,
        description="Map token limit field name",
    )
    .map_with_transform(
        "messages", "messages",
        to_internal=lambda msgs, _: [normalize(m) for m in msgs],
        to_external=lambda msgs, _: [denormalize(m) for m in msgs],
    )
    .build()
)

# Convert from external format to internal
internal = mapper.to_internal(external_request)

# Convert back
external = mapper.to_external(internal)
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

- Python 3.10+ with type hints on all function signatures
- Dataclasses for data types (no Pydantic dependency)
- Logging via the standard `logging` module

---

## References

- [Helicone](https://github.com/Helicone/helicone) — The open-source LLM observability platform this workflow is extracted from
- [Helicone llm-mapper package](https://github.com/Helicone/helicone/tree/main/packages/llm-mapper) — Original TypeScript implementation
- [OpenAI Chat Completions API](https://platform.openai.com/docs/api-reference/chat)
- [Anthropic Messages API](https://docs.anthropic.com/en/api/messages)
- [Google Gemini API](https://ai.google.dev/api/generate-content)

---

## License

MIT
