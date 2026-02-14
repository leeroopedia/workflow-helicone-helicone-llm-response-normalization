#!/usr/bin/env python3
"""
Normalize an LLM request/response pair.

Reads a JSON file containing a provider-specific request/response pair
and outputs the normalized LlmSchema.

Usage:
    python scripts/normalize.py --input examples/openai_chat.json
    python scripts/normalize.py --input examples/anthropic_chat.json --format pretty
    python scripts/normalize.py --help

Input JSON format:
    {
        "provider": "OPENAI",
        "model": "gpt-4o",
        "request": { ... provider request body ... },
        "response": { ... provider response body ... },
        "status_code": 200
    }
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.mappers.registry import get_mapped_content

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Path to JSON file with request/response pair",
    )
    parser.add_argument(
        "--format",
        "-f",
        choices=["pretty", "compact"],
        default="pretty",
        help="Output format (default: pretty)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output file path (default: stdout)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Read input
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    with open(input_path) as f:
        data = json.load(f)

    # Validate required fields
    for field in ("provider", "model", "request", "response"):
        if field not in data:
            logger.error("Missing required field: %s", field)
            sys.exit(1)

    logger.info(
        "Normalizing %s request for model %s",
        data["provider"],
        data["model"],
    )

    # Normalize
    result = get_mapped_content(
        request_body=data["request"],
        response_body=data["response"],
        model=data["model"],
        provider=data["provider"],
        status_code=data.get("status_code", 200),
        request_path=data.get("request_path", ""),
        target_url=data.get("target_url"),
    )

    # Output
    indent = 2 if args.format == "pretty" else None
    output = json.dumps(result.to_dict(), indent=indent, default=str)

    if args.output:
        with open(args.output, "w") as f:
            f.write(output)
        logger.info("Output written to %s", args.output)
    else:
        print(output)

    logger.info(
        "Detected mapper type: %s | Preview: %s",
        result._type,
        result.preview.response[:80] + "..." if len(result.preview.response) > 80 else result.preview.response,
    )


if __name__ == "__main__":
    main()
