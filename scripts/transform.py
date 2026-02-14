#!/usr/bin/env python3
"""
Transform an LLM request between provider formats.

Reads an OpenAI-format request and converts it to another provider's format,
or reads a provider response and converts it to OpenAI format.

Usage:
    python scripts/transform.py --input examples/openai_chat.json --target anthropic
    python scripts/transform.py --input examples/openai_chat.json --target google
    python scripts/transform.py --input examples/anthropic_response.json --direction response-to-openai
    python scripts/transform.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.transforms.openai_to_anthropic import to_anthropic
from src.transforms.openai_to_google import to_google
from src.transforms.anthropic_to_openai import anthropic_response_to_openai
from src.transforms.google_to_openai import google_response_to_openai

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
        help="Path to JSON file with the request or response body",
    )
    parser.add_argument(
        "--target",
        "-t",
        choices=["anthropic", "google"],
        default="anthropic",
        help="Target provider for request transformation (default: anthropic)",
    )
    parser.add_argument(
        "--direction",
        "-d",
        choices=["request", "response-to-openai"],
        default="request",
        help="Transform direction (default: request = OpenAI->target)",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=None,
        help="Override model ID in the transformed request",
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
    args = parser.parse_args()

    # Read input
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    with open(input_path) as f:
        data = json.load(f)

    # For our examples format, extract the request/response body
    if "request" in data and isinstance(data["request"], dict):
        body = data["request"] if args.direction == "request" else data["response"]
    else:
        body = data

    # Transform
    if args.direction == "request":
        if args.target == "anthropic":
            logger.info("Transforming OpenAI request -> Anthropic Messages API")
            result = to_anthropic(body, provider_model_id=args.model)
        else:
            logger.info("Transforming OpenAI request -> Google Gemini")
            result = to_google(body, provider_model_id=args.model)
    else:
        # Response to OpenAI
        source = data.get("provider", "").upper() if isinstance(data, dict) and "provider" in data else args.target.upper()
        if source == "ANTHROPIC" or args.target == "anthropic":
            logger.info("Transforming Anthropic response -> OpenAI format")
            result = anthropic_response_to_openai(body)
        else:
            logger.info("Transforming Google response -> OpenAI format")
            result = google_response_to_openai(body)

    # Output
    indent = 2 if args.format == "pretty" else None
    output = json.dumps(result, indent=indent, default=str)

    if args.output:
        with open(args.output, "w") as f:
            f.write(output)
        logger.info("Output written to %s", args.output)
    else:
        print(output)

    logger.info("Transformation complete")


if __name__ == "__main__":
    main()
