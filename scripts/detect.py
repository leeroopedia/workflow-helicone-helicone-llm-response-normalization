#!/usr/bin/env python3
"""
Detect the mapper type for an LLM request.

Given a model name and provider, determines which mapper would be used
to normalize the request/response pair.

Usage:
    python scripts/detect.py --model gpt-4o --provider OPENAI
    python scripts/detect.py --model claude-3-5-sonnet-20241022 --provider ANTHROPIC
    python scripts/detect.py --model gemini-1.5-pro --provider GOOGLE
    python scripts/detect.py --input examples/openai_chat.json
    python scripts/detect.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.mapper_type import get_mapper_type, get_mapper_type_from_request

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
    parser.add_argument("--model", "-m", help="Model name")
    parser.add_argument("--provider", "-p", help="Provider name")
    parser.add_argument("--path", help="Request URL path")
    parser.add_argument("--target-url", help="Full target URL")
    parser.add_argument(
        "--input",
        "-i",
        help="Path to JSON file (alternative to --model/--provider)",
    )
    args = parser.parse_args()

    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            logger.error("Input file not found: %s", input_path)
            sys.exit(1)

        with open(input_path) as f:
            data = json.load(f)

        mapper_type = get_mapper_type_from_request(
            request_body=data.get("request", {}),
            response_body=data.get("response", {}),
            model=data.get("model", ""),
            provider=data.get("provider", ""),
            request_path=data.get("request_path", ""),
            target_url=data.get("target_url"),
        )
    elif args.model and args.provider:
        mapper_type = get_mapper_type(
            model=args.model,
            provider=args.provider,
            path=args.path,
            target_url=args.target_url,
        )
    else:
        parser.error("Provide either --input or both --model and --provider")

    print(f"Mapper type: {mapper_type}")


if __name__ == "__main__":
    main()
