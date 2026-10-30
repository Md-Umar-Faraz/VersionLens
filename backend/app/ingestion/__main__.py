"""Explicit single-document CLI; never runs as part of API startup."""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict

from pydantic import ValidationError

from app.ingestion import DocumentationFetcher, FetchPolicy
from app.ingestion.errors import IngestionError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch one public HTML or Markdown document")
    parser.add_argument("url")
    parser.add_argument(
        "--allow-host", action="append", required=True, help="Exact allowed hostname"
    )
    args = parser.parse_args(argv)
    try:
        policy = FetchPolicy(allowed_hosts=frozenset(args.allow_host))
        document = asyncio.run(DocumentationFetcher(policy).fetch(args.url))
    except ValidationError:
        print("Invalid fetch policy", file=sys.stderr)
        return 2
    except IngestionError as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    payload = asdict(document)
    payload["fetched_at"] = document.fetched_at.isoformat()
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
