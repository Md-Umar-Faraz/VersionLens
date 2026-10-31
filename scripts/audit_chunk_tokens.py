"""Offline token audit of saved parsed documentation; downloads nothing."""

import argparse
import hashlib
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

from tokenizers import Tokenizer

from app.ingestion import ChunkingConfig, DocumentChunker, DocumentMetadata
from app.ingestion.errors import IngestionError
from app.ingestion.models import Documentation, DocumentBlock
from app.services.embeddings.local import BASELINE


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path, help="Saved ingestion CLI JSON")
    parser.add_argument("--tokenizer", required=True, type=Path, help="Pinned tokenizer.json")
    parser.add_argument("--library", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--max-chars", type=int, default=2000)
    parser.add_argument("--overlap-chars", type=int, default=200)
    parser.add_argument("--encoding", default="utf-8-sig")
    args = parser.parse_args()
    try:
        if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != BASELINE.tokenizer_sha256:
            raise ValueError("Tokenizer does not match the pinned baseline")
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        payload = json.loads(args.document.read_text(encoding=args.encoding))
        payload["fetched_at"] = datetime.fromisoformat(payload["fetched_at"])
        payload["blocks"] = tuple(DocumentBlock(**block) for block in payload["blocks"])
        document = Documentation(**payload)
        config = ChunkingConfig(max_chars=args.max_chars, overlap_chars=args.overlap_chars)
        chunks = DocumentChunker(config).chunk(
            document, DocumentMetadata(library_name=args.library, version=args.version)
        )
        counts = [len(tokenizer.encode(c.content, add_special_tokens=True).ids) for c in chunks]
        report = {
            "model": BASELINE.model_name,
            "revision": BASELINE.model_revision,
            "tokenizer_sha256": BASELINE.tokenizer_sha256,
            "source_hash": document.content_sha256,
            "chunk_config": config.model_dump(),
            "includes_special_tokens": True,
            "counts": counts,
            "chunks": len(counts),
            "over_limit": sum(n > BASELINE.max_tokens for n in counts),
            "minimum": min(counts, default=0),
            "median": statistics.median(counts) if counts else 0,
            "maximum": max(counts, default=0),
        }
        print(json.dumps(report, indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError, IngestionError) as error:
        print(f"Token audit failed: {type(error).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
