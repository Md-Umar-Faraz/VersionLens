"""Deterministic test adapters; these are never application providers."""

import math
from dataclasses import asdict
from datetime import UTC, datetime

from app.database.contracts import CorpusNotFound, MetadataConflict, SearchHit, prepare_plan
from app.ingestion import ChunkingConfig, DocumentChunker, DocumentMetadata
from app.ingestion.models import Documentation, DocumentBlock
from app.services.embeddings.models import EmbeddingProfile, digest

PROFILE = EmbeddingProfile(
    model_name="test/fake",
    model_revision="a" * 40,
    dimension=3,
    max_tokens=256,
    tokenizer_sha256="b" * 64,
    implementation="deterministic-test-v1",
)


def make_chunks(text="asyncio tasks await", version="1.0", library="example"):
    doc = Documentation(
        "https://docs.example/guide",
        "https://docs.example/guide",
        "Guide",
        "text/markdown",
        digest(text),
        datetime(2026, 1, 1, tzinfo=UTC),
        (DocumentBlock("text", text, "https://docs.example/guide"),),
    )
    return DocumentChunker(ChunkingConfig(max_chars=800, overlap_chars=80)).chunk(
        doc, DocumentMetadata(library_name=library, version=version)
    )


class FakeProvider:
    def __init__(self, profile=PROFILE):
        self.profile = profile
        self.calls = []
        self.preflights = []

    def token_counts(self, texts):
        self.preflights.append(tuple(texts))
        return tuple(len(t.split()) + 2 for t in texts)

    def embed(self, texts):
        self.calls.append(tuple(texts))
        vectors = []
        for text in texts:
            row = [1 + text.lower().count(word) for word in ("async", "thread", "file")]
            row = (row + [1] * self.profile.dimension)[: self.profile.dimension]
            norm = math.hypot(*row)
            vectors.append(tuple(v / norm for v in row))
        return tuple(vectors)


class MemoryRepository:
    def __init__(self):
        self.plans = {}
        self.vectors = {}
        self.payloads = {}
        self.publishes = 0

    def contains(self, plan):
        existing = self.plans.get(plan.scope.corpus_id)
        if existing is not None and existing != plan:
            raise MetadataConflict("Conflict")
        return existing is not None

    def cached(self, profile, hashes):
        return {
            h: self.vectors[profile.profile_id, h]
            for h in hashes
            if (profile.profile_id, h) in self.vectors
        }

    def publish(self, plan, vectors):
        assert plan == prepare_plan(plan.chunks, plan.profile, plan.revision)
        for chunk in plan.chunks:
            if chunk.chunk_id in self.payloads and self.payloads[chunk.chunk_id] != asdict(chunk):
                raise MetadataConflict("Conflict")
        for chunk in plan.chunks:
            self.payloads[chunk.chunk_id] = asdict(chunk)
        for content_hash, vector in vectors.items():
            self.vectors.setdefault((plan.profile.profile_id, content_hash), vector)
        self.plans[plan.scope.corpus_id] = plan
        self.publishes += 1

    def search(self, scope, profile, vector, top_k):
        plan = self.plans.get(scope.corpus_id)
        if plan is None or plan.scope != scope or plan.profile != profile:
            raise CorpusNotFound("Missing scope")
        hits = [
            SearchHit(
                c,
                sum(
                    a * b
                    for a, b in zip(
                        vector, self.vectors[profile.profile_id, c.content_hash], strict=True
                    )
                ),
                scope,
            )
            for c in plan.chunks
        ]
        return tuple(sorted(hits, key=lambda h: (-h.score, h.chunk.chunk_id))[:top_k])
