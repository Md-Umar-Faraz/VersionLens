"""Bounded hybrid retrieval; either branch failure fails the complete request."""

import re
from collections.abc import Sequence
from dataclasses import replace

from app.database.contracts import CorpusScope, SearchHit
from app.ingestion.chunk_models import DocumentChunk
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.keyword import KeywordSearch
from app.retrieval.models import (
    _TERM_STOP_WORDS,
    HybridConfig,
    HybridHit,
    HybridResult,
    RankedRetriever,
    RetrievalError,
    normalized_terms,
    validate_request,
)

_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*[A-Za-z0-9_]")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_VERSION_NOTE_RE = re.compile(
    r"^\s*(?:added in|changed in|new in|deprecated(?:\s+since)?|removed in)\s+version\b",
    flags=re.IGNORECASE,
)
_VERSION_QUERY_RE = re.compile(
    r"\b(?:version|added|changed|deprecated|removed|since|introduced)\b",
    flags=re.IGNORECASE,
)
_HEADING_STOPWORDS = _TERM_STOP_WORDS | frozenset(
    "when where while have they them their there about into python can use using".split()
)


def _prose_chars(chunk: DocumentChunk) -> int:
    return sum(
        len(part.text.strip())
        for part in chunk.parts
        if part.kind == "text" and not part.is_overlap
    )


def _code_chars(chunk: DocumentChunk) -> int:
    return sum(
        len(part.text.strip())
        for part in chunk.parts
        if part.kind == "code" and not part.is_overlap
    )


def _is_explanatory(chunk: DocumentChunk) -> bool:
    if not chunk.parts:
        return False
    prose = _prose_chars(chunk)
    code = _code_chars(chunk)
    return prose >= 80 and prose >= code


def _is_code_heavy(chunk: DocumentChunk) -> bool:
    if not chunk.parts:
        return False
    prose = _prose_chars(chunk)
    code = _code_chars(chunk)
    return code >= 160 and prose < 140 and code >= prose * 2


def _is_version_note(chunk: DocumentChunk) -> bool:
    if not chunk.parts:
        return False
    text_parts = [
        part.text.strip()
        for part in chunk.parts
        if part.kind == "text" and not part.is_overlap and part.text.strip()
    ]
    return (
        bool(text_parts)
        and _code_chars(chunk) == 0
        and _prose_chars(chunk) < 140
        and all(_VERSION_NOTE_RE.match(text) for text in text_parts)
    )


def _query_terms(query: str) -> tuple[tuple[str, ...], frozenset[str]]:
    """Return specific identifier needles and normalized heading match tokens."""
    identifiers: list[str] = []
    for raw in _IDENTIFIER_PATTERN.findall(query):
        low = raw.lower()
        if ("." in raw or "_" in raw or _CAMEL_BOUNDARY.search(raw)) and low not in identifiers:
            identifiers.append(low)
    heading_tokens = normalized_terms(query, stop_words=_HEADING_STOPWORDS, min_len=2)
    return tuple(identifiers), heading_tokens


def _matches_anchor(
    identifiers: tuple[str, ...], query_tokens: frozenset[str], chunk: DocumentChunk
) -> bool:
    if not chunk.heading_path or not _is_explanatory(chunk):
        return False
    content_lower = chunk.content.lower()
    if identifiers and not any(ident in content_lower for ident in identifiers):
        # Allow dotted identifier suffix (e.g. "asyncio.TaskGroup" -> "taskgroup").
        suffixes = tuple(ident.rsplit(".", 1)[-1] for ident in identifiers)
        if not any(suffix in content_lower for suffix in suffixes):
            return False
    leaf_tokens = normalized_terms(chunk.heading_path[-1], stop_words=_HEADING_STOPWORDS, min_len=2)
    return bool(query_tokens & leaf_tokens)


def _normalized_adjustment(
    identifiers: tuple[str, ...],
    query_tokens: frozenset[str],
    chunk: DocumentChunk,
    *,
    is_version_query: bool,
) -> float:
    """Scale-invariant rerank preference bounded relative to max theoretical RRF."""
    if _is_version_note(chunk):
        return 0.0 if is_version_query else -0.50
    if _is_code_heavy(chunk):
        return -0.06
    if _is_explanatory(chunk):
        bonus = 0.06
        if _matches_anchor(identifiers, query_tokens, chunk):
            bonus += 0.06
        return bonus
    return 0.0


class HybridSearch:
    def __init__(
        self,
        semantic: RankedRetriever,
        keyword: RankedRetriever,
        config: HybridConfig | None = None,
    ):
        self.semantic = semantic
        self.keyword = keyword
        self.config = config if config is not None else HybridConfig()

    def _fetch_db_siblings(
        self, scope: CorpusScope, anchors: Sequence[DocumentChunk], *, max_total: int
    ) -> tuple[SearchHit, ...]:
        if not anchors or max_total <= 0 or not isinstance(self.keyword, KeywordSearch):
            return ()
        lookup = getattr(self.keyword.repository, "section_siblings", None)
        if not callable(lookup):
            return ()
        try:
            raw = lookup(scope, tuple(anchors), max_per_anchor=3, max_total=max_total)
        except Exception as error:
            raise RetrievalError(
                "Sibling retrieval branch failed; no hybrid result returned"
            ) from error
        if not isinstance(raw, (tuple, list)):
            return ()
        anchor_keys = {(a.document_id, a.heading_path, a.chunk_index) for a in anchors}
        validated: list[SearchHit] = []
        for item in raw:
            if not isinstance(item, SearchHit):
                continue
            chunk = item.chunk
            if item.scope != scope or (chunk.library_name, chunk.version) != (
                scope.library_name,
                scope.version,
            ):
                raise RetrievalError("Sibling lookup returned chunk outside requested scope")
            if any(
                doc_id == chunk.document_id
                and heading == chunk.heading_path
                and idx < chunk.chunk_index <= idx + 3
                for doc_id, heading, idx in anchor_keys
            ):
                validated.append(item)
        return tuple(validated)

    def _recover_with_siblings(
        self,
        query: str,
        scope: CorpusScope,
        pool: HybridResult,
        *,
        top_k: int,
    ) -> HybridResult:
        identifiers, query_tokens = _query_terms(query)
        is_version_query = bool(_VERSION_QUERY_RE.search(query))
        has_structured_chunks = any(
            _is_explanatory(hit.chunk) or _is_code_heavy(hit.chunk) or _is_version_note(hit.chunk)
            for hit in pool.hits
        )
        max_rrf = (self.config.semantic_weight + self.config.keyword_weight) / (
            self.config.rrf_k + 1
        )

        def rerank_key(hit: HybridHit) -> tuple[float, float, str]:
            norm_rrf = hit.rrf_score / max_rrf if max_rrf > 0 else 0.0
            delta = (
                _normalized_adjustment(
                    identifiers,
                    query_tokens,
                    hit.chunk,
                    is_version_query=is_version_query,
                )
                if has_structured_chunks
                else 0.0
            )
            return (-(norm_rrf + delta), -hit.rrf_score, hit.chunk.chunk_id)

        ranked = sorted(pool.hits, key=rerank_key)
        anchors = [
            hit for hit in ranked[:3] if _matches_anchor(identifiers, query_tokens, hit.chunk)
        ][:2]
        if not anchors:
            final_hits = tuple(
                replace(hit, rank=index) for index, hit in enumerate(ranked[:top_k], start=1)
            )
            algorithm = "weighted-rrf-section-v1" if has_structured_chunks else pool.algorithm
            return HybridResult(
                scope=scope,
                config=self.config,
                hits=final_hits,
                algorithm=algorithm,
            )

        pool_by_id = {hit.chunk.chunk_id: hit for hit in ranked}
        anchor_chunks = [hit.chunk for hit in anchors]
        max_siblings = min(3, max(1, top_k - len(anchors)))
        siblings_for_anchor: dict[str, list[HybridHit]] = {a.chunk_id: [] for a in anchor_chunks}
        seen_sibling_ids: set[str] = set()

        # First recover same-section following siblings already present in fused candidate pool.
        for anchor in anchor_chunks:
            in_pool = sorted(
                (
                    hit
                    for hit in ranked
                    if hit.chunk.document_id == anchor.document_id
                    and hit.chunk.heading_path == anchor.heading_path
                    and anchor.chunk_index < hit.chunk.chunk_index <= anchor.chunk_index + 3
                    and not _is_version_note(hit.chunk)
                    and (_prose_chars(hit.chunk) >= 60 or not hit.chunk.parts)
                ),
                key=lambda h: h.chunk.chunk_index,
            )
            for sib in in_pool:
                if sib.chunk.chunk_id in seen_sibling_ids or len(seen_sibling_ids) >= max_siblings:
                    continue
                seen_sibling_ids.add(sib.chunk.chunk_id)
                siblings_for_anchor[anchor.chunk_id].append(sib)

        # If fewer than max_siblings were found in candidate pool, query repository for remaining.
        if len(seen_sibling_ids) < max_siblings:
            for db_hit in self._fetch_db_siblings(scope, anchor_chunks, max_total=max_siblings):
                if len(seen_sibling_ids) >= max_siblings:
                    break
                cid = db_hit.chunk.chunk_id
                if cid in seen_sibling_ids or _is_version_note(db_hit.chunk):
                    continue
                parent = next(
                    (
                        a
                        for a in anchors
                        if a.chunk.document_id == db_hit.chunk.document_id
                        and a.chunk.heading_path == db_hit.chunk.heading_path
                        and a.chunk.chunk_index
                        < db_hit.chunk.chunk_index
                        <= a.chunk.chunk_index + 3
                    ),
                    None,
                )
                if parent is None:
                    continue
                existing = pool_by_id.get(cid)
                # Preserve exact RRF semantics: DB-only siblings were not scored by fusion (0.0).
                sib_hit = (
                    existing
                    if existing is not None
                    else HybridHit(
                        chunk=db_hit.chunk,
                        rank=0,
                        rrf_score=0.0,
                        semantic_rank=None,
                        keyword_rank=None,
                        semantic_score=None,
                        keyword_score=None,
                    )
                )
                seen_sibling_ids.add(cid)
                siblings_for_anchor[parent.chunk.chunk_id].append(sib_hit)

        merged: list[HybridHit] = []
        emitted: set[str] = set()
        for hit in ranked:
            cid = hit.chunk.chunk_id
            if cid not in emitted:
                merged.append(hit)
                emitted.add(cid)
            for sib in siblings_for_anchor.get(cid, ()):
                scid = sib.chunk.chunk_id
                if scid not in emitted:
                    merged.append(sib)
                    emitted.add(scid)
            if len(merged) >= top_k:
                break

        final_hits = tuple(
            replace(hit, rank=index) for index, hit in enumerate(merged[:top_k], start=1)
        )
        return HybridResult(
            scope=scope,
            config=self.config,
            hits=final_hits,
            algorithm="weighted-rrf-section-v1",
        )

    def search(self, query: str, scope: CorpusScope, *, top_k: int = 5) -> HybridResult:
        validate_request(query, top_k)
        # Sequential execution keeps provider/thread ownership unchanged. Empty
        # results are valid; exceptions never become a successful degraded search.
        try:
            semantic = self.semantic.search(query, scope, top_k=self.config.semantic_candidates)
        except Exception as error:
            raise RetrievalError(
                "Semantic retrieval branch failed; no hybrid result returned"
            ) from error
        try:
            keyword = self.keyword.search(query, scope, top_k=self.config.keyword_candidates)
        except Exception as error:
            raise RetrievalError(
                "Keyword retrieval branch failed; no hybrid result returned"
            ) from error

        pool_k = min(100, max(top_k, len(semantic) + len(keyword), 1))
        pool = reciprocal_rank_fusion(semantic, keyword, scope, self.config, top_k=pool_k)
        if top_k < 5 or not pool.hits:
            if len(pool.hits) <= top_k:
                return pool
            return HybridResult(
                scope=scope,
                config=self.config,
                hits=pool.hits[:top_k],
                algorithm=pool.algorithm,
            )
        return self._recover_with_siblings(query, scope, pool, top_k=top_k)
