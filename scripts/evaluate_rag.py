"""Reproducible 32-case cross-version RAG evaluation against PostgreSQL and local Ollama."""

import argparse
import asyncio
import json
import statistics
import sys
import time
import uuid
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import Settings  # noqa: E402
from app.database.catalog import PostgresCorpusCatalog  # noqa: E402
from app.database.connection import create_database_engine  # noqa: E402
from app.database.postgres import PostgresVectorRepository  # noqa: E402
from app.ingestion import (  # noqa: E402
    ChunkingConfig,
    DocumentationFetcher,
    DocumentChunker,
    DocumentMetadata,
    FetchPolicy,
)
from app.retrieval import HybridSearch, KeywordSearch, SemanticSearch  # noqa: E402
from app.retrieval.evidence import select_evidence  # noqa: E402
from app.services.answers import AnswerService  # noqa: E402
from app.services.embeddings.local import SentenceTransformerProvider  # noqa: E402
from app.services.generation.errors import GenerationError  # noqa: E402
from app.services.generation.factory import build_generation_provider  # noqa: E402
from app.services.generation.models import (  # noqa: E402
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
)
from app.services.indexing import IndexingService  # noqa: E402


async def _provision_clean_parse_scopes(
    engine, embeddings: SentenceTransformerProvider
) -> dict[str, object]:
    """Index fresh 3.12.16 and 3.13.18 docs with current parse_html into an isolated DB."""
    policy = FetchPolicy(allowed_hosts=frozenset({"docs.python.org"}))
    fetcher = DocumentationFetcher(policy)
    releases = [
        (
            "3.12.16",
            "https://docs.python.org/3.12/library/asyncio.html",
            "https://docs.python.org/3.12/library/asyncio-task.html",
        ),
        (
            "3.13.18",
            "https://docs.python.org/3.13/library/asyncio.html",
            "https://docs.python.org/3.13/library/asyncio-task.html",
        ),
    ]
    repo = PostgresVectorRepository(engine)
    indexer = IndexingService(embeddings, repo)
    by_version = {}
    for version, overview_url, task_url in releases:
        d1 = await fetcher.fetch(overview_url)
        d2 = await fetcher.fetch(task_url)
        meta = DocumentMetadata(library_name="python", version=version)
        c1 = DocumentChunker(ChunkingConfig(max_chars=800, overlap_chars=80)).chunk(d1, meta)
        c2 = DocumentChunker(ChunkingConfig(max_chars=700, overlap_chars=70)).chunk(d2, meta)
        scope = indexer.index((*c1, *c2), revision=f"clean-parse-{version}")
        assert scope is not None
        by_version[version] = scope
    return by_version


async def run_evaluation(
    *,
    retrieval_only: bool = False,
    output_path: Path | None = None,
    keep_alive: int = 120,
    isolated_clean_parse: bool = False,
    corpus_set: str = "legacy",
    provider: str | None = None,
    model: str | None = None,
    delay_s: float = 0.0,
    reasoning_effort: str | None = None,
) -> int:
    eval_path = ROOT / "scripts" / "rag_eval_set.json"
    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    base_settings = Settings()
    gen_updates: dict[str, object] = {"keep_alive": keep_alive}
    if provider is not None:
        gen_updates["provider"] = provider
        if provider == "openrouter":
            gen_updates["base_url"] = DEFAULT_OPENROUTER_BASE_URL
            gen_updates["model"] = model or DEFAULT_OPENROUTER_MODEL
        else:
            gen_updates["base_url"] = DEFAULT_OLLAMA_BASE_URL
            gen_updates["model"] = model or DEFAULT_OLLAMA_MODEL
    elif model is not None:
        gen_updates["model"] = model
    if reasoning_effort is not None:
        gen_updates["reasoning_effort"] = reasoning_effort
    settings = base_settings.model_copy(
        update={"generation": base_settings.generation.model_copy(update=gen_updates)}
    )

    admin_engine = None
    schema_name = None
    if isolated_clean_parse:
        if settings.admin_database_url is None:
            raise ValueError(
                "VERSIONLENS_ADMIN_DATABASE_URL is required for --isolated-clean-parse"
            )
        test_url = make_url(settings.admin_database_url.get_secret_value()).set(
            database="versionlens_test"
        )
        schema_name = f"versionlens_eval_{uuid.uuid4().hex[:12]}"
        admin_engine = create_engine(test_url, hide_parameters=True)
        with admin_engine.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA "{schema_name}"'))
        engine = create_engine(
            test_url,
            hide_parameters=True,
            pool_size=2,
            max_overflow=0,
            connect_args={
                "connect_timeout": settings.database_connect_timeout,
                "options": f"-c search_path={schema_name},public "
                f"-c statement_timeout={settings.database_statement_timeout_ms}",
            },
        )
        alembic_cfg = Config(str(ROOT / "backend" / "alembic.ini"))
        with engine.begin() as conn:
            alembic_cfg.attributes["connection"] = conn
            command.upgrade(alembic_cfg, "head")
    else:
        engine = create_database_engine(settings)

    try:
        embeddings = SentenceTransformerProvider(
            settings.embedding_cache_dir, settings.embedding_batch_size
        )
        if isolated_clean_parse:
            by_version = await _provision_clean_parse_scopes(engine, embeddings)
            catalog = {}
            for case in cases:
                catalog[case["corpus_id"]] = by_version[case["version"]]
        elif corpus_set == "clean":
            clean_by_key = {
                (rev.scope.library_name, rev.scope.version): rev.scope
                for rev in PostgresCorpusCatalog(engine).list_revisions()
                if rev.clean_parser and rev.preferred
            }
            catalog = {}
            for case in cases:
                catalog[case["corpus_id"]] = clean_by_key[(case["library_name"], case["version"])]
        else:
            catalog = {
                scope.corpus_id: scope for scope in PostgresCorpusCatalog(engine).list_ready()
            }

        repo = PostgresVectorRepository(engine)
        hybrid = HybridSearch(SemanticSearch(embeddings, repo), KeywordSearch(repo))
        service = AnswerService(
            hybrid,
            build_generation_provider(settings.generation, settings.openrouter_api_key),
            settings.generation,
        )

        results = []
        t_suite_start = time.monotonic()
        for case in cases:
            scope = catalog[case["corpus_id"]]
            assert scope.library_name == case["library_name"]
            assert scope.version == case["version"]

            t0 = time.monotonic()
            retrieval = hybrid.search(case["question"], scope, top_k=10)
            selection = select_evidence(case["question"], scope, retrieval, settings.generation)
            wrong_version_hits = sum(
                1
                for hit in retrieval.hits
                if hit.chunk.version != scope.version
                or not hit.chunk.source_url.startswith(case["expected_url_prefix"])
            )
            expected_sub = case["expected_evidence_substring"]
            first_relevant_rank = None
            if expected_sub is not None:
                needle = expected_sub.casefold()
                first_relevant_rank = next(
                    (
                        rank
                        for rank, hit in enumerate(retrieval.hits, 1)
                        if needle in hit.chunk.content.casefold()
                    ),
                    None,
                )
            recall_at_5 = (
                first_relevant_rank is not None and first_relevant_rank <= 5
                if expected_sub is not None
                else None
            )
            recall_at_10 = first_relevant_rank is not None if expected_sub is not None else None
            mrr = (
                (1.0 / first_relevant_rank if first_relevant_rank is not None else 0.0)
                if expected_sub is not None
                else None
            )
            selected_relevant = (
                any(
                    expected_sub.casefold() in ev.passage.text.casefold()
                    for ev in selection.evidence
                )
                if expected_sub is not None
                else None
            )

            status = "skipped" if retrieval_only else "error"
            reason = "retrieval_only" if retrieval_only else ""
            citations_valid = True
            claims_count = 0
            citations_count = 0
            answer_preview = ""
            actual_model = None
            prompt_tokens = None
            output_tokens = None
            stop_eval = False
            if not retrieval_only:
                try:
                    answer = await service.answer(case["question"], scope)
                    status = answer.status
                    reason = answer.reason
                    claims_count = len(answer.claims)
                    citations_count = len(answer.citations)
                    answer_preview = answer.answer[:160]
                    if answer.generation is not None:
                        actual_model = answer.generation.model
                        prompt_tokens = answer.generation.prompt_tokens
                        output_tokens = answer.generation.output_tokens
                    citation_map = {c.evidence_id: c for c in answer.citations}
                    for cit in answer.citations:
                        if (
                            cit.chunk.version != scope.version
                            or not cit.chunk.source_url.startswith(case["expected_url_prefix"])
                        ):
                            citations_valid = False
                    for claim in answer.claims:
                        for sup in claim.supports:
                            cit = citation_map.get(sup.evidence_id)
                            if cit is None or sup.quote not in cit.chunk.content:
                                citations_valid = False
                except GenerationError as error:
                    status = "generation_error"
                    reason = f"{type(error).__name__}: {error}"
                    citations_valid = False
                    if "rate limit" in str(error).lower() or "429" in str(error):
                        stop_eval = True

            elapsed = round(time.monotonic() - t0, 3)
            row = {
                "id": case["id"],
                "category": case["category"],
                "version": scope.version,
                "expected_status": case["expected_status"],
                "observed_status": status,
                "reason": reason,
                "retrieval_hits": len(retrieval.hits),
                "wrong_version_hits": wrong_version_hits,
                "first_relevant_rank": first_relevant_rank,
                "recall_at_5": recall_at_5,
                "recall_at_10": recall_at_10,
                "mrr": round(mrr, 4) if mrr is not None else None,
                "selected_relevant": selected_relevant,
                "claims_count": claims_count,
                "citations_count": citations_count,
                "citations_valid": citations_valid,
                "actual_model": actual_model,
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "elapsed_s": elapsed,
                "answer_preview": answer_preview,
            }
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if stop_eval:
                print("STOPPING_EVAL: rate limit encountered", flush=True)
                break
            if not retrieval_only and delay_s > 0:
                await asyncio.sleep(delay_s)

        total_elapsed = round(time.monotonic() - t_suite_start, 2)
        answerable = [r for r in results if r["expected_status"] == "answered"]
        unanswerable = [r for r in results if r["expected_status"] == "insufficient_evidence"]
        latencies = sorted(r["elapsed_s"] for r in results)
        p95_index = max(0, min(len(latencies) - 1, int(0.95 * len(latencies)) - 1))

        abstained_rows = [r for r in results if r["observed_status"] == "insufficient_evidence"]
        true_abstentions = [
            r for r in abstained_rows if r["expected_status"] == "insufficient_evidence"
        ]

        models_used: dict[str, int] = {}
        for row in results:
            model_name = row["actual_model"]
            if isinstance(model_name, str):
                models_used[model_name] = models_used.get(model_name, 0) + 1

        summary = {
            "sample_size": len(results),
            "answerable_count": len(answerable),
            "unanswerable_count": len(unanswerable),
            "provider": settings.generation.provider,
            "model": settings.generation.model,
            "models_used": models_used,
            "corpus_mode": (
                "isolated_clean_parse" if isolated_clean_parse else f"live_db_{corpus_set}"
            ),
            "keep_alive_s": keep_alive,
            "retrieval_metrics": {
                "recall_at_5": (
                    round(sum(1 for r in answerable if r["recall_at_5"]) / len(answerable), 4)
                    if answerable
                    else None
                ),
                "recall_at_10": (
                    round(sum(1 for r in answerable if r["recall_at_10"]) / len(answerable), 4)
                    if answerable
                    else None
                ),
                "mrr": (
                    round(sum(r["mrr"] for r in answerable) / len(answerable), 4)
                    if answerable
                    else None
                ),
                "evidence_selection_relevance": (
                    round(sum(1 for r in answerable if r["selected_relevant"]) / len(answerable), 4)
                    if answerable
                    else None
                ),
                "wrong_version_hits_total": sum(r["wrong_version_hits"] for r in results),
                "wrong_version_rate": round(
                    sum(1 for r in results if r["wrong_version_hits"] > 0) / len(results), 4
                ),
            },
            "generation_metrics": {
                "mode": "retrieval_only" if retrieval_only else "end_to_end",
                "answerability_accuracy": (
                    round(
                        sum(1 for r in answerable if r["observed_status"] == "answered")
                        / len(answerable),
                        4,
                    )
                    if not retrieval_only and answerable
                    else None
                ),
                "abstention_precision": (
                    round(len(true_abstentions) / len(abstained_rows), 4)
                    if not retrieval_only and abstained_rows
                    else None
                ),
                "abstention_recall": (
                    round(len(true_abstentions) / len(unanswerable), 4)
                    if not retrieval_only and unanswerable
                    else None
                ),
                "expected_status_match": (
                    sum(1 for r in results if r["observed_status"] == r["expected_status"])
                    if not retrieval_only
                    else None
                ),
                "citation_validity_rate": (
                    round(sum(1 for r in results if r["citations_valid"]) / len(results), 4)
                    if not retrieval_only
                    else None
                ),
                "generation_failures": (
                    sum(1 for r in results if r["observed_status"] == "generation_error")
                    if not retrieval_only
                    else None
                ),
            },
            "latency_s": {
                "total": total_elapsed,
                "mean": round(statistics.mean(latencies), 3),
                "p50": round(statistics.median(latencies), 3),
                "p95": round(latencies[p95_index], 3),
            },
        }
        payload = {"summary": summary, "results": results}
        if output_path is not None:
            output_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        print("\nSUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    finally:
        engine.dispose()
        if admin_engine is not None and schema_name is not None:
            try:
                with admin_engine.begin() as conn:
                    conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE'))
            finally:
                admin_engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VersionLens cross-version RAG evaluation")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--keep-alive", type=int, default=120)
    parser.add_argument("--isolated-clean-parse", action="store_true")
    parser.add_argument("--corpus-set", choices=("legacy", "clean"), default="legacy")
    parser.add_argument("--provider", choices=("ollama", "openrouter"), default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--delay-s", type=float, default=0.0)
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high"),
        default=None,
    )
    args = parser.parse_args()
    return asyncio.run(
        run_evaluation(
            retrieval_only=args.retrieval_only,
            output_path=args.output,
            keep_alive=args.keep_alive,
            isolated_clean_parse=args.isolated_clean_parse,
            corpus_set=args.corpus_set,
            provider=args.provider,
            model=args.model,
            delay_s=args.delay_s,
            reasoning_effort=args.reasoning_effort,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
