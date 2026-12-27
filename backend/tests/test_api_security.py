"""Unit tests for Phase 2 API security: auth, rate limiting, global cap, proxy IP, headers."""

import asyncio
import hmac
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pytest
from generation_support import SCOPE, FakeGenerator, retriever
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.api.dependencies import AnswerRuntime
from app.api.security import AnswerAdmissionGuard, resolve_client_ip
from app.core.config import Settings
from app.database.health import DatabaseReadiness
from app.main import create_app
from app.services.answers import AnswerService
from app.services.generation.errors import GenerationError
from app.services.generation.models import GenerationConfig

pytestmark = pytest.mark.anyio


def _answer_payload() -> dict[str, object]:
    return {"question": "What is asyncio.TaskGroup?", "scope": SCOPE.model_dump()}


def _make_app(settings: Settings, *, factory_spy: Mock | None = None):
    app = create_app(settings)
    if factory_spy is not None:
        app.state.answer_runtime = AnswerRuntime(settings, factory_spy)
    else:
        app.state.answer_runtime = AnswerRuntime(
            settings,
            lambda: AnswerService(retriever(), FakeGenerator(), GenerationConfig()),
        )
    return app


def _assert_security_headers(response, *, expect_no_store: bool = True) -> None:
    assert response.headers.get("x-content-type-options") == "nosniff"
    assert response.headers.get("x-frame-options") == "DENY"
    assert response.headers.get("referrer-policy") == "no-referrer"
    if expect_no_store:
        assert response.headers.get("cache-control") == "no-store"


async def test_api_key_optional_public_access_and_validation(monkeypatch):
    public_app = _make_app(Settings(_env_file=None))
    assert Settings(_env_file=None).api_key is None
    assert Settings(_env_file=None, api_key="   ").api_key is None

    async with AsyncClient(transport=ASGITransport(app=public_app), base_url="http://test") as c:
        resp = await c.post("/api/v1/answers", json=_answer_payload())
        assert resp.status_code == 200
        _assert_security_headers(resp)

    secret_settings = Settings(
        _env_file=None,
        api_key="demo-secret-key-123",
        environment="production",
    )
    assert "demo-secret-key-123" not in repr(secret_settings)
    assert "demo-secret-key-123" not in secret_settings.model_dump_json()

    factory_spy = Mock(return_value=AnswerService(retriever(), FakeGenerator(), GenerationConfig()))
    protected_app = _make_app(secret_settings, factory_spy=factory_spy)
    monkeypatch.setattr(
        "app.api.health.check_database_readiness",
        lambda _s: DatabaseReadiness("ready", "ready", "0.8.7", "ready", "0002", "0002"),
    )
    monkeypatch.setattr(
        "app.api.health.check_ollama_readiness", AsyncMock(return_value=("ready", True))
    )

    digest_calls: list[tuple[bytes, bytes]] = []
    real_compare_digest = hmac.compare_digest

    def spy_compare_digest(a, b):
        digest_calls.append((bytes(a), bytes(b)))
        return real_compare_digest(a, b)

    monkeypatch.setattr("app.api.security.hmac.compare_digest", spy_compare_digest)

    async with AsyncClient(
        transport=ASGITransport(app=protected_app), base_url="http://test"
    ) as client:
        # Public endpoints remain accessible when API key is configured.
        assert (await client.get("/api/v1/health/live")).status_code == 200
        assert (await client.get("/api/v1/health/ready")).status_code == 200

        # Missing / invalid key -> 401 without calling AnswerService factory or disclosing secret.
        missing = await client.post("/api/v1/answers", json=_answer_payload())
        assert missing.status_code == 401
        assert missing.json()["detail"]["code"] == "unauthorized"
        assert "demo-secret-key-123" not in missing.text
        _assert_security_headers(missing)

        invalid = await client.post(
            "/api/v1/answers",
            json=_answer_payload(),
            headers={"X-API-Key": "wrong-key"},
        )
        assert invalid.status_code == 401
        assert len(digest_calls) == 1
        assert "demo-secret-key-123" not in invalid.text
        factory_spy.assert_not_called()

        # Valid key -> 200 via constant-time compare.
        valid = await client.post(
            "/api/v1/answers",
            json=_answer_payload(),
            headers={"X-API-Key": "demo-secret-key-123"},
        )
        assert valid.status_code == 200
        assert len(digest_calls) == 2
        factory_spy.assert_called_once()


async def test_per_client_minute_and_daily_limits_and_expiry(monkeypatch):
    clock = [100.0]
    utc_now = [datetime(2026, 12, 26, 23, 59, 0, tzinfo=UTC)]

    factory_spy = Mock(
        side_effect=lambda: AnswerService(retriever(), FakeGenerator(), GenerationConfig())
    )
    settings = Settings(
        _env_file=None,
        answer_rate_limit_per_minute=2,
        answer_rate_limit_per_day=3,
        answer_global_daily_cap=35,
    )
    app = _make_app(settings, factory_spy=factory_spy)
    guard = AnswerAdmissionGuard(
        rate_limit_enabled=True,
        per_minute=2,
        per_day=3,
        global_daily_cap=35,
        monotonic_fn=lambda: clock[0],
        utc_now_fn=lambda: utc_now[0],
    )
    app.state.answer_guard = guard

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/api/v1/answers", json=_answer_payload())).status_code == 200
        assert (await client.post("/api/v1/answers", json=_answer_payload())).status_code == 200

        # 3rd request within 60s hits per-minute limit -> 429 + Retry-After, no extra work.
        blocked_min = await client.post("/api/v1/answers", json=_answer_payload())
        assert blocked_min.status_code == 429
        assert int(blocked_min.headers["retry-after"]) == 60
        _assert_security_headers(blocked_min)
        assert guard._global_count == 2  # Rejected request did not consume global quota.

        # Advance 61s on the same UTC day -> minute window expires, 3rd daily request succeeds.
        clock[0] += 61.0
        assert (await client.post("/api/v1/answers", json=_answer_payload())).status_code == 200
        assert guard._global_count == 3

        # Advance another 61s -> minute window open, but daily limit (3) reached.
        clock[0] += 61.0
        blocked_day = await client.post("/api/v1/answers", json=_answer_payload())
        assert blocked_day.status_code == 429
        assert int(blocked_day.headers["retry-after"]) >= 1
        assert guard._global_count == 3

        # Cross UTC midnight -> daily window resets.
        utc_now[0] = datetime(2026, 12, 27, 0, 0, 1, tzinfo=UTC)
        assert (await client.post("/api/v1/answers", json=_answer_payload())).status_code == 200


async def test_concurrent_rate_limit_and_bounded_client_tracking():
    clock = [10.0]
    guard = AnswerAdmissionGuard(
        rate_limit_enabled=True,
        per_minute=5,
        per_day=20,
        global_daily_cap=50,
        max_clients=4,
        monotonic_fn=lambda: clock[0],
        utc_now_fn=lambda: datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC),
    )

    async def attempt(ip: str) -> bool:
        try:
            await guard.admit(ip)
            return True
        except Exception:
            return False

    results = await asyncio.gather(*(attempt("203.0.113.10") for _ in range(12)))
    assert sum(1 for r in results if r) == 5
    assert guard._global_count == 5

    # Track 10 distinct IPs -> dictionary size remains bounded at max_clients (4).
    for idx in range(10):
        clock[0] += 0.1
        await guard.admit(f"198.51.100.{idx}")
    assert len(guard._clients) <= 4


async def test_global_daily_cap_default_ip_independence_rollover_and_provider_failures():
    assert Settings(_env_file=None).answer_global_daily_cap == 35

    utc_now = [datetime(2026, 12, 26, 23, 59, 50, tzinfo=UTC)]
    factory_spy = Mock()
    gen_calls = 0

    class FailingGenerator(FakeGenerator):
        async def generate(self, request):
            nonlocal gen_calls
            gen_calls += 1
            raise GenerationError("upstream failed")

    settings = Settings(
        _env_file=None,
        trust_proxy_headers=True,
        answer_rate_limit_per_minute=10,
        answer_rate_limit_per_day=10,
        answer_global_daily_cap=3,
    )
    app = create_app(settings)
    factory_spy.return_value = AnswerService(retriever(), FailingGenerator(), GenerationConfig())
    app.state.answer_runtime = AnswerRuntime(settings, factory_spy)
    guard = AnswerAdmissionGuard(
        rate_limit_enabled=True,
        per_minute=10,
        per_day=10,
        global_daily_cap=3,
        utc_now_fn=lambda: utc_now[0],
    )
    app.state.answer_guard = guard

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Three different IPs exhaust global cap of 3 even though generator fails (502).
        for idx in range(3):
            resp = await client.post(
                "/api/v1/answers",
                json=_answer_payload(),
                headers={"True-Client-IP": f"198.51.100.{idx + 1}"},
            )
            assert resp.status_code == 502

        # 4th distinct IP is rejected before touching runtime/generation.
        blocked = await client.post(
            "/api/v1/answers",
            json=_answer_payload(),
            headers={"True-Client-IP": "198.51.100.99"},
        )
        assert blocked.status_code == 429
        assert blocked.json()["detail"]["code"] == "global_quota_exceeded"
        assert int(blocked.headers["retry-after"]) == 10
        assert gen_calls == 3

        # Advance past UTC midnight -> global quota rolls over.
        utc_now[0] = utc_now[0] + timedelta(seconds=15)
        app.state.answer_runtime = AnswerRuntime(
            settings,
            lambda: AnswerService(retriever(), FakeGenerator(), GenerationConfig()),
        )
        after_midnight = await client.post(
            "/api/v1/answers",
            json=_answer_payload(),
            headers={"True-Client-IP": "198.51.100.99"},
        )
        assert after_midnight.status_code == 200


async def test_global_cap_concurrency_and_lifecycle_short_circuit(monkeypatch):
    guard = AnswerAdmissionGuard(
        rate_limit_enabled=True,
        per_minute=100,
        per_day=100,
        global_daily_cap=4,
    )

    async def admit_ip(idx: int) -> bool:
        try:
            await guard.admit(f"203.0.113.{idx}")
            return True
        except Exception:
            return False

    results = await asyncio.gather(*(admit_ip(i) for i in range(10)))
    assert sum(1 for r in results if r) == 4

    # Unauthorized & rate-limited requests must never call AnswerRuntime.answer().
    settings = Settings(
        _env_file=None,
        api_key="top-secret",
        answer_rate_limit_per_minute=1,
        answer_global_daily_cap=1,
    )
    app = create_app(settings)
    answer_spy = AsyncMock()
    app.state.answer_runtime.answer = answer_spy

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/api/v1/answers", json=_answer_payload())).status_code == 401
        answer_spy.assert_not_called()

        # Exhaust cap with valid request -> fails or succeeds once, next hits 429.
        answer_spy.return_value = await AnswerService(
            retriever(), FakeGenerator(), GenerationConfig()
        ).answer("q", SCOPE)
        assert (
            await client.post(
                "/api/v1/answers",
                json=_answer_payload(),
                headers={"X-API-Key": "top-secret"},
            )
        ).status_code == 200
        assert (
            await client.post(
                "/api/v1/answers",
                json=_answer_payload(),
                headers={"X-API-Key": "top-secret"},
            )
        ).status_code == 429
        assert answer_spy.await_count == 1


def _fake_request(client_host: str | None, headers: dict[str, str]):
    req = Mock()
    req.client = Mock(host=client_host) if client_host is not None else None
    req.headers = {k.lower(): v for k, v in headers.items()}
    return req


def test_resolve_client_ip_trust_modes_and_validation():
    spoofed = {
        "x-forwarded-for": "203.0.113.50",
        "true-client-ip": "203.0.113.51",
        "cf-connecting-ip": "203.0.113.53",
        "x-real-ip": "203.0.113.52",
    }
    # 1. Direct requests with proxy trust disabled ignore all forwarded headers.
    assert resolve_client_ip(_fake_request("127.0.0.1", spoofed), False) == "127.0.0.1"
    assert resolve_client_ip(_fake_request("::ffff:127.0.0.1", spoofed), False) == "127.0.0.1"
    assert resolve_client_ip(_fake_request(None, spoofed), False) == "unknown"

    # 2 & 5. Trusted Render-style requests prefer True-Client-IP over conflicting headers.
    assert (
        resolve_client_ip(
            _fake_request(
                "10.0.0.2",
                {
                    "true-client-ip": "198.51.100.8",
                    "cf-connecting-ip": "198.51.100.9",
                    "x-forwarded-for": "203.0.113.1, 198.51.100.9",
                },
            ),
            True,
        )
        == "198.51.100.8"
    )

    # 3. Trusted requests fall back to CF-Connecting-IP when True-Client-IP is absent/invalid.
    assert (
        resolve_client_ip(
            _fake_request(
                "10.0.0.2",
                {
                    "true-client-ip": "bad-value",
                    "cf-connecting-ip": "2001:db8::9",
                    "x-forwarded-for": "203.0.113.1",
                },
            ),
            True,
        )
        == "2001:db8::9"
    )

    # 4 & 9. Right-to-left X-Forwarded-For stops prepended spoofed client IPs and skips proxies.
    assert (
        resolve_client_ip(
            _fake_request(
                "10.0.0.2",
                {"x-forwarded-for": "203.0.113.1, 198.51.100.8, 10.0.0.2"},
            ),
            True,
        )
        == "198.51.100.8"
    )
    assert (
        resolve_client_ip(
            _fake_request(
                "10.0.0.2",
                {"x-forwarded-for": "203.0.113.1, 2001:db8::1, 10.0.0.2"},
            ),
            True,
        )
        == "2001:db8::1"
    )
    # Multi-value True-Client-IP is rejected as non-single-IP.
    assert (
        resolve_client_ip(
            _fake_request(
                "10.0.0.2",
                {"true-client-ip": "1.1.1.1, 2.2.2.2"},
            ),
            True,
        )
        == "10.0.0.2"
    )

    # 8. IPv4-mapped IPv6 normalizes to canonical IPv4 across headers and peer IP.
    assert (
        resolve_client_ip(
            _fake_request("10.0.0.2", {"true-client-ip": "::ffff:198.51.100.8"}),
            True,
        )
        == "198.51.100.8"
    )
    assert (
        resolve_client_ip(
            _fake_request("::ffff:198.51.100.7", {}),
            True,
        )
        == "198.51.100.7"
    )

    # 6 & 7. Missing or malformed IPv4/IPv6 headers safely fall back to peer host / unknown.
    assert (
        resolve_client_ip(
            _fake_request(
                "10.0.0.9",
                {"true-client-ip": "bad\nheader", "x-forwarded-for": "999.1.1.1"},
            ),
            True,
        )
        == "10.0.0.9"
    )
    assert (
        resolve_client_ip(
            _fake_request("10.0.0.9", {"x-forwarded-for": "198.51.100.8, 2001:db8:::1"}),
            True,
        )
        == "10.0.0.9"
    )
    assert resolve_client_ip(_fake_request("not-an-ip", {}), True) == "unknown"


async def test_proxy_client_isolation_and_shared_proxy_global_cap():
    settings = Settings(
        _env_file=None,
        trust_proxy_headers=True,
        answer_rate_limit_per_minute=2,
        answer_rate_limit_per_day=5,
        answer_global_daily_cap=3,
    )
    app = _make_app(settings)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Distinct clients behind Render get independent per-client limits.
        for _ in range(2):
            assert (
                await client.post(
                    "/api/v1/answers",
                    json=_answer_payload(),
                    headers={"True-Client-IP": "198.51.100.1"},
                )
            ).status_code == 200
        assert (
            await client.post(
                "/api/v1/answers",
                json=_answer_payload(),
                headers={"True-Client-IP": "198.51.100.1"},
            )
        ).status_code == 429

        # Different visitor shares same proxy edge, gets own quota until global cap (3) hits.
        assert (
            await client.post(
                "/api/v1/answers",
                json=_answer_payload(),
                headers={"True-Client-IP": "198.51.100.2"},
            )
        ).status_code == 200
        global_blocked = await client.post(
            "/api/v1/answers",
            json=_answer_payload(),
            headers={"True-Client-IP": "198.51.100.2"},
        )
        assert global_blocked.status_code == 429
        assert global_blocked.json()["detail"]["code"] == "global_quota_exceeded"
        assert app.state.answer_guard._global_count == 3


async def test_security_headers_on_success_errors_preflight_and_500():
    settings = Settings(
        _env_file=None,
        api_key="sec-key",
        cors_origins=["http://127.0.0.1:5173"],
    )
    app = _make_app(settings)

    @app.get("/api/v1/test-boom")
    async def boom():
        raise RuntimeError("sensitive internal trace")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 200 success
        ok_resp = await client.get("/api/v1/health/live")
        assert ok_resp.status_code == 200
        _assert_security_headers(ok_resp)

        # 401 unauthorized
        unauth = await client.post("/api/v1/answers", json=_answer_payload())
        assert unauth.status_code == 401
        _assert_security_headers(unauth)

        # 422 validation failure
        bad = await client.post(
            "/api/v1/answers",
            json={"question": ""},
            headers={"X-API-Key": "sec-key"},
        )
        assert bad.status_code == 422
        _assert_security_headers(bad)

        # 500 unhandled exception caught safely with headers and no trace leak
        err = await client.get("/api/v1/test-boom")
        assert err.status_code == 500
        assert "sensitive internal trace" not in err.text
        _assert_security_headers(err)

        # CORS OPTIONS preflight includes headers and allows X-API-Key
        options = await client.options(
            "/api/v1/answers",
            headers={
                "Origin": "http://127.0.0.1:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type, X-API-Key",
            },
        )
        assert options.status_code == 200
        assert "x-api-key" in options.headers.get("access-control-allow-headers", "").lower()
        _assert_security_headers(options)


def test_rate_limit_settings_validation_bounds():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, answer_rate_limit_per_minute=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, answer_rate_limit_per_day=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, answer_global_daily_cap=0)


async def test_single_flight_busy_does_not_burn_client_or_global_quota():
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingGenerator(FakeGenerator):
        async def generate(self, request):
            started.set()
            await release.wait()
            return await super().generate(request)

    settings = Settings(
        _env_file=None,
        answer_rate_limit_per_minute=5,
        answer_rate_limit_per_day=5,
        answer_global_daily_cap=2,
    )
    app = create_app(settings)
    app.state.answer_runtime = AnswerRuntime(
        settings,
        lambda: AnswerService(retriever(), BlockingGenerator(), GenerationConfig()),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        first_task = asyncio.create_task(client.post("/api/v1/answers", json=_answer_payload()))
        await started.wait()

        busy_resp = await client.post("/api/v1/answers", json=_answer_payload())
        assert busy_resp.status_code == 503
        assert busy_resp.json()["detail"]["code"] == "generation_unavailable"
        assert app.state.answer_guard._global_count == 1
        assert app.state.answer_guard._clients["127.0.0.1"].day_count == 1

        release.set()
        first_resp = await first_task
        assert first_resp.status_code == 200
        assert app.state.answer_guard._global_count == 1

        # Second quota slot is still intact after the rejected 503.
        second_resp = await client.post("/api/v1/answers", json=_answer_payload())
        assert second_resp.status_code == 200
        assert app.state.answer_guard._global_count == 2


async def test_daily_cap_retry_after_precedes_minute_window_when_both_full():
    clock = [100.0]
    utc_now = [datetime(2026, 12, 26, 23, 50, 0, tzinfo=UTC)]
    guard = AnswerAdmissionGuard(
        rate_limit_enabled=True,
        per_minute=2,
        per_day=2,
        global_daily_cap=10,
        monotonic_fn=lambda: clock[0],
        utc_now_fn=lambda: utc_now[0],
    )
    await guard.admit("198.51.100.1")
    await guard.admit("198.51.100.1")

    with pytest.raises(Exception) as caught:
        await guard.admit("198.51.100.1")
    assert caught.value.status_code == 429
    # Must report ~600s until UTC midnight, NOT 60s from minute window.
    assert int(caught.value.headers["Retry-After"]) == 600


async def test_unauthenticated_malformed_body_returns_401_before_validation():
    app = _make_app(Settings(_env_file=None, api_key="strict-key"))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/api/v1/answers", json={"unexpected": "body"})
    assert resp.status_code == 401
    _assert_security_headers(resp)


async def test_interleaving_between_guard_reservation_and_runtime_prevents_quota_burn():
    from app.api.dependencies import get_answer_runtime

    between_guard_and_runtime = asyncio.Event()
    allow_runtime_start = asyncio.Event()

    settings = Settings(
        _env_file=None,
        trust_proxy_headers=True,
        answer_rate_limit_per_minute=5,
        answer_rate_limit_per_day=5,
        answer_global_daily_cap=35,
    )
    app = _make_app(settings)
    base_runtime = app.state.answer_runtime

    async def pausing_runtime():
        # Runs strictly after require_answer_access, strictly before AnswerRuntime.answer().
        between_guard_and_runtime.set()
        await allow_runtime_start.wait()
        return base_runtime

    app.dependency_overrides[get_answer_runtime] = pausing_runtime

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        req_a = asyncio.create_task(
            client.post(
                "/api/v1/answers",
                json=_answer_payload(),
                headers={"True-Client-IP": "198.51.100.1"},
            )
        )
        await between_guard_and_runtime.wait()

        # Exact race point: guard has reserved slot, AnswerRuntime.active is STILL None.
        assert app.state.answer_guard.has_reservation is True
        assert base_runtime.active is None

        # Request B arrives from another IP during this window: must get 503 with ZERO quota burn.
        req_b_resp = await client.post(
            "/api/v1/answers",
            json=_answer_payload(),
            headers={"True-Client-IP": "198.51.100.2"},
        )
        assert req_b_resp.status_code == 503
        assert req_b_resp.json()["detail"]["code"] == "generation_unavailable"
        assert app.state.answer_guard._global_count == 1
        assert "198.51.100.2" not in app.state.answer_guard._clients

        allow_runtime_start.set()
        req_a_resp = await req_a
        assert req_a_resp.status_code == 200
        assert app.state.answer_guard.has_reservation is False
        assert base_runtime.active is None

        # Subsequent request proceeds normally once slot is released.
        app.dependency_overrides.clear()
        req_c_resp = await client.post(
            "/api/v1/answers",
            json=_answer_payload(),
            headers={"True-Client-IP": "198.51.100.2"},
        )
        assert req_c_resp.status_code == 200
        assert app.state.answer_guard._global_count == 2


async def test_simultaneous_slot_competition_releases_cleanly_on_outcomes_and_cancellation():
    # 1. Deterministic barrier competition across 8 simultaneous callers -> strictly 1 succeeds.
    guard = AnswerAdmissionGuard(per_minute=10, per_day=10, global_daily_cap=35)
    barrier_reached = 0
    release_all = asyncio.Event()

    async def synchronized_reserve(ip: str) -> object | None:
        nonlocal barrier_reached
        barrier_reached += 1
        if barrier_reached == 8:
            release_all.set()
        await release_all.wait()
        try:
            return await guard.reserve(ip)
        except Exception:
            return None

    tokens = await asyncio.gather(*(synchronized_reserve(f"203.0.113.{i}") for i in range(8)))
    admitted_tokens = [t for t in tokens if t is not None]
    assert len(admitted_tokens) == 1
    assert guard._global_count == 1
    assert len(guard._clients) == 1
    assert guard.has_reservation is True

    # Double release and stale-token release are safe no-ops and do not affect new owners.
    tok1 = admitted_tokens[0]
    guard.release(tok1)
    guard.release(tok1)
    assert guard.has_reservation is False
    tok2 = await guard.reserve("203.0.113.99")
    guard.release(tok1)  # Must NOT release tok2!
    assert guard.has_reservation is True
    guard.release(tok2)
    assert guard.has_reservation is False

    # 2. Provider exception, retrieval exception, and cancellation all release the slot cleanly.
    from app.api.dependencies import get_answer_runtime
    from app.retrieval.models import RetrievalError

    failing_retriever = retriever()
    failing_retriever.search.side_effect = RetrievalError("retrieval boom")

    class FailingGenerator(FakeGenerator):
        async def generate(self, request):
            raise GenerationError("provider boom")

    settings = Settings(
        _env_file=None, answer_rate_limit_per_minute=10, answer_rate_limit_per_day=10
    )
    app = _make_app(settings)
    base_runtime = app.state.answer_runtime

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Provider exception (502) releases reservation.
        app.state.answer_runtime = AnswerRuntime(
            settings, lambda: AnswerService(retriever(), FailingGenerator(), GenerationConfig())
        )
        assert (await client.post("/api/v1/answers", json=_answer_payload())).status_code == 502
        assert app.state.answer_guard.has_reservation is False

        # Retrieval exception (503) releases reservation.
        app.state.answer_runtime = AnswerRuntime(
            settings, lambda: AnswerService(failing_retriever, FakeGenerator(), GenerationConfig())
        )
        assert (await client.post("/api/v1/answers", json=_answer_payload())).status_code == 503
        assert app.state.answer_guard.has_reservation is False

        # Task cancellation before AnswerRuntime starts releases reservation cleanly.
        entered_pause = asyncio.Event()

        async def cancel_before_runtime():
            entered_pause.set()
            await asyncio.Future()

        app.dependency_overrides[get_answer_runtime] = cancel_before_runtime
        cancelled_task = asyncio.create_task(client.post("/api/v1/answers", json=_answer_payload()))
        await entered_pause.wait()
        assert app.state.answer_guard.has_reservation is True
        cancelled_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled_task
        assert app.state.answer_guard.has_reservation is False

        # Subsequent valid request succeeds with no lockout.
        app.dependency_overrides.clear()
        app.state.answer_runtime = base_runtime
        ok = await client.post("/api/v1/answers", json=_answer_payload())
        assert ok.status_code == 200
        assert app.state.answer_guard.has_reservation is False
