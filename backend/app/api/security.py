"""API security: optional demo key auth, per-client & global rate limiting, headers, proxy IP."""

import asyncio
import hmac
import ipaddress
import json
import logging
import math
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

from fastapi import HTTPException, Request

from app.api.dependencies import AnswerRuntime
from app.core.config import Settings
from app.services.generation.errors import AnswerBusy

logger = logging.getLogger("versionlens.security")

_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
)
_NO_STORE_HEADER: tuple[bytes, bytes] = (b"cache-control", b"no-store")
_API_CSP_HEADER: tuple[bytes, bytes] = (
    b"content-security-policy",
    b"default-src 'none'; frame-ancestors 'none'",
)
_MAX_TRACKED_CLIENTS = 4096
_ANSWERS_MAX_BODY_BYTES = 128 * 1024
_DEFAULT_MAX_BODY_BYTES = 16 * 1024

ASGIReceive = Callable[[], Awaitable[MutableMapping[str, Any]]]
ASGISend = Callable[[MutableMapping[str, Any]], Awaitable[None]]
ASGIApp = Callable[[MutableMapping[str, Any], ASGIReceive, ASGISend], Awaitable[None]]


_INTERNAL_PROXY_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)


def _parse_ip_obj(raw: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if not raw:
        return None
    candidate = raw.strip()
    if (
        not candidate
        or len(candidate) > 64
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate)
    ):
        return None
    try:
        parsed = ipaddress.ip_address(candidate)
    except ValueError:
        return None
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        return parsed.ipv4_mapped
    return parsed


def _parse_valid_ip(raw: str | None) -> str | None:
    parsed = _parse_ip_obj(raw)
    return str(parsed) if parsed is not None else None


def _is_internal_proxy_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return any(ip in net for net in _INTERNAL_PROXY_NETWORKS)


def resolve_client_ip(request: Request, trust_proxy_headers: bool) -> str:
    """Resolve client IP safely, ignoring proxy headers unless explicitly trusted."""
    peer_ip = _parse_valid_ip(request.client.host if request.client else None) or "unknown"
    if not trust_proxy_headers:
        return peer_ip

    # Edge-set single-value headers (e.g., Cloudflare / Render edge) cannot be
    # forged via comma-concatenation and take precedence over X-Forwarded-For.
    for header_name in ("true-client-ip", "cf-connecting-ip"):
        edge_ip = _parse_valid_ip(request.headers.get(header_name))
        if edge_ip is not None:
            return edge_ip

    # When falling back to X-Forwarded-For, inspect right-to-left so prepended
    # client-spoofed entries on the left cannot forge arbitrary limiter keys.
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        for raw_hop in reversed(forwarded_for.split(",")):
            hop_ip = _parse_ip_obj(raw_hop)
            if hop_ip is None:
                return peer_ip
            if not _is_internal_proxy_ip(hop_ip):
                return str(hop_ip)

    return peer_ip


def _seconds_until_utc_midnight(now_utc: datetime) -> int:
    next_midnight = (now_utc + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    remaining = (next_midnight - now_utc).total_seconds()
    return max(1, math.ceil(remaining))


@dataclass
class _ClientWindow:
    minute_hits: deque[float] = field(default_factory=deque)
    utc_day: date = field(default_factory=lambda: datetime.now(UTC).date())
    day_count: int = 0
    last_seen: float = 0.0


class AnswerAdmissionGuard:
    """In-memory, single-worker sliding-window per-IP limiter and global UTC daily cap.

    Resets on process restart and does not share state across multiple workers.
    """

    def __init__(
        self,
        *,
        rate_limit_enabled: bool = True,
        per_minute: int = 5,
        per_day: int = 20,
        global_daily_cap: int = 35,
        max_clients: int = _MAX_TRACKED_CLIENTS,
        monotonic_fn: Callable[[], float] = time.monotonic,
        utc_now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.rate_limit_enabled = rate_limit_enabled
        self.per_minute = per_minute
        self.per_day = per_day
        self.global_daily_cap = global_daily_cap
        self.max_clients = max_clients
        self._monotonic = monotonic_fn
        self._utc_now = utc_now_fn
        self._lock = asyncio.Lock()
        self._clients: OrderedDict[str, _ClientWindow] = OrderedDict()
        self._global_day: date = self._utc_now().date()
        self._global_count: int = 0
        self._active_token: object | None = None

    @property
    def has_reservation(self) -> bool:
        return self._active_token is not None

    def release(self, token: object | None) -> None:
        """Release a single-flight admission reservation idempotently without awaiting."""
        if token is not None and self._active_token is token:
            self._active_token = None

    def _prune_clients(self, now_mono: float, current_day: date) -> None:
        cutoff = now_mono - 60.0
        stale_keys: list[str] = []
        for key, record in self._clients.items():
            while record.minute_hits and record.minute_hits[0] <= cutoff:
                record.minute_hits.popleft()
            if record.utc_day != current_day:
                record.utc_day = current_day
                record.day_count = 0
            if not record.minute_hits and record.day_count == 0 and record.last_seen <= cutoff:
                stale_keys.append(key)
        for key in stale_keys:
            self._clients.pop(key, None)

        # Prefer evicting entries with expired minute windows before active bursts.
        while len(self._clients) >= self.max_clients:
            victim = next(
                (k for k, r in self._clients.items() if not r.minute_hits),
                None,
            )
            if victim is not None:
                self._clients.pop(victim, None)
            else:
                self._clients.popitem(last=False)

    async def admit(
        self,
        client_ip: str,
        *,
        busy_check: Callable[[], bool] | None = None,
    ) -> None:
        """Check limits and global cap atomically without holding a slot reservation."""
        await self._acquire(client_ip, reserve_slot=False, runtime_busy=busy_check)

    async def reserve(
        self,
        client_ip: str,
        *,
        runtime_busy: Callable[[], bool] | None = None,
    ) -> object:
        """Atomically reserve the single-flight slot and consume client/global quota."""
        token = await self._acquire(client_ip, reserve_slot=True, runtime_busy=runtime_busy)
        assert token is not None
        return token

    async def _acquire(
        self,
        client_ip: str,
        *,
        reserve_slot: bool,
        runtime_busy: Callable[[], bool] | None,
    ) -> object | None:
        """Check busy state, limits, and global cap atomically; commit only if admitted."""
        async with self._lock:
            now_mono = self._monotonic()
            now_utc = self._utc_now()
            current_day = now_utc.date()

            if self._global_day != current_day:
                self._global_day = current_day
                self._global_count = 0

            if self._active_token is not None or (runtime_busy is not None and runtime_busy()):
                raise HTTPException(
                    status_code=503,
                    detail={
                        "code": "generation_unavailable",
                        "message": str(
                            AnswerBusy("An answer request is already active; retry later")
                        ),
                    },
                )

            record: _ClientWindow | None = None
            if self.rate_limit_enabled:
                cutoff = now_mono - 60.0
                record = self._clients.get(client_ip)
                if record is None:
                    self._prune_clients(now_mono, current_day)
                    record = _ClientWindow(utc_day=current_day, last_seen=now_mono)
                else:
                    self._clients.move_to_end(client_ip)
                    while record.minute_hits and record.minute_hits[0] <= cutoff:
                        record.minute_hits.popleft()
                    if record.utc_day != current_day:
                        record.utc_day = current_day
                        record.day_count = 0

                if record.day_count >= self.per_day:
                    retry_after = _seconds_until_utc_midnight(now_utc)
                    raise HTTPException(
                        status_code=429,
                        headers={"Retry-After": str(retry_after)},
                        detail={
                            "code": "rate_limit_exceeded",
                            "message": "Daily request limit reached for this client",
                        },
                    )
                if len(record.minute_hits) >= self.per_minute:
                    retry_after = max(1, math.ceil(60.0 - (now_mono - record.minute_hits[0])))
                    raise HTTPException(
                        status_code=429,
                        headers={"Retry-After": str(retry_after)},
                        detail={
                            "code": "rate_limit_exceeded",
                            "message": "Too many requests from this client; retry shortly",
                        },
                    )

            if self._global_count >= self.global_daily_cap:
                retry_after = _seconds_until_utc_midnight(now_utc)
                raise HTTPException(
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                    detail={
                        "code": "global_quota_exceeded",
                        "message": "Daily answer quota reached; retry after UTC midnight",
                    },
                )

            # All checks passed: reserve slot and commit quota atomically.
            token: object | None = None
            if reserve_slot:
                token = object()
                self._active_token = token
            if record is not None:
                record.minute_hits.append(now_mono)
                record.day_count += 1
                record.last_seen = now_mono
                self._clients[client_ip] = record
            self._global_count += 1
            return token


def verify_api_key(request: Request, settings: Settings) -> None:
    """Validate X-API-Key with constant-time comparison when VERSIONLENS_API_KEY is configured."""
    configured = settings.api_key
    if configured is None:
        return
    expected = configured.get_secret_value()
    provided = request.headers.get("x-api-key")
    if provided is None or not hmac.compare_digest(
        provided.encode("utf-8", "surrogateescape"),
        expected.encode("utf-8", "surrogateescape"),
    ):
        raise HTTPException(
            status_code=401,
            detail={
                "code": "unauthorized",
                "message": "Valid X-API-Key header is required",
            },
        )


async def require_answer_access(request: Request) -> AsyncIterator[None]:
    """Reserve single-flight slot and enforce auth, rate limits, and global cap before RAG."""
    settings: Settings = request.app.state.catalog_settings
    verify_api_key(request, settings)
    guard: AnswerAdmissionGuard = request.app.state.answer_guard
    runtime: AnswerRuntime = request.app.state.answer_runtime
    client_ip = resolve_client_ip(request, settings.trust_proxy_headers)
    token = await guard.reserve(client_ip, runtime_busy=lambda: runtime.active is not None)
    try:
        yield
    finally:
        guard.release(token)


class SecurityHeadersMiddleware:
    """Apply baseline security headers to all responses, including unhandled 500 errors."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        method = str(scope.get("method", "GET")).upper()
        is_api = path.startswith("/api/") or path == "/api"
        max_body_bytes = (
            _ANSWERS_MAX_BODY_BYTES
            if method == "POST" and path.rstrip("/") == "/api/v1/answers"
            else _DEFAULT_MAX_BODY_BYTES
        )
        response_started = False

        def _append_headers(headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
            existing = {name.lower() for name, _ in headers}
            for name, value in _SECURITY_HEADERS:
                if name not in existing:
                    headers.append((name, value))
            if is_api:
                if _NO_STORE_HEADER[0] not in existing:
                    headers.append(_NO_STORE_HEADER)
                if _API_CSP_HEADER[0] not in existing:
                    headers.append(_API_CSP_HEADER)
            return headers

        async def _send_json_error(status: int, code: str, message: str) -> None:
            body = json.dumps({"detail": {"code": code, "message": message}}).encode("utf-8")
            headers = _append_headers(
                [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ]
            )
            await send({"type": "http.response.start", "status": status, "headers": headers})
            await send({"type": "http.response.body", "body": body})

        raw_req_headers = scope.get("headers", [])
        content_lengths: list[int] = []
        has_transfer_encoding = False
        for raw_name, raw_value in raw_req_headers:
            header_name = bytes(raw_name).lower()
            if header_name == b"content-length":
                text_val = bytes(raw_value).decode("latin-1").strip()
                if not text_val or not text_val.isascii() or not text_val.isdecimal():
                    await _send_json_error(
                        400, "invalid_content_length", "Invalid Content-Length header"
                    )
                    return
                content_lengths.append(int(text_val))
            elif header_name == b"transfer-encoding":
                has_transfer_encoding = True

        if len(set(content_lengths)) > 1:
            await _send_json_error(
                400, "invalid_content_length", "Conflicting Content-Length headers"
            )
            return
        if content_lengths and content_lengths[0] > max_body_bytes:
            await _send_json_error(
                413,
                "payload_too_large",
                "Request body exceeds maximum allowed size",
            )
            return

        effective_receive = receive
        may_have_body = (
            method not in {"GET", "HEAD", "OPTIONS"}
            or bool(content_lengths and content_lengths[0] > 0)
            or has_transfer_encoding
        )
        if may_have_body:
            buffered: list[MutableMapping[str, Any]] = []
            total_bytes = 0
            while True:
                message = await receive()
                buffered.append(message)
                msg_type = message.get("type")
                if msg_type == "http.disconnect":
                    break
                if msg_type == "http.request":
                    chunk = message.get("body", b"")
                    total_bytes += len(chunk)
                    if total_bytes > max_body_bytes:
                        buffered.clear()
                        await _send_json_error(
                            413,
                            "payload_too_large",
                            "Request body exceeds maximum allowed size",
                        )
                        return
                    if not message.get("more_body", False):
                        break

            async def _replay_receive() -> MutableMapping[str, Any]:
                if buffered:
                    return buffered.pop(0)
                return await receive()

            effective_receive = _replay_receive

        async def send_with_headers(message: MutableMapping[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
                raw_headers = list(message.get("headers", []))
                message["headers"] = _append_headers(raw_headers)
            await send(message)

        try:
            await self.app(scope, effective_receive, send_with_headers)
        except Exception as exc:
            logger.error("Unhandled HTTP error: %s", type(exc).__name__)
            if response_started:
                raise
            await _send_json_error(500, "internal_error", "Internal server error")
