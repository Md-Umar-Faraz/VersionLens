"""Explicit host policy and validation at the DNS-to-socket boundary."""

import ipaddress
import re
import socket
from urllib.parse import urlsplit, urlunsplit

from aiohttp.resolver import ThreadedResolver
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.ingestion.errors import InvalidURL, UnsafeAddress

HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")
TRANSLATION_NETWORKS = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("64:ff9b:1::/48"),
)


def public_address(value: str) -> None:
    """Reject special-use destinations, including mixed public/private DNS answers."""
    try:
        address = ipaddress.ip_address(value)
    except ValueError as error:
        raise UnsafeAddress("DNS returned a non-IP destination") from error
    if (
        not address.is_global
        or address.is_multicast
        or address.is_reserved
        or "%" in value
        or (
            isinstance(address, ipaddress.IPv6Address)
            and (
                address.is_site_local
                or address.ipv4_mapped
                or address.sixtofour
                or address.teredo
                or any(address in network for network in TRANSLATION_NETWORKS)
            )
        )
    ):
        raise UnsafeAddress("Only public unicast destinations are allowed")


def normalize_host(value: str) -> str:
    host = value.lower()
    if not host or len(host) > 253 or not host.isascii() or host.endswith("."):
        raise InvalidURL("An ASCII hostname without a trailing dot is required")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if not all(HOST_LABEL.fullmatch(label) for label in host.split(".")):
            raise InvalidURL("Invalid hostname") from None
    else:
        public_address(host)
    return host


class FetchPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed_hosts: frozenset[str] = Field(min_length=1)
    total_timeout: float = Field(default=30, gt=0, le=120, allow_inf_nan=False)
    connect_timeout: float = Field(default=5, gt=0, le=30, allow_inf_nan=False)
    read_timeout: float = Field(default=10, gt=0, le=60, allow_inf_nan=False)
    max_bytes: int = Field(default=2 * 1024 * 1024, gt=0, le=16 * 1024 * 1024)
    max_redirects: int = Field(default=3, ge=0, le=5)

    @field_validator("allowed_hosts")
    @classmethod
    def normalize_hosts(cls, hosts: frozenset[str]) -> frozenset[str]:
        return frozenset(normalize_host(host) for host in hosts)


def validate_url(value: str, policy: FetchPolicy) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 8192
        or not value.isascii()
        or any(
            character.isspace() or ord(character) < 32 or ord(character) == 127
            for character in value
        )
        or "\\" in value
    ):
        raise InvalidURL("URL must be bounded ASCII HTTP(S) without whitespace or backslashes")
    try:
        parts = urlsplit(value)
        if (
            parts.scheme not in {"http", "https"}
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
            or parts.port not in {None, 80 if parts.scheme == "http" else 443}
            or parts.netloc.endswith(":")
        ):
            raise InvalidURL("Only HTTP(S), standard ports, and credential-free URLs are allowed")
        host = normalize_host(parts.hostname)
        if host not in policy.allowed_hosts:
            raise InvalidURL("Destination hostname is not allowlisted")
    except ValueError as error:
        raise InvalidURL("Invalid URL authority") from error
    authority = f"[{host}]" if ":" in host else host
    # Fragments are not sent to servers; store the canonical document URL instead.
    return urlunsplit((parts.scheme, authority, parts.path or "/", parts.query, ""))


class PublicResolver(ThreadedResolver):
    """Validate the exact numeric results the connector will use, not a preflight lookup."""

    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_INET):
        results = await super().resolve(host, port, family)
        if not results:
            raise UnsafeAddress("DNS returned no public destinations")
        for result in results:
            public_address(result["host"])
        return results
