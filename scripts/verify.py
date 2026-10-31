r"""Run project checks without starting services or downloading models.

Usage from the repository root: .venv/Scripts/python.exe scripts/verify.py
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(arguments: list[str], directory: Path, env: dict[str, str] | None = None) -> None:
    print(f"\n> {' '.join(arguments)}", flush=True)
    subprocess.run(arguments, cwd=directory, env=env, check=True)


def main() -> int:
    if sys.prefix == sys.base_prefix:
        print(
            "Run this script with the project's virtual-environment Python.",
            file=sys.stderr,
        )
        return 1

    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if npm is None:
        print("npm is not available on PATH.", file=sys.stderr)
        return 1

    run([sys.executable, "-m", "pip", "check"], ROOT)
    run([sys.executable, "-m", "ruff", "check", "backend", "scripts"], ROOT)
    run([sys.executable, "-m", "ruff", "format", "--check", "backend", "scripts"], ROOT)
    run([sys.executable, "-m", "mypy", "--config-file", "backend/pyproject.toml"], ROOT)
    # Verification does not need pytest's optional cache, which can have different
    # ownership when checks alternate between sandboxed and regular terminals.
    cache_root = ROOT / ".cache"
    cache_root.mkdir(exist_ok=True)
    # A fresh workspace-owned temp directory avoids cross-user ownership clashes
    # when checks alternate between sandboxed and ordinary Windows terminals.
    with tempfile.TemporaryDirectory(prefix="pytest-", dir=cache_root) as temporary:
        run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "-W",
                "error",
                "--basetemp",
                temporary,
            ],
            ROOT / "backend",
        )
    run([npm, "run", "build"], ROOT / "frontend")

    docker = shutil.which("docker")
    if docker is None and os.name == "nt":
        for candidate in (
            Path(os.environ.get("LOCALAPPDATA", ""))
            / "Programs/DockerDesktop/resources/bin/docker.exe",
            Path(os.environ.get("ProgramFiles", "C:/Program Files"))
            / "Docker/Docker/resources/bin/docker.exe",
        ):
            if candidate.is_file():
                docker = str(candidate)
                break
    if docker is None:
        print("Docker CLI unavailable: Compose validation could not run.", file=sys.stderr)
        return 1

    # This value is used only for syntax validation, never to start a database.
    # --quiet avoids printing interpolated secrets from an existing .env file.
    compose_env = dict(os.environ, POSTGRES_PASSWORD="validation-only-not-a-real-password")
    run([docker, "compose", "config", "--quiet"], ROOT, compose_env)
    print("\nProject checks passed. No database or model service was started.")
    if not os.environ.get("VERSIONLENS_TEST_DATABASE_URL"):
        print("Real PostgreSQL integration tests were skipped: no dedicated test URL configured.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
    except OSError as error:
        print(f"Unable to run a verification tool: {error}", file=sys.stderr)
        print(
            "Check executable permissions and PATH, then rerun verification.",
            file=sys.stderr,
        )
        raise SystemExit(1) from error
