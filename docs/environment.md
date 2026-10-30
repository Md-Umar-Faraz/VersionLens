# Environment inspection

Inspected on **2026-10-30**, using the user's Asia/Calcutta calendar date.
This is a point-in-time record, not a guarantee about future installations.

| Component | Observed result |
| --- | --- |
| Workspace | Empty apart from `.git`; branch `main`; no existing changes |
| Python | 3.13.14, `C:\Program Files\Python313\python.exe` |
| Python launcher | Only Python 3.13 listed |
| Node.js | 26.13.0 |
| npm | 11.20.0 via `npm.cmd` |
| Git | 2.55.0.windows.4 |
| Docker CLI / Engine | 29.9.2; Engine responded to `docker info` |
| Docker Compose | 5.6.1 |
| WSL | Default version 2; `docker-desktop` distribution |
| Ollama | 0.40.13; service running; `ollama list` empty |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6,141 MiB VRAM |
| NVIDIA driver | 621.01; `nvidia-smi` advertises CUDA compatibility 13.5 |
| GPU use at inspection | 0 MiB used; no reported GPU processes |

CPU and system RAM were supplied by the user (i7-13650HX, 16 GB); they were not
independently re-measured. GPU availability does not establish model throughput,
usable context size, PyTorch GPU operation, or CUDA toolkit installation.

## Local caveats

- PowerShell's current policy blocks `npm.ps1`. `npm.cmd` works. No policy changes
  or global tool updates were made.
- Docker/Ollama executables are not on this session's PATH, although installed and
  running. Checked their real per-user executable locations directly:
  `%LOCALAPPDATA%\Programs\DockerDesktop\resources\bin\docker.exe` and
  `%LOCALAPPDATA%\Programs\Ollama\ollama.exe`.
- Sandbox restrictions initially denied per-user executable and WSL access.
  Approved read-only checks outside the sandbox confirmed Docker, Compose, WSL 2,
  and Ollama. WSL reported WSL 1 unavailable; this does not block the observed WSL 2 setup.
- Registry access was also sandbox-restricted. Dependency queries/installations
  required network approval. No existing development software was reinstalled.
- A project `.venv` isolates backend dependencies from global Python. Frontend
  dependencies are under `frontend/node_modules`.

No missing software prerequisite was found for this milestone. Model files are
absent by design. Model compatibility and actual pgvector initialization remain
future checks; neither a model nor a database container was started here.

## Compatibility and selected versions

Python dependency resolution was performed with `--only-binary=:all:` on Python
3.13.14 before installation. In particular, the resolver found the Windows CPython
3.13 wheel for Pydantic Core; no native source build is needed for this foundation.
Exact direct/transitive versions are recorded in `backend/requirements-dev.lock`.

| Direct dependency | Selected version |
| --- | --- |
| FastAPI | 0.162.0 |
| Uvicorn | 0.54.0 |
| Pydantic Settings | 2.16.2 |
| Pytest | 9.2.0 |
| HTTPX | 0.28.1 |
| Ruff | 0.17.3 |
| React / React DOM | 19.3.1 |
| TypeScript | 7.0.2 |
| Vite | 8.3.5 |
| Vite React plugin | 6.1.2 |
| Tailwind CSS / Vite plugin | 4.3.3 |

Vite and its React plugin declare Node `^20.19.0 || >=22.12.0`; the installed Node
26.13.0 satisfies that requirement. Versions were queried from npm metadata,
then installed locally with lifecycle scripts disabled. The initial npm audit
reported zero vulnerabilities; that is a point-in-time advisory check.

Sentence Transformers currently declares Python 3.13 support. Its future complete
PyTorch/Transformers dependency set and GPU runtime still require verification;
no AI package versions have been selected or installed. For this 6 GB GPU, the
Qwen3 4B Q4_K_M artifact (~2.5 GB) is a candidate, not a validated runtime fit.
Context/KV cache, generation buffers, other processes and system RAM matter.

Official references consulted:

- [FastAPI Python requirements](https://pypi.org/project/fastapi/)
- [Vite Node requirements](https://vite.dev/guide/)
- [Tailwind Vite integration](https://tailwindcss.com/docs/installation/using-vite)
- [Sentence Transformers requirements](https://pypi.org/project/sentence-transformers/)
- [PyTorch distributions](https://pypi.org/project/torch/)
- [Ollama Qwen3 4B](https://ollama.com/library/qwen3:4b)
- [pgvector installation and Docker images](https://github.com/pgvector/pgvector)

## Foundation verification results

- Python dependency consistency: passed (`pip check`).
- Ruff lint and formatting: passed.
- Pytest: **12 passed**, including a separate run with warnings treated as errors.
- TypeScript strict checking and Vite production build: passed.
- Compose syntax/interpolation validation: passed, without pulling or starting an image.
- Live HTTP smoke check: frontend HTML served, API returned the expected contract,
  and the same response passed through Vite's `/api` proxy. Temporary API/Vite
  processes were stopped after the check.
- Git ignore rules: verified for secrets, the virtual environment, node_modules,
  build output and temporary inspection artifacts.

Switching between sandboxed and ordinary verification initially caused an optional
Pytest cache write warning. The verification script now disables that optional
cache; no filesystem permission changes are needed.

Limits: no browser visual review, Linux CI execution, database initialization,
database connection test, GPU inference, embedding evaluation or RAG evaluation
was performed. These are separate future milestones. GitHub Actions is configured
locally, but nothing has been pushed or committed.
