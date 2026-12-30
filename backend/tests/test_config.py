import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv("VERSIONLENS_ENVIRONMENT", "test")
    monkeypatch.setenv("VERSIONLENS_CORS_ORIGINS", '["https://docs.example"]')
    settings = Settings(_env_file=None)
    assert settings.environment == "test"
    assert settings.cors_origins == ["https://docs.example"]


def test_unknown_environment_is_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="prodution")


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "ftp://example.com",
        "http://localhost:5173/path",
        "https://user:pass@example.com",
        "http://localhost:99999",
        " https://example.com",
        "https://exam\nple.com",
        "https://example.com\t",
        "https://example.com\x00",
        "https://example.com?",
        "https://example.com#",
        "https://example.com\\other",
    ],
)
def test_invalid_cors_origins_fail_fast(origin):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, cors_origins=[origin])


def test_valid_cors_origins_are_preserved():
    origins = ["http://localhost:5173", "https://docs.example", "http://[::1]:5173"]
    assert Settings(_env_file=None, cors_origins=origins).cors_origins == origins


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:11434",
        "http://localhost:11434",
        "http://127.1:11434",
        "http://127.0.0.1:11434/",
        "http://127.0.0.1:11434?",
        "http://127.0.0.1:11434#",
        "http://user:password@127.0.0.1:11434",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65536",
        "http://127.0.0.1",
        " http://127.0.0.1:11434",
        "http://127.0.0.1:11434\n",
        "http://[::ffff:127.0.0.1]:11434",
    ],
)
def test_ollama_requires_numeric_loopback_origin(url):
    from app.services.generation.models import GenerationConfig

    with pytest.raises(ValidationError):
        GenerationConfig(base_url=url)


@pytest.mark.parametrize("model", ["qwen3", "qwen3:4b-cloud", "../qwen:4b", "other/model:1"])
def test_ollama_requires_explicit_local_model_tag(model):
    from app.services.generation.models import GenerationConfig

    with pytest.raises(ValidationError):
        GenerationConfig(model=model)


def test_generation_settings_from_environment(monkeypatch):
    defaults = Settings(_env_file=None).generation
    assert (defaults.keep_alive, defaults.validation_retries, defaults.premise_guard) == (
        120,
        1,
        True,
    )
    monkeypatch.setenv("VERSIONLENS_GENERATION__TIMEOUT_SECONDS", "90")
    monkeypatch.setenv("VERSIONLENS_GENERATION__CONTEXT_TOKENS", "4096")
    monkeypatch.setenv("VERSIONLENS_GENERATION__BASE_URL", "http://[::1]:11434")
    monkeypatch.setenv("VERSIONLENS_GENERATION__VALIDATION_RETRIES", "2")
    monkeypatch.setenv("VERSIONLENS_GENERATION__PREMISE_GUARD", "false")
    settings = Settings(_env_file=None)
    assert settings.generation.timeout_seconds == 90
    assert settings.generation.base_url == "http://[::1]:11434"
    assert settings.generation.validation_retries == 2
    assert settings.generation.premise_guard is False


def test_openrouter_and_production_enforce_single_attempt_and_50s_timeout(monkeypatch):
    monkeypatch.setenv("VERSIONLENS_GENERATION__PROVIDER", "openrouter")
    openrouter_settings = Settings(_env_file=None)
    assert openrouter_settings.generation.validation_retries == 0
    assert openrouter_settings.generation.timeout_seconds == 50

    monkeypatch.setenv("VERSIONLENS_ENVIRONMENT", "production")
    monkeypatch.setenv("VERSIONLENS_GENERATION__VALIDATION_RETRIES", "2")
    monkeypatch.setenv("VERSIONLENS_GENERATION__TIMEOUT_SECONDS", "120")
    prod_settings = Settings(_env_file=None)
    assert prod_settings.generation.validation_retries == 0
    assert prod_settings.generation.timeout_seconds == 50

    monkeypatch.setenv("VERSIONLENS_GENERATION__TIMEOUT_SECONDS", "30")
    prod_shorter = Settings(_env_file=None)
    assert prod_shorter.generation.validation_retries == 0
    assert prod_shorter.generation.timeout_seconds == 30

    monkeypatch.setenv("VERSIONLENS_ENVIRONMENT", "local")
    monkeypatch.setenv("VERSIONLENS_GENERATION__PROVIDER", "ollama")
    monkeypatch.setenv("VERSIONLENS_GENERATION__TIMEOUT_SECONDS", "90")
    local_ollama = Settings(_env_file=None)
    assert local_ollama.generation.validation_retries == 2
    assert local_ollama.generation.timeout_seconds == 90


@pytest.mark.parametrize(
    "options",
    [
        {"context_tokens": True},
        {"timeout_seconds": 0},
        {"output_tokens": 2049},
        {"context_tokens": 2048, "output_tokens": 2048},
        {"template_reserve": 0},
    ],
)
def test_generation_invalid_limits(options):
    from app.services.generation.models import GenerationConfig

    with pytest.raises(ValidationError):
        GenerationConfig(**options)


def test_openrouter_default_context_tokens_is_8192_and_ollama_remains_4096(monkeypatch):
    from app.core.config import Settings
    from app.services.generation.models import GenerationConfig

    ollama_cfg = GenerationConfig()
    assert ollama_cfg.provider == "ollama"
    assert ollama_cfg.context_tokens == 4096
    assert ollama_cfg.input_budget == 2816

    openrouter_cfg = GenerationConfig(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        model="openrouter/free",
    )
    assert openrouter_cfg.context_tokens == 8192
    assert openrouter_cfg.input_budget == 6912
    assert openrouter_cfg.output_tokens == 768
    assert openrouter_cfg.template_reserve == 512

    monkeypatch.setenv("VERSIONLENS_GENERATION__PROVIDER", "openrouter")
    default_env_settings = Settings(_env_file=None)
    assert default_env_settings.generation.context_tokens == 8192
    assert default_env_settings.generation.input_budget == 6912

    monkeypatch.setenv("VERSIONLENS_GENERATION__PROVIDER", "openrouter")
    monkeypatch.setenv("VERSIONLENS_GENERATION__CONTEXT_TOKENS", "4096")
    override_settings = Settings(_env_file=None)
    assert override_settings.generation.provider == "openrouter"
    assert override_settings.generation.context_tokens == 4096
    assert override_settings.generation.input_budget == 2816

    monkeypatch.delenv("VERSIONLENS_GENERATION__CONTEXT_TOKENS", raising=False)
    prod_settings = Settings(
        _env_file=None,
        environment="production",
        database_url="postgresql+psycopg://versionlens_app:pw@db.example:5432/versionlens",
        cors_origins=["https://web.example.com"],
        openrouter_api_key="sk-or-test-key",
        generation={
            "provider": "openrouter",
            "timeout_seconds": 99,
            "validation_retries": 2,
        },
    )
    assert prod_settings.generation.context_tokens == 8192
    assert prod_settings.generation.input_budget == 6912
    assert prod_settings.generation.output_tokens == 768
    assert prod_settings.generation.timeout_seconds == 50
    assert prod_settings.generation.validation_retries == 0
