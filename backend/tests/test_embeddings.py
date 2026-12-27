import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from embedding_support import PROFILE
from pydantic import ValidationError

from app.services.embeddings.errors import (
    EmbeddingError,
    InputTooLong,
    InvalidEmbedding,
    ModelUnavailable,
)
from app.services.embeddings.local import BASELINE, SentenceTransformerProvider
from app.services.embeddings.models import EmbeddingProfile, validate_vectors


@pytest.mark.parametrize(
    "changes",
    [
        {"dimension": 0},
        {"dimension": True},
        {"dimension": 2001},
        {"max_tokens": 2},
        {"model_revision": "main"},
        {"normalized": False},
        {"tokenizer_sha256": "bad"},
    ],
)
def test_profile_validation(changes):
    with pytest.raises(ValidationError):
        EmbeddingProfile(**(PROFILE.model_dump() | changes))


@pytest.mark.parametrize(
    "field,value",
    [
        ("dimension", 4),
        ("model_revision", "c" * 40),
        ("implementation", "v2"),
        ("tokenizer_sha256", "d" * 64),
        ("max_tokens", 128),
        ("model_name", "another"),
    ],
)
def test_profile_identity_includes_embedding_semantics(field, value):
    other = EmbeddingProfile(**(PROFILE.model_dump() | {field: value}))
    assert PROFILE.profile_id != other.profile_id


@pytest.mark.parametrize(
    "vectors,count",
    [
        ([], 1),
        ([(1.0, 0.0)], 1),
        ([(1.0, 0.0, 0.0), (1.0, 0.0, 0.0)], 1),
        ([(float("nan"), 0.0, 0.0)], 1),
        ([(float("inf"), 0.0, 0.0)], 1),
        ([(0.0, 0.0, 0.0)], 1),
        ([(2.0, 0.0, 0.0)], 1),
        ([(True, 0.0, 0.0)], 1),
        ([("1", 0.0, 0.0)], 1),
    ],
)
def test_invalid_vectors_fail(vectors, count):
    with pytest.raises(InvalidEmbedding):
        validate_vectors(vectors, count, PROFILE)


def test_valid_vectors_and_empty_output():
    assert validate_vectors([(1.0, 0.0, 0.0)], 1, PROFILE) == ((1.0, 0.0, 0.0),)
    assert validate_vectors([], 0, PROFILE) == ()


def test_local_provider_construction_and_empty_input_never_load(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "app.services.embeddings.local.importlib.import_module", Mock(side_effect=AssertionError)
    )
    provider = SentenceTransformerProvider(tmp_path)
    assert provider.profile == BASELINE
    assert provider.embed([]) == provider.token_counts([]) == ()


def test_oversized_input_is_rejected_before_loading_weights(tmp_path, monkeypatch):
    provider = SentenceTransformerProvider(tmp_path)
    monkeypatch.setattr(provider, "token_counts", lambda texts: (257,))
    load = Mock(side_effect=AssertionError)
    monkeypatch.setattr(provider, "_load_model", load)
    with pytest.raises(InputTooLong):
        provider.embed(["long"])
    load.assert_not_called()


def test_encode_uses_normalized_cpu_profile_and_checks_output(tmp_path, monkeypatch):
    provider = SentenceTransformerProvider(tmp_path, batch_size=2)
    monkeypatch.setattr(provider, "token_counts", lambda texts: (256,))
    row = [1.0] + [0.0] * 383
    model = Mock()
    model.encode.return_value.tolist.return_value = [row]
    monkeypatch.setattr(provider, "_load_model", lambda: model)
    assert provider.embed(["text"]) == (tuple(row),)
    assert model.encode.call_args.kwargs == dict(
        batch_size=2,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        prompt="",
    )
    model.encode.side_effect = RuntimeError("private details")
    with pytest.raises(EmbeddingError, match="Local embedding generation failed"):
        provider.embed(["text"])


def test_tokenizer_loading_is_local_only_and_hash_checked(tmp_path, monkeypatch):
    provider = SentenceTransformerProvider(tmp_path)
    filename = tmp_path / "tokenizer.json"
    filename.write_text("unexpected", encoding="utf-8")
    download = Mock(return_value=str(filename))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    with pytest.raises(ModelUnavailable, match="pinned profile"):
        provider.token_counts(["text"])
    assert download.call_args.kwargs["local_files_only"] is True
    assert download.call_args.kwargs["token"] is False
    assert download.call_args.kwargs["revision"] == BASELINE.model_revision


def test_tokenizer_counts_disable_padding_and_truncation(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    from app.services.embeddings import local

    tokenizer = Tokenizer(
        models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "word": 3}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    tokenizer.enable_truncation(8)
    tokenizer.enable_padding(length=8)
    file = tmp_path / "tokenizer.json"
    tokenizer.save(str(file))
    monkeypatch.setattr(
        local,
        "BASELINE",
        EmbeddingProfile(
            **(
                BASELINE.model_dump()
                | {
                    "tokenizer_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                }
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=lambda *a, **k: str(file))
    )
    provider = SentenceTransformerProvider(tmp_path)
    assert provider.token_counts(["word", "word " * 255]) == (3, 257)
    with pytest.raises(InputTooLong):
        provider.embed(["word " * 255])


def test_model_loading_uses_pinned_local_verified_safetensors_cpu(tmp_path, monkeypatch):
    from app.services.embeddings import local

    versions = {
        "sentence-transformers": "6.2.0",
        "transformers": "5.22.1",
        "torch": "2.15.0",
        "tokenizers": "0.23.3",
    }
    monkeypatch.setattr(local, "version", versions.__getitem__)
    model = Mock(max_seq_length=256)
    model.get_embedding_dimension.return_value = 384
    constructor = Mock(return_value=model)
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=constructor)
    )
    provider = SentenceTransformerProvider(tmp_path)
    assert provider._load_model() is provider._load_model()
    model.get_embedding_dimension.assert_called_once()
    model.get_sentence_embedding_dimension.assert_not_called()
    constructor.assert_called_once()
    options = constructor.call_args.kwargs
    assert options["device"] == "cpu" and options["trust_remote_code"] is False
    assert options["local_files_only"] is True and options["token"] is False
    assert options["revision"] == BASELINE.model_revision
    assert options["model_kwargs"] == {"use_safetensors": True}


def test_model_loading_rejects_dimension_mismatch_without_deprecated_api(tmp_path, monkeypatch):
    from app.services.embeddings import local

    versions = {
        "sentence-transformers": "6.2.0",
        "transformers": "5.22.1",
        "torch": "2.15.0",
        "tokenizers": "0.23.3",
    }
    monkeypatch.setattr(local, "version", versions.__getitem__)
    model = Mock(max_seq_length=256)
    model.get_embedding_dimension.return_value = 768
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=Mock(return_value=model)),
    )
    with pytest.raises(ModelUnavailable, match="dimension does not match"):
        SentenceTransformerProvider(tmp_path)._load_model()
    model.get_embedding_dimension.assert_called_once()
    model.get_sentence_embedding_dimension.assert_not_called()


def test_missing_runtime_has_safe_error(tmp_path, monkeypatch):
    from importlib.metadata import PackageNotFoundError

    monkeypatch.setattr(
        "app.services.embeddings.local.version", Mock(side_effect=PackageNotFoundError)
    )
    with pytest.raises(ModelUnavailable, match="optional pinned CPU"):
        SentenceTransformerProvider(tmp_path)._load_model()
