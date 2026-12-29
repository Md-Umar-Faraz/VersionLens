import hashlib
import math
import sys
from contextlib import nullcontext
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


class _FakeTensor:
    def __init__(self, data):
        self.data = data

    def size(self):
        return (len(self.data), len(self.data[0]), len(self.data[0][0]))

    def unsqueeze(self, dim):
        assert dim == -1
        return _FakeTensor([[[v] for v in seq] for seq in self.data])

    def expand(self, shape):
        dim_size = shape[2]
        return _FakeTensor([[[cell[0]] * dim_size for cell in seq] for seq in self.data])

    def float(self):
        return _FakeTensor([[[float(x) for x in tok] for tok in seq] for seq in self.data])

    def __mul__(self, other):
        return _FakeTensor(
            [
                [
                    [a * b for a, b in zip(t1, t2, strict=True)]
                    for t1, t2 in zip(s1, s2, strict=True)
                ]
                for s1, s2 in zip(self.data, other.data, strict=True)
            ]
        )

    def sum(self, dim):
        assert dim == 1
        return _FakeTensor(
            [
                [sum(seq[t][d] for t in range(len(seq))) for d in range(len(seq[0]))]
                for seq in self.data
            ]
        )

    def __truediv__(self, other):
        return _FakeTensor(
            [
                [a / b for a, b in zip(r1, r2, strict=True)]
                for r1, r2 in zip(self.data, other.data, strict=True)
            ]
        )

    def cpu(self):
        return self

    def tolist(self):
        return self.data


def _make_fake_torch():
    def _sum(tensor, dim):
        return tensor.sum(dim)

    def _clamp(tensor, min):
        return _FakeTensor([[max(v, min) for v in row] for row in tensor.data])

    def _normalize(tensor, p, dim):
        assert p == 2 and dim == 1
        rows = []
        for row in tensor.data:
            norm = math.sqrt(sum(v * v for v in row)) or 1.0
            rows.append([v / norm for v in row])
        return _FakeTensor(rows)

    return SimpleNamespace(
        set_num_threads=Mock(),
        inference_mode=Mock(side_effect=lambda: nullcontext()),
        sum=_sum,
        clamp=_clamp,
        nn=SimpleNamespace(functional=SimpleNamespace(normalize=_normalize)),
    )


def test_encode_uses_mean_pooling_l2_norm_and_batches(tmp_path, monkeypatch):
    provider = SentenceTransformerProvider(tmp_path, batch_size=2)
    monkeypatch.setattr(provider, "token_counts", lambda texts: tuple(3 for _ in texts))
    fake_torch = _make_fake_torch()
    dim = BASELINE.dimension
    calls = []

    def fake_tokenizer(batch, **kwargs):
        calls.append((batch, kwargs))
        if len(batch) == 2:
            # First item has 2 active tokens + 1 masked pad token (noise=999 must be ignored).
            return {
                "input_ids": [[1, 2, 0], [1, 2, 3]],
                "attention_mask": _FakeTensor([[1, 1, 0], [1, 1, 1]]),
            }
        return {"input_ids": [[1, 2]], "attention_mask": _FakeTensor([[1, 1]])}

    def fake_model(**encoded):
        t0 = [2.0] + [0.0] * (dim - 1)
        t1 = [0.0, 2.0] + [0.0] * (dim - 2)
        t_pad = [999.0] * dim
        t2 = [3.0] + [0.0] * (dim - 1)
        t3 = [0.0, 4.0] + [0.0] * (dim - 2)
        if len(encoded["input_ids"]) == 2:
            return SimpleNamespace(last_hidden_state=_FakeTensor([[t0, t1, t_pad], [t2, t2, t2]]))
        return SimpleNamespace(last_hidden_state=_FakeTensor([[t3, t3]]))

    monkeypatch.setattr(provider, "_load_model", lambda: (fake_tokenizer, fake_model, fake_torch))
    vectors = provider.embed(["a", "b", "c"])
    assert len(vectors) == 3
    assert [batch for batch, _ in calls] == [["a", "b"], ["c"]]
    assert all(
        kwargs == {"padding": True, "truncation": True, "max_length": 256, "return_tensors": "pt"}
        for _, kwargs in calls
    )
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    assert vectors[0][:2] == pytest.approx((inv_sqrt2, inv_sqrt2))
    assert vectors[1][:2] == pytest.approx((1.0, 0.0))
    assert vectors[2][:2] == pytest.approx((0.0, 1.0))

    failing = Mock(side_effect=RuntimeError("private details"))
    monkeypatch.setattr(provider, "_load_model", lambda: (fake_tokenizer, failing, fake_torch))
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
        "transformers": "5.22.1",
        "torch": "2.15.0",
        "tokenizers": "0.23.3",
    }
    monkeypatch.setattr(local, "version", versions.__getitem__)
    fake_tokenizer = object()
    fake_model = Mock()
    fake_model.config = SimpleNamespace(hidden_size=384, max_position_embeddings=512)
    fake_model.to.return_value = fake_model
    tok_from_pretrained = Mock(return_value=fake_tokenizer)
    mdl_from_pretrained = Mock(return_value=fake_model)
    fake_torch = SimpleNamespace(set_num_threads=Mock())
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=tok_from_pretrained),
            AutoModel=SimpleNamespace(from_pretrained=mdl_from_pretrained),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)

    provider = SentenceTransformerProvider(tmp_path)
    loaded = provider._load_model()
    assert loaded is provider._load_model()
    assert loaded == (fake_tokenizer, fake_model, fake_torch)
    assert "sentence_transformers" not in sys.modules
    fake_torch.set_num_threads.assert_called_once_with(1)
    fake_model.to.assert_called_once_with("cpu")
    fake_model.eval.assert_called_once()
    tok_from_pretrained.assert_called_once()
    mdl_from_pretrained.assert_called_once()
    tok_opts = tok_from_pretrained.call_args.kwargs
    mdl_opts = mdl_from_pretrained.call_args.kwargs
    assert tok_opts["local_files_only"] is True and tok_opts["trust_remote_code"] is False
    assert tok_opts["token"] is False and tok_opts["revision"] == BASELINE.model_revision
    assert tok_opts["use_fast"] is True
    assert mdl_opts["local_files_only"] is True and mdl_opts["trust_remote_code"] is False
    assert mdl_opts["token"] is False and mdl_opts["revision"] == BASELINE.model_revision
    assert mdl_opts["use_safetensors"] is True


def test_model_loading_rejects_dimension_mismatch(tmp_path, monkeypatch):
    from app.services.embeddings import local

    versions = {
        "transformers": "5.22.1",
        "torch": "2.15.0",
        "tokenizers": "0.23.3",
    }
    monkeypatch.setattr(local, "version", versions.__getitem__)
    fake_model = Mock()
    fake_model.config = SimpleNamespace(hidden_size=768, max_position_embeddings=512)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=object())),
            AutoModel=SimpleNamespace(from_pretrained=Mock(return_value=fake_model)),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=Mock()))
    with pytest.raises(ModelUnavailable, match="dimension does not match"):
        SentenceTransformerProvider(tmp_path)._load_model()


def test_model_loading_rejects_max_position_embeddings_below_profile(tmp_path, monkeypatch):
    from app.services.embeddings import local

    versions = {
        "transformers": "5.22.1",
        "torch": "2.15.0",
        "tokenizers": "0.23.3",
    }
    monkeypatch.setattr(local, "version", versions.__getitem__)
    fake_model = Mock()
    fake_model.config = SimpleNamespace(hidden_size=384, max_position_embeddings=128)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=object())),
            AutoModel=SimpleNamespace(from_pretrained=Mock(return_value=fake_model)),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=Mock()))
    with pytest.raises(ModelUnavailable, match="token limit does not match"):
        SentenceTransformerProvider(tmp_path)._load_model()


def test_missing_runtime_has_safe_error(tmp_path, monkeypatch):
    from importlib.metadata import PackageNotFoundError

    monkeypatch.setattr(
        "app.services.embeddings.local.version", Mock(side_effect=PackageNotFoundError)
    )
    with pytest.raises(ModelUnavailable, match="optional pinned CPU"):
        SentenceTransformerProvider(tmp_path)._load_model()
