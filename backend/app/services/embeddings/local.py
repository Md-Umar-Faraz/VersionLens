"""CPU Transformers embedding adapter. Local cache only; never downloads assets."""

import hashlib
import importlib
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from app.services.embeddings.errors import EmbeddingError, InputTooLong, ModelUnavailable
from app.services.embeddings.models import EmbeddingProfile, Vector, validate_vectors

BASELINE = EmbeddingProfile(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    dimension=384,
    max_tokens=256,
    tokenizer_sha256="be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    # Preserved to match Neon corpus profile_id after >=0.999999 parity verification.
    implementation="st6.2.0-transformers5.22.1-torch2.15.0-tokenizers0.23.3-v1",
)


class SentenceTransformerProvider:
    """One serial-use provider instance per indexing/search worker."""

    def __init__(self, cache_dir: Path, batch_size: int = 16):
        if type(batch_size) is not int or not 1 <= batch_size <= 64:
            raise ValueError("batch_size must be from 1 to 64")
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self._tokenizer: Any = None
        self._model: tuple[Any, Any, Any] | None = None

    @property
    def profile(self) -> EmbeddingProfile:
        return BASELINE

    def _load_tokenizer(self) -> Any:
        if self._tokenizer is None:
            try:
                hub = importlib.import_module("huggingface_hub")
                tokenizers = importlib.import_module("tokenizers")
                filename = hub.hf_hub_download(
                    self.profile.model_name,
                    "tokenizer.json",
                    revision=self.profile.model_revision,
                    cache_dir=str(self.cache_dir),
                    local_files_only=True,
                    token=False,
                )
                if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != (
                    self.profile.tokenizer_sha256
                ):
                    raise ModelUnavailable("Local tokenizer does not match the pinned profile")
                tokenizer = tokenizers.Tokenizer.from_file(filename)
                tokenizer.no_truncation()
                tokenizer.no_padding()
                self._tokenizer = tokenizer
            except ModelUnavailable:
                raise
            except Exception as error:
                raise ModelUnavailable(
                    "Pinned tokenizer is unavailable in the local cache"
                ) from error
        return self._tokenizer

    def token_counts(self, texts: Sequence[str]) -> tuple[int, ...]:
        if not texts:
            return ()
        if any(not isinstance(t, str) or not t.strip() or len(t) > 64_000 for t in texts):
            raise EmbeddingError(
                "Embedding input must be nonempty text of at most 64000 characters"
            )
        try:
            tokenizer = self._load_tokenizer()
            return tuple(len(tokenizer.encode(t, add_special_tokens=True).ids) for t in texts)
        except EmbeddingError:
            raise
        except Exception as error:
            raise EmbeddingError("Tokenization failed") from error

    def _load_model(self) -> tuple[Any, Any, Any]:
        if self._model is None:
            expected = {
                "transformers": "5.22.1",
                "torch": "2.15.0",
                "tokenizers": "0.23.3",
            }
            try:
                if any(version(name).split("+")[0] != pin for name, pin in expected.items()):
                    raise ModelUnavailable("Embedding runtime does not match the pinned profile")
                transformers = importlib.import_module("transformers")
                torch = importlib.import_module("torch")
                torch.set_num_threads(1)
                tokenizer = transformers.AutoTokenizer.from_pretrained(
                    self.profile.model_name,
                    revision=self.profile.model_revision,
                    cache_dir=str(self.cache_dir),
                    local_files_only=True,
                    trust_remote_code=False,
                    token=False,
                    use_fast=True,
                )
                model = transformers.AutoModel.from_pretrained(
                    self.profile.model_name,
                    revision=self.profile.model_revision,
                    cache_dir=str(self.cache_dir),
                    local_files_only=True,
                    trust_remote_code=False,
                    token=False,
                    use_safetensors=True,
                )
                config = getattr(model, "config", None)
                if getattr(config, "hidden_size", None) != self.profile.dimension:
                    raise ModelUnavailable("Local model dimension does not match the profile")
                max_positions = getattr(config, "max_position_embeddings", None)
                if isinstance(max_positions, int) and max_positions < self.profile.max_tokens:
                    raise ModelUnavailable("Local model token limit does not match the profile")
                model = model.to("cpu")
                model.eval()
                self._model = (tokenizer, model, torch)
            except ModelUnavailable:
                raise
            except (PackageNotFoundError, ImportError) as error:
                raise ModelUnavailable(
                    "Install the optional pinned CPU embedding runtime"
                ) from error
            except Exception as error:
                raise ModelUnavailable("Pinned model is unavailable in the local cache") from error
        return self._model

    def embed(self, texts: Sequence[str]) -> tuple[Vector, ...]:
        if not texts:
            return ()
        counts = self.token_counts(texts)
        oversized = [i for i, count in enumerate(counts) if count > self.profile.max_tokens]
        if oversized:
            raise InputTooLong(
                f"Input indexes exceed {self.profile.max_tokens} tokens: {oversized}"
            )
        try:
            tokenizer, model, torch = self._load_model()
            vectors: list[list[float]] = []
            with torch.inference_mode():
                for start in range(0, len(texts), self.batch_size):
                    batch = list(texts[start : start + self.batch_size])
                    encoded = tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=self.profile.max_tokens,
                        return_tensors="pt",
                    )
                    outputs = model(**encoded)
                    last_hidden_state = outputs.last_hidden_state
                    attention_mask = encoded["attention_mask"]
                    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
                    summed = torch.sum(last_hidden_state * mask, dim=1)
                    counts_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
                    pooled = summed / counts_mask
                    normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                    vectors.extend(normalized.cpu().tolist())
            return validate_vectors(vectors, len(texts), self.profile)
        except EmbeddingError:
            raise
        except Exception as error:
            raise EmbeddingError("Local embedding generation failed") from error
