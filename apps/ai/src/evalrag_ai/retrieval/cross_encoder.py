"""Optional lazy-loaded cross-encoder reranking provider."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence

from evalrag_ai.retrieval.rerank import RerankError, validate_scores

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _load_sentence_transformers(
    model_id: str,
    *,
    max_length: int,
    device: str,
    local_files_only: bool,
    revision: str | None = None,
):
    try:
        from sentence_transformers import CrossEncoder

    except ImportError:
        raise RerankError(
            'Install the optional dependency: pip install -e ".[rerank]".'
        ) from None

    except Exception as exc:
        raise RerankError(
            f"Cross-encoder dependency import failed "
            f"({type(exc).__name__})."
        ) from None

    options = {
        "max_length": max_length,
        "device": device,
        "local_files_only": local_files_only,
        "trust_remote_code": False,
    }

    if revision is not None:
        options["revision"] = revision

    try:
        return CrossEncoder(model_id, **options)

    except Exception as exc:
        hint = (
            "offline mode is on; check the local model cache"
            if local_files_only
            else "check the model configuration and network access"
        )

        raise RerankError(
            f"Could not load reranker model {model_id!r}: "
            f"{hint} ({type(exc).__name__})."
        ) from None


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        *,
        local_files_only: bool = False,
        batch_size: int = 16,
        max_length: int = 512,
        device: str = "cpu",
        revision: str | None = None,
        loader: Callable[..., object] = _load_sentence_transformers,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise RerankError("model_id must be non-empty text.")

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or not 1 <= batch_size <= 200
        ):
            raise RerankError(
                "batch_size must be an integer between 1 and 200."
            )

        if (
            isinstance(max_length, bool)
            or not isinstance(max_length, int)
            or not 8 <= max_length <= 512
        ):
            raise RerankError(
                "max_length must be an integer between 8 and 512."
            )

        if not isinstance(local_files_only, bool):
            raise RerankError("local_files_only must be a boolean.")

        if not isinstance(device, str) or not device.strip():
            raise RerankError("device must be non-empty text.")

        if revision is not None and (
            not isinstance(revision, str) or not revision.strip()
        ):
            raise RerankError("revision must be non-empty text.")

        self.model_id = model_id
        self._batch_size = batch_size
        self._loader = loader

        self._options = {
            "max_length": max_length,
            "device": device,
            "local_files_only": local_files_only,
            "revision": revision,
        }

        self._model = None
        self._load_lock = threading.Lock()
        self._predict_lock = threading.Lock()

    def prepare(self) -> float:
        """Load the model once and return initialization time in ms."""
        with self._load_lock:
            if self._model is not None:
                return 0.0

            start = time.perf_counter()

            try:
                model = self._loader(
                    self.model_id,
                    **self._options,
                )

                if not callable(getattr(model, "predict", None)):
                    raise RerankError(
                        "Loaded cross-encoder has no prediction method."
                    )

            except RerankError:
                raise

            except Exception as exc:
                raise RerankError(
                    f"Reranker initialization failed "
                    f"({type(exc).__name__})."
                ) from None

            self._model = model

            return (time.perf_counter() - start) * 1000

    def score(
        self,
        query: str,
        passages: Sequence[str],
    ) -> list[float]:
        if not passages:
            return []

        self.prepare()

        try:
            with self._predict_lock:
                raw = self._model.predict(
                    [(query, passage) for passage in passages],
                    batch_size=self._batch_size,
                    show_progress_bar=False,
                )

            if hasattr(raw, "tolist"):
                raw = raw.tolist()

            return validate_scores(raw, len(passages))

        except RerankError:
            raise

        except Exception as exc:
            raise RerankError(
                f"Cross-encoder scoring failed ({type(exc).__name__})."
            ) from None
