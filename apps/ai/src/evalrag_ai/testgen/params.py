"""Validated generation parameters. Everything bounded; unknown keys are rejected rather than ignored."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from evalrag_ai.testgen.errors import TestgenPayloadError

CASE_TYPES = ("single_hop", "multi_hop", "unanswerable")
DEFAULT_MIX = {"single_hop": 0.5, "multi_hop": 0.3, "unanswerable": 0.2}
MAX_TARGET = 1000
_KNOWN = {
    "workspaceId", "datasetId", "indexConfigId", "requestedBy", "target", "mix", "seed", "maxDocShare", "minPassageChars",
    "maxPassageChars", "oversample", "maxCandidates", "maxLlmCalls", "maxRuntimeSeconds", "repairAttempts", "dedup",
    "retrieval", "neighbors", "promptVersion",
}


def _num(payload: dict[str, Any], key: str, default: Any, lo: float, hi: float, *, integer: bool = False) -> Any:
    v = payload.get(key, default)
    ok = isinstance(v, int) if integer else isinstance(v, (int, float))
    if isinstance(v, bool) or not ok or not math.isfinite(v) or not lo <= v <= hi:
        raise TestgenPayloadError(f"Invalid job parameter: {key}.")
    return v


def _uuid(payload: dict[str, Any], key: str, *, required: bool) -> UUID | None:
    if key not in payload:
        if required:
            raise TestgenPayloadError(f"The job payload is missing {key}.")
        return None
    try:
        v = payload[key]
        if not isinstance(v, str):
            raise ValueError
        u = UUID(v)
        if str(u) != v:  # canonical lowercase only
            raise ValueError
        return u
    except ValueError:
        raise TestgenPayloadError(f"Invalid job parameter: {key}.") from None


def split_quotas(target: int, mix: dict[str, float]) -> dict[str, int]:
    """Largest-remainder split: sums exactly to `target`, deterministic."""
    raw = {t: target * mix[t] for t in CASE_TYPES}
    out = {t: math.floor(v) for t, v in raw.items()}
    left = target - sum(out.values())
    for t in sorted(CASE_TYPES, key=lambda t: (-(raw[t] - out[t]), CASE_TYPES.index(t)))[:left]:
        out[t] += 1
    return out


DEFAULT_SEMANTIC_THRESHOLD = 0.90  # UNCALIBRATED starting point; see docs/DAY14.md before trusting it with a real embedding model


@dataclass(frozen=True, slots=True)
class DedupParams:
    semantic_threshold: float | None = DEFAULT_SEMANTIC_THRESHOLD  # cosine similarity; None disables semantic dedup


@dataclass(frozen=True, slots=True)
class RetrievalParams:
    mode: str = "hybrid"
    top_k: int = 8


@dataclass(frozen=True, slots=True)
class TestsetParams:
    __test__ = False
    workspace_id: UUID
    dataset_id: UUID
    index_config_id: UUID
    target: int
    quotas: dict[str, int]
    seed: int
    requested_by: UUID | None = None
    max_doc_share: float = 0.25
    min_passage_chars: int = 300
    max_passage_chars: int = 3000
    oversample: int = 3
    max_candidates: int = 800
    max_llm_calls: int = 2400
    max_runtime_seconds: int = 14400
    repair_attempts: int = 1
    neighbors: int = 5
    prompt_version: str = "v1"
    dedup: DedupParams = field(default_factory=DedupParams)
    retrieval: RetrievalParams = field(default_factory=RetrievalParams)

    @classmethod
    def from_payload(cls, payload: Any, workspace_id: UUID | None) -> "TestsetParams":
        if workspace_id is None or not isinstance(payload, dict):
            raise TestgenPayloadError("The job has no workspace or no payload.")
        unknown = set(payload) - _KNOWN
        if unknown:
            raise TestgenPayloadError("The job payload has unknown fields: " + ", ".join(sorted(map(str, unknown)))[:200])
        claimed = _uuid(payload, "workspaceId", required=False)
        if claimed is not None and claimed != workspace_id:
            raise TestgenPayloadError("The job payload belongs to a different workspace.")
        target = _num(payload, "target", 200, 1, MAX_TARGET, integer=True)
        mix = payload.get("mix", DEFAULT_MIX)
        if not isinstance(mix, dict) or set(mix) != set(CASE_TYPES):
            raise TestgenPayloadError("Invalid job parameter: mix.")
        for v in mix.values():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
                raise TestgenPayloadError("Invalid job parameter: mix.")
        if abs(sum(mix.values()) - 1.0) > 1e-6:
            raise TestgenPayloadError("Invalid job parameter: mix must sum to 1.")
        dataset_id = _uuid(payload, "datasetId", required=True)
        assert dataset_id is not None
        index_config_id = _uuid(payload, "indexConfigId", required=True)
        assert index_config_id is not None
        dd = payload.get("dedup", {})
        rr = payload.get("retrieval", {})
        if not isinstance(dd, dict) or set(dd) - {"semanticThreshold"} or not isinstance(rr, dict) or set(rr) - {"mode", "topK"}:
            raise TestgenPayloadError("Invalid job parameter: dedup or retrieval.")
        thr = DEFAULT_SEMANTIC_THRESHOLD
        if "semanticThreshold" in dd:
            thr = None if dd["semanticThreshold"] is None else _num(dd, "semanticThreshold", None, 0.5, 1.0)
        mode = rr.get("mode", "hybrid")
        if mode not in ("hybrid", "vector", "fts"):
            raise TestgenPayloadError("Invalid job parameter: retrieval.mode.")
        top_k = _num(rr, "topK", 8, 3, 15, integer=True)
        prompt_version = payload.get("promptVersion", "v1")
        if not isinstance(prompt_version, str) or not (2 <= len(prompt_version) <= 4 and prompt_version[0] == "v" and prompt_version[1:].isdigit()):
            raise TestgenPayloadError("Invalid job parameter: promptVersion.")
        seed = payload.get("seed")
        if seed is None:
            seed = int.from_bytes(dataset_id.bytes[:4], "big") & 0x7FFFFFFF  # stable across retries of the same dataset
        else:
            seed = _num(payload, "seed", None, 0, 2**31 - 1, integer=True)
        return cls(
            workspace_id=workspace_id, dataset_id=dataset_id, index_config_id=index_config_id, target=target,
            quotas=split_quotas(target, mix), seed=seed, requested_by=_uuid(payload, "requestedBy", required=False),
            max_doc_share=_num(payload, "maxDocShare", 0.25, 0.01, 1.0),
            min_passage_chars=_num(payload, "minPassageChars", 300, 100, 4000, integer=True),
            max_passage_chars=_num(payload, "maxPassageChars", 3000, 300, 8000, integer=True),
            oversample=_num(payload, "oversample", 3, 1, 10, integer=True),
            max_candidates=_num(payload, "maxCandidates", min(5000, target * 4), 1, 5000, integer=True),
            max_llm_calls=_num(payload, "maxLlmCalls", min(20000, max(60, target * 12)), 1, 20000, integer=True),
            max_runtime_seconds=_num(payload, "maxRuntimeSeconds", 14400, 30, 86400, integer=True),
            repair_attempts=_num(payload, "repairAttempts", 1, 0, 2, integer=True),
            neighbors=_num(payload, "neighbors", 5, 1, 10, integer=True),
            prompt_version=prompt_version, dedup=DedupParams(thr), retrieval=RetrievalParams(mode, top_k),
        )
