"""P2 capabilities: Workers AI bge-m3 semantic evidence gating and KV trace store.

Uses only the Python standard library plus injectable async adapters for
Cloudflare Workers AI (``@cf/baai/bge-m3``) and Workers KV (``TRACE_STORE``),
so all logic is deterministically testable in CPython and runs natively in
Cloudflare Python Workers.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from typing import Any, Awaitable, Callable, Protocol
import uuid

from newsverify.core import _timestamp
from newsverify.early_risk import _sentence_passages

DEFAULT_EMBEDDING_MODEL = "@cf/baai/bge-m3"
DEFAULT_TRACE_TTL_SECONDS = 30 * 24 * 60 * 60  # 30 days
MIN_TRACE_TTL_SECONDS = 60
MAX_TRACE_TTL_SECONDS = 365 * 24 * 60 * 60
MAX_TRACE_RECORD_BYTES = 256 * 1024  # 256 KiB per trace record
MAX_CANDIDATE_PASSAGES = 64
MAX_EMBED_TEXT_CHARS = 1500
TRACE_KEY_PREFIX = "trace:"
TRACE_URI_PREFIX = "factcircuit://traces/"

_TRACE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
_CJK_SPAN_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]+")
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._%-]*")
_NUMBER_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?%?")
_EN_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
    "were", "was", "are", "is", "be", "been", "being", "not", "but", "into",
    "about", "over", "after", "before", "their", "they", "them", "its", "our",
    "will", "would", "could", "should", "said", "says", "according", "report",
})

AsyncEmbedder = Callable[[list[str], str], Awaitable[list[list[float]]]]


@dataclass(frozen=True)
class KVListEntry:
    """One key entry returned by KV list."""

    name: str
    metadata: dict[str, Any] | None = None


class AsyncKVStore(Protocol):
    """Minimal async KV interface shared by Workers KV and in-memory test store."""

    async def get(self, key: str) -> str | None: ...

    async def put(
        self,
        key: str,
        value: str,
        *,
        expiration_ttl: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None: ...

    async def list_keys(self, prefix: str = "", limit: int = 50) -> list[KVListEntry]: ...

    async def delete(self, key: str) -> None: ...


class InMemoryKVStore:
    """Deterministic in-memory KV store for CPython unit tests."""

    def __init__(self) -> None:
        self._values: dict[str, str] = {}
        self._metadata: dict[str, dict[str, Any] | None] = {}

    async def get(self, key: str) -> str | None:
        return self._values.get(key)

    async def put(
        self,
        key: str,
        value: str,
        *,
        expiration_ttl: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._values[key] = value
        self._metadata[key] = dict(metadata) if metadata is not None else None

    async def list_keys(self, prefix: str = "", limit: int = 50) -> list[KVListEntry]:
        matched = [
            KVListEntry(name=k, metadata=self._metadata.get(k))
            for k in sorted(self._values)
            if k.startswith(prefix)
        ]
        return matched[:limit]

    async def delete(self, key: str) -> None:
        self._values.pop(key, None)
        self._metadata.pop(key, None)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Semantic & Hybrid Evidence Gating (Workers AI @cf/baai/bge-m3 + fallback)
# ---------------------------------------------------------------------------

def _extract_tokens(text: str) -> set[str]:
    """Extract normalized Latin words, numbers, and CJK bigrams/spans."""
    tokens: set[str] = set()
    for token in _LATIN_TOKEN_RE.findall(text.lower()):
        if len(token) >= 2 and token not in _EN_STOPWORDS:
            tokens.add(token)
    for num in _NUMBER_TOKEN_RE.findall(text):
        tokens.add(num)
    for span in _CJK_SPAN_RE.findall(text):
        if len(span) <= 2:
            tokens.add(span)
        else:
            for idx in range(len(span) - 1):
                tokens.add(span[idx:idx + 2])
    return tokens


def _extract_salient_entities(claim: str) -> list[str]:
    """Extract concise salient tokens (numbers/percentages, capitalized terms, CJK terms)."""
    entities: list[str] = []
    seen: set[str] = set()

    def add(item: str) -> None:
        cleaned = item.strip()
        if cleaned and cleaned.lower() not in seen and len(entities) < 20:
            seen.add(cleaned.lower())
            entities.append(cleaned)

    for num in _NUMBER_TOKEN_RE.findall(claim):
        add(num)
    for phrase in re.findall(r"\b[A-Z][A-Za-z0-9-]{2,}\b", claim):
        if phrase.lower() not in _EN_STOPWORDS:
            add(phrase)
    for span in _CJK_SPAN_RE.findall(claim):
        if 2 <= len(span) <= 8:
            add(span)
        elif len(span) > 8:
            # Split long CJK clause into non-overlapping 2-4 char chunks for hit visibility.
            for idx in range(0, min(len(span), 16), 3):
                chunk = span[idx:idx + 3]
                if len(chunk) >= 2:
                    add(chunk)
    return entities


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a += fa * fa
        norm_b += fb * fb
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    sim = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
    return max(0.0, min(1.0, sim))


def _lexical_overlap(claim_tokens: set[str], passage_text: str) -> float:
    if not claim_tokens:
        return 0.0
    passage_tokens = _extract_tokens(passage_text)
    if not passage_tokens:
        return 0.0
    overlap = len(claim_tokens & passage_tokens)
    return min(1.0, overlap / max(1, len(claim_tokens)))


async def gate_evidence(
    claim: str,
    materials: list[dict[str, Any]],
    *,
    as_of: str | None = None,
    top_k: int = 6,
    min_score: float = 0.35,
    use_ai: bool = True,
    model: str = DEFAULT_EMBEDDING_MODEL,
    embedder: AsyncEmbedder | None = None,
) -> dict[str, Any]:
    """Filter and rank evidence passages by Workers AI bge-m3 + lexical/entity hits."""
    if not isinstance(claim, str) or len(claim.strip()) < 2:
        raise ValueError("claim must be a string with at least 2 characters")
    if not isinstance(materials, list) or not materials:
        raise ValueError("materials must be a nonempty list")
    if len(materials) > 20:
        raise ValueError("materials supports at most 20 items per call")
    if type(top_k) is not int or not 1 <= top_k <= 25:
        raise ValueError("top_k must be an integer between 1 and 25")
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not 0.0 <= float(min_score) <= 1.0:
        raise ValueError("min_score must be a number between 0.0 and 1.0")
    if not isinstance(use_ai, bool):
        raise ValueError("use_ai must be a boolean")

    cutoff_dt = _timestamp(as_of, "as_of") if as_of is not None else None
    claim_clean = claim.strip()
    claim_tokens = _extract_tokens(claim_clean)
    claim_entities = _extract_salient_entities(claim_clean)

    excluded_version_ids: list[str] = []
    candidates: list[dict[str, Any]] = []

    for index, material in enumerate(materials):
        if not isinstance(material, dict):
            raise ValueError(f"materials[{index}] must be an object")
        version_id = material.get("version_id")
        content = material.get("content")
        if not isinstance(version_id, str) or not version_id.strip():
            raise ValueError(f"materials[{index}].version_id must be a nonempty string")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"materials[{index}].content must be a nonempty string")

        if cutoff_dt is not None:
            avail = material.get("available_at")
            if not isinstance(avail, str) or not avail.strip():
                excluded_version_ids.append(version_id)
                continue
            avail_dt = _timestamp(avail, f"materials[{index}].available_at")
            if avail_dt > cutoff_dt:
                excluded_version_ids.append(version_id)
                continue

        passages = _sentence_passages(version_id, content)
        for passage in passages:
            if len(candidates) >= MAX_CANDIDATE_PASSAGES:
                break
            candidates.append({
                "version_id": version_id,
                "passage_id": passage.id,
                "start": passage.start,
                "end": passage.end,
                "quote": passage.text,
                "url": material.get("url"),
                "issuer": material.get("issuer"),
            })

    scoring_backend = "lexical_fallback"
    used_model = "lexical-hybrid"
    ai_fallback_reason: str | None = None
    semantic_scores: list[float | None] = [None] * len(candidates)

    if candidates and use_ai:
        if embedder is None:
            ai_fallback_reason = "Workers AI binding (env.AI) is not configured in this environment."
        else:
            batch_texts = [claim_clean[:MAX_EMBED_TEXT_CHARS]] + [
                item["quote"][:MAX_EMBED_TEXT_CHARS] for item in candidates
            ]
            try:
                vectors = await embedder(batch_texts, model)
                if not isinstance(vectors, list) or len(vectors) != len(batch_texts):
                    raise ValueError("Embedding response length mismatch")
                claim_vec = vectors[0]
                semantic_scores = [
                    round(_cosine_similarity(claim_vec, vec), 4)
                    for vec in vectors[1:]
                ]
                scoring_backend = "workers_ai_bge_m3"
                used_model = model
            except Exception as exc:
                ai_fallback_reason = f"Workers AI embedding failed ({type(exc).__name__}); fell back to lexical scoring."
    elif not use_ai:
        ai_fallback_reason = "Disabled by caller (use_ai=false)."

    scored: list[dict[str, Any]] = []
    for item, sem_score in zip(candidates, semantic_scores):
        quote = item["quote"]
        lex_score = round(_lexical_overlap(claim_tokens, quote), 4)
        quote_lower = quote.lower()
        entity_hits = [ent for ent in claim_entities if ent.lower() in quote_lower]
        entity_bonus = min(0.15, 0.05 * len(entity_hits))
        if sem_score is not None:
            combined = round(min(1.0, 0.75 * sem_score + 0.20 * lex_score + entity_bonus), 4)
        else:
            combined = round(min(1.0, 0.85 * lex_score + entity_bonus), 4)

        if combined >= float(min_score):
            scored.append({
                **item,
                "semantic_score": sem_score,
                "lexical_score": lex_score,
                "combined_score": combined,
                "entity_hits": entity_hits,
            })

    scored.sort(key=lambda row: (row["combined_score"], row["lexical_score"]), reverse=True)
    selected = []
    for rank, row in enumerate(scored[:top_k], start=1):
        selected.append({"rank": rank, **row})

    return {
        "claim": claim_clean,
        "as_of": as_of,
        "model": used_model,
        "scoring_backend": scoring_backend,
        "ai_fallback_reason": ai_fallback_reason,
        "total_candidate_passages": len(candidates),
        "kept_count": len(selected),
        "min_score": float(min_score),
        "top_k": top_k,
        "excluded_version_ids": excluded_version_ids,
        "claim_entities": claim_entities,
        "selected_passages": selected,
    }


# ---------------------------------------------------------------------------
# KV Audit Trace Store + MCP Resources (factcircuit://traces/{trace_id})
# ---------------------------------------------------------------------------

def _validate_trace_id(trace_id: str) -> str:
    if not isinstance(trace_id, str) or not _TRACE_ID_RE.fullmatch(trace_id.strip()):
        raise ValueError("trace_id must be 3-64 chars of [A-Za-z0-9._-] starting with alphanumeric")
    return trace_id.strip()


def _parse_ttl(ttl_seconds: Any, default_ttl: int) -> int:
    if ttl_seconds is None:
        return default_ttl
    if type(ttl_seconds) is not int or not MIN_TRACE_TTL_SECONDS <= ttl_seconds <= MAX_TRACE_TTL_SECONDS:
        raise ValueError(f"ttl_seconds must be an integer between {MIN_TRACE_TTL_SECONDS} and {MAX_TRACE_TTL_SECONDS}")
    return ttl_seconds


async def trace_store_action(
    action: str,
    *,
    store: AsyncKVStore | None,
    trace_id: str | None = None,
    report: dict[str, Any] | None = None,
    kind: str = "audit_trace",
    claim_text: str | None = None,
    verdict: str | None = None,
    tags: list[str] | None = None,
    ttl_seconds: int | None = None,
    limit: int = 20,
    default_ttl: int = DEFAULT_TRACE_TTL_SECONDS,
) -> dict[str, Any]:
    """Execute save/get/list/delete against the Cloudflare KV TRACE_STORE binding."""
    if action not in {"save", "get", "list", "delete"}:
        raise ValueError("action must be one of: save, get, list, delete")
    if store is None:
        raise ValueError(
            "KV trace store (TRACE_STORE binding) is not configured on this Worker. "
            "Add kv_namespaces binding 'TRACE_STORE' in wrangler.jsonc or Cloudflare Dashboard."
        )

    if action == "save":
        if not isinstance(report, dict) or not report:
            raise ValueError("action='save' requires a nonempty 'report' object")
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("kind must be a nonempty string")
        resolved_id = _validate_trace_id(trace_id) if trace_id is not None else f"tr_{uuid.uuid4().hex[:12]}"
        resolved_ttl = _parse_ttl(ttl_seconds, default_ttl)
        clean_tags: list[str] = []
        if tags is not None:
            if not isinstance(tags, list) or any(not isinstance(t, str) or not t.strip() for t in tags):
                raise ValueError("tags must be a list of nonempty strings")
            clean_tags = [t.strip()[:40] for t in tags[:10]]

        # Infer claim_text and verdict from FactCircuit reports when omitted.
        inferred_claim = claim_text
        if inferred_claim is None:
            target = report.get("target") or report.get("claim")
            if isinstance(target, dict) and isinstance(target.get("text"), str):
                inferred_claim = target["text"]
        inferred_verdict = verdict
        if inferred_verdict is None:
            for key in ("fact_status", "status", "fact_verdict", "decision_status"):
                val = report.get(key)
                if isinstance(val, str) and val.strip():
                    inferred_verdict = val.strip()
                    break

        saved_at = _utc_now_iso()
        canonical_report = json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False)
        digest = hashlib.sha256(canonical_report.encode("utf-8")).hexdigest()
        record = {
            "trace_id": resolved_id,
            "resource_uri": f"{TRACE_URI_PREFIX}{resolved_id}",
            "kind": kind.strip(),
            "claim_text": (inferred_claim or "")[:300] or None,
            "verdict": inferred_verdict,
            "tags": clean_tags,
            "saved_at": saved_at,
            "content_sha256": digest,
            "report": report,
        }
        serialized = json.dumps(record, ensure_ascii=False, allow_nan=False)
        if len(serialized.encode("utf-8")) > MAX_TRACE_RECORD_BYTES:
            raise ValueError(f"Serialized trace record exceeds {MAX_TRACE_RECORD_BYTES} byte limit")

        metadata = {
            "trace_id": resolved_id,
            "kind": record["kind"],
            "claim_text": (inferred_claim or "")[:160] or None,
            "verdict": inferred_verdict,
            "saved_at": saved_at,
            "content_sha256": digest[:16],
        }
        await store.put(
            f"{TRACE_KEY_PREFIX}{resolved_id}",
            serialized,
            expiration_ttl=resolved_ttl,
            metadata=metadata,
        )
        return {
            "action": "save",
            "storage_available": True,
            "trace_id": resolved_id,
            "resource_uri": record["resource_uri"],
            "saved_at": saved_at,
            "ttl_seconds": resolved_ttl,
            "content_sha256": digest,
            "metadata": metadata,
            "record": None,
            "traces": [],
        }

    if action == "get":
        if trace_id is None:
            raise ValueError("action='get' requires 'trace_id'")
        resolved_id = _validate_trace_id(trace_id)
        raw = await store.get(f"{TRACE_KEY_PREFIX}{resolved_id}")
        if raw is None:
            raise ValueError(f"Trace not found: {resolved_id}")
        record = json.loads(raw)
        return {
            "action": "get",
            "storage_available": True,
            "trace_id": resolved_id,
            "resource_uri": f"{TRACE_URI_PREFIX}{resolved_id}",
            "saved_at": record.get("saved_at"),
            "ttl_seconds": None,
            "content_sha256": record.get("content_sha256"),
            "metadata": None,
            "record": record,
            "traces": [],
        }

    if action == "list":
        if type(limit) is not int or not 1 <= limit <= 50:
            raise ValueError("limit must be an integer between 1 and 50")
        entries = await store.list_keys(prefix=TRACE_KEY_PREFIX, limit=limit)
        traces = []
        for entry in entries:
            tid = entry.name[len(TRACE_KEY_PREFIX):]
            meta = entry.metadata or {}
            traces.append({
                "trace_id": tid,
                "resource_uri": f"{TRACE_URI_PREFIX}{tid}",
                "kind": meta.get("kind"),
                "claim_text": meta.get("claim_text"),
                "verdict": meta.get("verdict"),
                "saved_at": meta.get("saved_at"),
                "content_sha256": meta.get("content_sha256"),
            })
        return {
            "action": "list",
            "storage_available": True,
            "trace_id": None,
            "resource_uri": None,
            "saved_at": None,
            "ttl_seconds": None,
            "content_sha256": None,
            "metadata": None,
            "record": None,
            "traces": traces,
        }

    # action == "delete"
    if trace_id is None:
        raise ValueError("action='delete' requires 'trace_id'")
    resolved_id = _validate_trace_id(trace_id)
    await store.delete(f"{TRACE_KEY_PREFIX}{resolved_id}")
    return {
        "action": "delete",
        "storage_available": True,
        "trace_id": resolved_id,
        "resource_uri": f"{TRACE_URI_PREFIX}{resolved_id}",
        "saved_at": None,
        "ttl_seconds": None,
        "content_sha256": None,
        "metadata": None,
        "record": None,
        "traces": [],
    }
