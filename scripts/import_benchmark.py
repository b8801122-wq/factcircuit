"""Convert FakeNewsNet and Cofacts OpenData exports into FactCircuit evaluation_gold.json.

Implements event-separated grouping (preventing duplicate/syndicated leakage across
splits) and validates every generated gold dataset directly against
``newsverify.evaluation.evaluate``. Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from newsverify.core import _canonical_url, _timestamp
from newsverify.evaluation import LABELS, evaluate

# Raise CSV field size limit to handle long tab-separated FakeNewsNet tweet_ids
# and multi-paragraph Cofacts articles safely.
csv.field_size_limit(min(sys.maxsize, 32 * 1024 * 1024))

DEFAULT_FAKENEWSNET_AS_OF = "2020-01-01T00:00:00Z"
_NORM_SPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^\w\u3400-\u9fff]+")


def _normalize_iso(value: str | None, fallback: str | None = None) -> str:
    candidate = (value or "").strip()
    if candidate:
        dt = _timestamp(candidate, "timestamp")
        return dt.isoformat().replace("+00:00", "Z")
    if fallback:
        dt = _timestamp(fallback, "as_of")
        return dt.isoformat().replace("+00:00", "Z")
    raise ValueError("A timezone-aware ISO-8601 timestamp is required")


def _normalize_text_key(text: str) -> str:
    cleaned = _NON_ALNUM_RE.sub(" ", text.lower()).strip()
    cleaned = _NORM_SPACE_RE.sub(" ", cleaned)
    return cleaned[:160]


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _try_canonical_url(raw_url: str) -> str | None:
    raw = (raw_url or "").strip()
    if not raw:
        return None
    if not re.match(r"^https?://", raw, flags=re.IGNORECASE):
        raw = "https://" + raw
    try:
        return _canonical_url(raw)
    except ValueError:
        return None


def _parse_split_ratios(raw: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise ValueError("--split-ratios must be three comma-separated numbers: train,dev,test")
    ratios = tuple(float(p) for p in parts)
    if any(r < 0 for r in ratios) or not 0.999 <= sum(ratios) <= 1.001:
        raise ValueError("--split-ratios must be nonnegative numbers summing to 1.0")
    return ratios  # type: ignore[return-value]


def validate_gold_dataset(gold: dict[str, Any]) -> dict[str, Any]:
    """Validate a gold payload by running a synthetic perfect-pass through evaluate()."""
    dummy_cases = []
    for case in gold.get("cases", []):
        source = case.get("source") or {}
        traceable = bool(source.get("traceable"))
        root_sets = source.get("acceptable_root_sets") or []
        valid_edges = source.get("valid_edges") or []
        if traceable and root_sets:
            pred_source = {
                "status": "resolved",
                "roots": list(root_sets[0]),
                "edges": list(valid_edges),
            }
        else:
            pred_source = {"status": "unresolved", "roots": [], "edges": []}
        probs = {label: (1.0 if label == case["truth"] else 0.0) for label in LABELS}
        dummy_cases.append({
            "id": case["id"],
            "as_of": case["as_of"],
            "decision": case["truth"],
            "probabilities": probs,
            "source": pred_source,
            "evidence": list(case.get("evidence") or []),
        })
    dummy_predictions = {"schema_version": 1, "cases": dummy_cases}
    return evaluate(gold, dummy_predictions)


def split_by_event(
    cases: list[dict[str, Any]],
    ratios: tuple[float, float, float],
    seed: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically assign whole event_id clusters to train/dev/test splits."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        groups[case["event_id"]].append(case)
    event_ids = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(event_ids)

    n_events = len(event_ids)
    train_cut = int(round(n_events * ratios[0]))
    dev_cut = train_cut + int(round(n_events * ratios[1]))
    # Guard edge cases for tiny datasets when ratios > 0.
    if n_events >= 3:
        if ratios[0] > 0 and train_cut == 0:
            train_cut = 1
        if ratios[2] > 0 and dev_cut >= n_events:
            dev_cut = max(train_cut, n_events - 1)
        if ratios[1] > 0 and dev_cut == train_cut and dev_cut < n_events - 1:
            dev_cut = train_cut + 1

    split_events = {
        "train": event_ids[:train_cut],
        "dev": event_ids[train_cut:dev_cut],
        "test": event_ids[dev_cut:],
    }
    return {
        name: [case for eid in eids for case in groups[eid]]
        for name, eids in split_events.items()
    }


# ---------------------------------------------------------------------------
# FakeNewsNet Converter (politifact_*.csv / gossipcop_*.csv)
# ---------------------------------------------------------------------------

def convert_fakenewsnet(
    csv_files: list[tuple[Path, str, str]],
    *,
    as_of: str = DEFAULT_FAKENEWSNET_AS_OF,
    dataset_kind: str = "reviewed",
    high_risk_min_tweets: int = 50,
    max_cases: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert FakeNewsNet CSV files into FactCircuit gold + companion claim records.

    ``csv_files`` entries are tuples of ``(path, truth_label, source_name)`` where
    ``truth_label`` is ``"true"`` or ``"false"`` and ``source_name`` is e.g.
    ``"politifact"`` or ``"gossipcop"``.
    """
    cutoff = _normalize_iso(as_of)
    if dataset_kind not in {"synthetic", "reviewed"}:
        raise ValueError("dataset_kind must be 'synthetic' or 'reviewed'")

    cases: list[dict[str, Any]] = []
    claims: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for path, truth_label, source_name in csv_files:
        if truth_label not in {"true", "false"}:
            raise ValueError(f"Unsupported FakeNewsNet truth label: {truth_label}")
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required_cols = {"id", "title"}
            if not reader.fieldnames or not required_cols.issubset(set(reader.fieldnames)):
                raise ValueError(f"{path} is missing required FakeNewsNet columns: id, title")
            for row in reader:
                if max_cases is not None and len(cases) >= max_cases:
                    break
                row_id = (row.get("id") or "").strip()
                title = (row.get("title") or "").strip()
                if not row_id or not title:
                    continue
                case_id = f"fnn:{row_id}"
                if case_id in seen_ids:
                    continue
                seen_ids.add(case_id)

                raw_url = (row.get("news_url") or row.get("url") or "").strip()
                canonical_url = _try_canonical_url(raw_url)
                tweet_raw = (row.get("tweet_ids") or "").strip()
                tweet_ids = [t for t in re.split(r"[\t,\s]+", tweet_raw) if t]
                tweet_count = len(tweet_ids)

                # Group duplicate titles or identical canonical URLs into the same event cluster.
                cluster_seed = _normalize_text_key(title) or (canonical_url or case_id)
                event_id = f"fnn-event:{_short_hash(cluster_seed)}"
                row_as_of = _normalize_iso(row.get("publish_date"), fallback=cutoff)
                high_risk = (source_name.lower() == "politifact") or (tweet_count >= high_risk_min_tweets)

                cases.append({
                    "id": case_id,
                    "event_id": event_id,
                    "as_of": row_as_of,
                    "truth": truth_label,
                    "high_risk": high_risk,
                    "source": {
                        "traceable": False,
                        "acceptable_root_sets": [],
                        "valid_edges": [],
                    },
                    "evidence": [],
                })
                claims.append({
                    "id": case_id,
                    "event_id": event_id,
                    "as_of": row_as_of,
                    "text": title,
                    "news_url": raw_url or None,
                    "canonical_url": canonical_url,
                    "source_dataset": source_name,
                    "tweet_count": tweet_count,
                })

    if not cases:
        raise ValueError("No valid FakeNewsNet rows were converted")

    gold = {
        "schema_version": 1,
        "dataset_kind": dataset_kind,
        "description": (
            "Converted from FakeNewsNet CSV fixtures. Source lineage is marked untraceable "
            "because the CSV export does not supply adjudicated provenance graphs."
        ),
        "cases": cases,
    }
    validate_gold_dataset(gold)
    return gold, claims


# ---------------------------------------------------------------------------
# Cofacts OpenData Converter (articles.csv + article_replies.csv + replies.csv)
# ---------------------------------------------------------------------------

def _cofacts_truth_from_replies(
    replies: list[dict[str, Any]],
    *,
    include_non_factual: bool,
) -> str | None:
    counts = Counter(r["replyType"] for r in replies)
    rumor = counts.get("RUMOR", 0)
    not_rumor = counts.get("NOT_RUMOR", 0)
    non_factual = counts.get("OPINIONATED", 0) + counts.get("NOT_ARTICLE", 0)
    if rumor > 0 and not_rumor > 0:
        return "disputed"
    if rumor > 0:
        return "false"
    if not_rumor > 0:
        return "true"
    if include_non_factual and non_factual > 0:
        return "unverifiable"
    return None


def _cofacts_stance(reply_type: str) -> str:
    if reply_type == "RUMOR":
        return "contradicts"
    if reply_type == "NOT_RUMOR":
        return "supports"
    return "neutral"


def convert_cofacts_opendata(
    data_dir: Path,
    *,
    as_of: str | None = None,
    dataset_kind: str = "reviewed",
    min_positive_feedback: int = 0,
    include_non_factual: bool = False,
    max_cases: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert Cofacts OpenData CSV dumps into FactCircuit gold + companion claims."""
    if dataset_kind not in {"synthetic", "reviewed"}:
        raise ValueError("dataset_kind must be 'synthetic' or 'reviewed'")
    cutoff_dt = _timestamp(as_of, "as_of") if as_of is not None else None
    fixed_as_of = _normalize_iso(as_of) if as_of is not None else None

    articles_path = data_dir / "articles.csv"
    article_replies_path = data_dir / "article_replies.csv"
    replies_path = data_dir / "replies.csv"
    for required_file in (articles_path, article_replies_path, replies_path):
        if not required_file.is_file():
            raise ValueError(f"Missing required Cofacts OpenData file: {required_file}")

    # Load replies metadata
    replies_by_id: dict[str, dict[str, str]] = {}
    with replies_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rid = (row.get("id") or "").strip()
            if rid:
                replies_by_id[rid] = row

    # Optional reply_hyperlinks.csv for provenance traceability
    hyperlinks_by_reply: dict[str, list[str]] = defaultdict(list)
    reply_links_path = data_dir / "reply_hyperlinks.csv"
    if reply_links_path.is_file():
        with reply_links_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rid = (row.get("replyId") or "").strip()
                link = _try_canonical_url(row.get("normalizedUrl") or row.get("url") or "")
                if rid and link and link not in hyperlinks_by_reply[rid]:
                    hyperlinks_by_reply[rid].append(link)

    # Index normal article_replies by articleId
    links_by_article: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with article_replies_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            status = (row.get("status") or "NORMAL").strip().upper()
            if status != "NORMAL":
                continue
            aid = (row.get("articleId") or "").strip()
            rid = (row.get("replyId") or "").strip()
            rtype = (row.get("replyType") or "").strip().upper()
            if not aid or not rid or not rtype:
                continue
            pos = int(row.get("positiveFeedbackCount") or 0)
            neg = int(row.get("negativeFeedbackCount") or 0)
            if pos < min_positive_feedback:
                continue
            created = (row.get("createdAt") or "").strip()
            if cutoff_dt is not None and created:
                if _timestamp(created, "article_reply.createdAt") > cutoff_dt:
                    continue
            links_by_article[aid].append({
                "replyId": rid,
                "replyType": rtype,
                "positiveFeedbackCount": pos,
                "negativeFeedbackCount": neg,
                "createdAt": created,
            })

    cases: list[dict[str, Any]] = []
    claims: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with articles_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if max_cases is not None and len(cases) >= max_cases:
                break
            status = (row.get("status") or "NORMAL").strip().upper()
            if status != "NORMAL":
                continue
            aid = (row.get("id") or "").strip()
            text = (row.get("text") or "").strip()
            if not aid or not text:
                continue
            case_id = f"cofacts:{aid}"
            if case_id in seen_ids:
                continue

            article_created = (row.get("createdAt") or "").strip()
            if cutoff_dt is not None and article_created:
                if _timestamp(article_created, "article.createdAt") > cutoff_dt:
                    continue

            ar_list = links_by_article.get(aid, [])
            if not ar_list:
                continue
            truth = _cofacts_truth_from_replies(ar_list, include_non_factual=include_non_factual)
            if truth is None:
                continue

            seen_ids.add(case_id)
            # Group articles sharing the same primary replyId into the same event_id
            # so forwarded variants of the same rumor never split across train/test.
            sorted_rids = sorted({ar["replyId"] for ar in ar_list})
            event_id = f"cofacts-event:{sorted_rids[0]}"

            # Use explicit --as-of cutoff or latest admitted reply timestamp / article createdAt.
            if fixed_as_of is not None:
                case_as_of = fixed_as_of
            else:
                timestamps = [t for t in [article_created, *(ar["createdAt"] for ar in ar_list)] if t]
                if not timestamps:
                    raise ValueError(f"Article {aid} lacks createdAt; supply --as-of")
                latest = max(_timestamp(ts, "createdAt") for ts in timestamps)
                case_as_of = latest.isoformat().replace("+00:00", "Z")

            evidence = []
            seen_ev: set[str] = set()
            valid_edges = []
            acceptable_roots: list[list[str]] = []

            for ar in ar_list:
                rid = ar["replyId"]
                ev_id = f"cofacts-reply:{rid}"
                if ev_id in seen_ev:
                    continue
                seen_ev.add(ev_id)
                evidence.append({
                    "id": ev_id,
                    "stance": _cofacts_stance(ar["replyType"]),
                    "origin": ev_id,
                })
                if hyperlinks_by_reply.get(rid):
                    valid_edges.append({"from": case_id, "to": ev_id, "relation": "cites"})
                    acceptable_roots.append([ev_id])

            high_risk = truth == "false" and sum(ar["positiveFeedbackCount"] for ar in ar_list) >= 1
            cases.append({
                "id": case_id,
                "event_id": event_id,
                "as_of": case_as_of,
                "truth": truth,
                "high_risk": high_risk,
                "source": {
                    "traceable": bool(acceptable_roots),
                    "acceptable_root_sets": acceptable_roots,
                    "valid_edges": valid_edges,
                },
                "evidence": evidence,
            })
            claims.append({
                "id": case_id,
                "event_id": event_id,
                "as_of": case_as_of,
                "text": text,
                "article_url": f"https://cofacts.tw/article/{aid}",
                "reply_ids": sorted_rids,
                "replies": [
                    {
                        "reply_id": ar["replyId"],
                        "reply_type": ar["replyType"],
                        "text": (replies_by_id.get(ar["replyId"], {}).get("text") or "").strip(),
                        "reference": (replies_by_id.get(ar["replyId"], {}).get("reference") or "").strip(),
                        "hyperlinks": hyperlinks_by_reply.get(ar["replyId"], []),
                    }
                    for ar in ar_list
                ],
            })

    if not cases:
        raise ValueError("No eligible Cofacts OpenData articles matched the filter criteria")

    gold = {
        "schema_version": 1,
        "dataset_kind": dataset_kind,
        "description": (
            "Converted from Cofacts OpenData CSV dumps (articles, article_replies, replies). "
            "Cases sharing a Cofacts replyId are grouped under the same event_id to prevent "
            "forwarded-variant leakage across splits."
        ),
        "cases": cases,
    }
    validate_gold_dataset(gold)
    return gold, claims


# ---------------------------------------------------------------------------
# Output Writer & CLI
# ---------------------------------------------------------------------------

def _write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(rendered, encoding="utf-8")
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def write_benchmark_bundle(
    output_dir: Path,
    gold: dict[str, Any],
    claims: list[dict[str, Any]],
    *,
    split_ratios: tuple[float, float, float] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Write evaluation_gold.json, claims.json, optional event splits, and manifest.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files_manifest: dict[str, dict[str, Any]] = {}

    gold_path = output_dir / "evaluation_gold.json"
    files_manifest["evaluation_gold.json"] = {
        "sha256": _write_json(gold_path, gold),
        "case_count": len(gold["cases"]),
        "event_count": len({c["event_id"] for c in gold["cases"]}),
        "label_counts": dict(Counter(c["truth"] for c in gold["cases"])),
    }

    claims_path = output_dir / "claims.json"
    files_manifest["claims.json"] = {
        "sha256": _write_json(claims_path, {"schema_version": 1, "claims": claims}),
        "claim_count": len(claims),
    }

    if split_ratios is not None:
        splits = split_by_event(gold["cases"], split_ratios, seed=seed)
        claims_by_id = {c["id"]: c for c in claims}
        for split_name, split_cases in splits.items():
            if not split_cases:
                continue
            split_gold = {
                "schema_version": 1,
                "dataset_kind": gold["dataset_kind"],
                "description": f"{gold['description']} [split={split_name}, seed={seed}]",
                "cases": split_cases,
            }
            validate_gold_dataset(split_gold)
            g_name = f"gold-{split_name}.json"
            c_name = f"claims-{split_name}.json"
            files_manifest[g_name] = {
                "sha256": _write_json(output_dir / g_name, split_gold),
                "case_count": len(split_cases),
                "event_count": len({c["event_id"] for c in split_cases}),
                "label_counts": dict(Counter(c["truth"] for c in split_cases)),
            }
            files_manifest[c_name] = {
                "sha256": _write_json(
                    output_dir / c_name,
                    {"schema_version": 1, "claims": [claims_by_id[c["id"]] for c in split_cases]},
                ),
                "claim_count": len(split_cases),
            }

    manifest = {
        "schema_version": 1,
        "dataset_kind": gold["dataset_kind"],
        "split_ratios": list(split_ratios) if split_ratios else None,
        "seed": seed,
        "files": files_manifest,
    }
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def _infer_fakenewsnet_files(dataset_dir: Path, sources: list[str]) -> list[tuple[Path, str, str]]:
    found: list[tuple[Path, str, str]] = []
    for source in sources:
        for suffix, label in (("fake", "false"), ("real", "true")):
            candidate = dataset_dir / f"{source}_{suffix}.csv"
            if candidate.is_file():
                found.append((candidate, label, source))
    if not found:
        raise ValueError(f"No FakeNewsNet CSV files found in {dataset_dir} for sources={sources}")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    fnn = sub.add_parser("fakenewsnet", help="Convert FakeNewsNet dataset CSVs to FactCircuit gold")
    fnn.add_argument("--dataset-dir", type=Path, required=True, help="Directory with politifact_*.csv / gossipcop_*.csv")
    fnn.add_argument("--output-dir", type=Path, required=True, help="Directory to write evaluation_gold.json and splits")
    fnn.add_argument("--sources", default="politifact,gossipcop", help="Comma-separated sources (default: politifact,gossipcop)")
    fnn.add_argument("--as-of", default=DEFAULT_FAKENEWSNET_AS_OF, help="Default timezone-aware ISO-8601 cutoff")
    fnn.add_argument("--dataset-kind", choices=("reviewed", "synthetic"), default="reviewed")
    fnn.add_argument("--high-risk-min-tweets", type=int, default=50)
    fnn.add_argument("--max-cases", type=int, default=None)
    fnn.add_argument("--split-ratios", default=None, help="Optional event-grouped train,dev,test ratios (e.g. 0.7,0.15,0.15)")
    fnn.add_argument("--seed", type=int, default=0)

    cof = sub.add_parser("cofacts", help="Convert Cofacts OpenData CSV dumps to FactCircuit gold")
    cof.add_argument("--data-dir", type=Path, required=True, help="Directory with articles.csv, article_replies.csv, replies.csv")
    cof.add_argument("--output-dir", type=Path, required=True, help="Directory to write evaluation_gold.json and splits")
    cof.add_argument("--as-of", default=None, help="Optional fixed ISO-8601 cutoff; excludes post-cutoff articles/replies")
    cof.add_argument("--dataset-kind", choices=("reviewed", "synthetic"), default="reviewed")
    cof.add_argument("--min-positive-feedback", type=int, default=0)
    cof.add_argument("--include-non-factual", action="store_true", help="Map OPINIONATED/NOT_ARTICLE to 'unverifiable'")
    cof.add_argument("--max-cases", type=int, default=None)
    cof.add_argument("--split-ratios", default=None, help="Optional event-grouped train,dev,test ratios (e.g. 0.7,0.15,0.15)")
    cof.add_argument("--seed", type=int, default=0)

    val = sub.add_parser("validate", help="Verify an existing evaluation_gold.json against FactCircuit's scorer")
    val.add_argument("gold", type=Path, help="Path to evaluation_gold.json")

    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            gold = json.loads(args.gold.read_text(encoding="utf-8"))
            report = validate_gold_dataset(gold)
            print(
                f"valid gold: {report['case_count']} cases across {report['event_count']} events "
                f"(dataset_kind={report['dataset_kind']})"
            )
            return 0

        ratios = _parse_split_ratios(args.split_ratios) if args.split_ratios else None
        if args.command == "fakenewsnet":
            sources = [s.strip() for s in args.sources.split(",") if s.strip()]
            csv_files = _infer_fakenewsnet_files(args.dataset_dir, sources)
            gold, claims = convert_fakenewsnet(
                csv_files,
                as_of=args.as_of,
                dataset_kind=args.dataset_kind,
                high_risk_min_tweets=args.high_risk_min_tweets,
                max_cases=args.max_cases,
            )
        else:
            gold, claims = convert_cofacts_opendata(
                args.data_dir,
                as_of=args.as_of,
                dataset_kind=args.dataset_kind,
                min_positive_feedback=args.min_positive_feedback,
                include_non_factual=args.include_non_factual,
                max_cases=args.max_cases,
            )
        manifest = write_benchmark_bundle(
            args.output_dir,
            gold,
            claims,
            split_ratios=ratios,
            seed=args.seed,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"import_benchmark: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
