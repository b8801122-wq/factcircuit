"""Unit tests for scripts/import_benchmark.py (FakeNewsNet & Cofacts OpenData)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from factcircuit.mcp_server import execute_tool
from scripts.import_benchmark import (
    convert_cofacts_opendata,
    convert_fakenewsnet,
    main,
    split_by_event,
    validate_gold_dataset,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class ImportBenchmarkTests(unittest.TestCase):
    def test_fakenewsnet_conversion_event_clustering_and_splits(self):
        with tempfile.TemporaryDirectory(prefix="fnn-test-") as tmp:
            root = Path(tmp)
            _write_csv(
                root / "politifact_fake.csv",
                ["id", "news_url", "title", "tweet_ids"],
                [
                    {
                        "id": "politifact1",
                        "news_url": "example.com/fake-story?utm_source=tw",
                        "title": "Court Orders City To Pay $400 Million",
                        "tweet_ids": "101\t102\t103",
                    },
                    {
                        "id": "politifact2",
                        "news_url": "mirror.example/repost",
                        "title": "Court Orders City To Pay $400 Million!",
                        "tweet_ids": "104",
                    },
                ],
            )
            _write_csv(
                root / "politifact_real.csv",
                ["id", "news_url", "title", "tweet_ids"],
                [
                    {
                        "id": "politifact3",
                        "news_url": "https://official.example/press-release",
                        "title": "Council Approves Annual Infrastructure Budget",
                        "tweet_ids": "201\t202",
                    },
                    {
                        "id": "politifact4",
                        "news_url": "https://official.example/transit",
                        "title": "Transit Agency Opens New Light Rail Station",
                        "tweet_ids": "",
                    },
                ],
            )
            _write_csv(
                root / "gossipcop_fake.csv",
                ["id", "news_url", "title", "tweet_ids"],
                [
                    {
                        "id": "gossip1",
                        "news_url": "tabloid.example/rumor",
                        "title": "Actor Secretly Buys Private Island",
                        "tweet_ids": "301\t302",
                    },
                ],
            )

            out_dir = root / "out"
            code = main([
                "fakenewsnet",
                "--dataset-dir", str(root),
                "--output-dir", str(out_dir),
                "--as-of", "2020-01-01T00:00:00Z",
                "--split-ratios", "0.6,0.2,0.2",
                "--seed", "42",
            ])
            self.assertEqual(0, code)

            gold = json.loads((out_dir / "evaluation_gold.json").read_text(encoding="utf-8"))
            claims = json.loads((out_dir / "claims.json").read_text(encoding="utf-8"))["claims"]
            self.assertEqual(5, len(gold["cases"]))
            self.assertEqual(5, len(claims))

            # Duplicate normalized titles share the same event_id.
            by_id = {c["id"]: c for c in gold["cases"]}
            self.assertEqual(by_id["fnn:politifact1"]["event_id"], by_id["fnn:politifact2"]["event_id"])
            self.assertTrue(by_id["fnn:politifact1"]["high_risk"])
            self.assertFalse(by_id["fnn:gossip1"]["high_risk"])

            # Verify zero event_id leakage across train/dev/test splits.
            split_event_sets = []
            for name in ("gold-train.json", "gold-dev.json", "gold-test.json"):
                path = out_dir / name
                if path.is_file():
                    split_data = json.loads(path.read_text(encoding="utf-8"))
                    validate_gold_dataset(split_data)
                    split_event_sets.append({c["event_id"] for c in split_data["cases"]})
            for i in range(len(split_event_sets)):
                for j in range(i + 1, len(split_event_sets)):
                    self.assertEqual(set(), split_event_sets[i] & split_event_sets[j])

            # Validate CLI subcommand passes on generated gold.
            self.assertEqual(0, main(["validate", str(out_dir / "evaluation_gold.json")]))

    def test_cofacts_opendata_conversion_cutoff_provenance_and_mcp_score(self):
        with tempfile.TemporaryDirectory(prefix="cofacts-test-") as tmp:
            root = Path(tmp)
            _write_csv(
                root / "articles.csv",
                ["id", "articleType", "status", "text", "normalArticleReplyCount", "createdAt"],
                [
                    {
                        "id": "a1",
                        "articleType": "TEXT",
                        "status": "NORMAL",
                        "text": "喝熱檸檬水可以抗癌，轉發給家人",
                        "normalArticleReplyCount": 1,
                        "createdAt": "2023-05-01T00:00:00.000Z",
                    },
                    {
                        "id": "a2",
                        "articleType": "TEXT",
                        "status": "NORMAL",
                        "text": "醫生說喝熱檸檬水可以殺死癌細胞！",
                        "normalArticleReplyCount": 1,
                        "createdAt": "2023-05-02T00:00:00.000Z",
                    },
                    {
                        "id": "a3",
                        "articleType": "TEXT",
                        "status": "NORMAL",
                        "text": "衛福部宣布免費流感疫苗十月開打",
                        "normalArticleReplyCount": 1,
                        "createdAt": "2023-09-20T00:00:00.000Z",
                    },
                    {
                        "id": "a4",
                        "articleType": "TEXT",
                        "status": "NORMAL",
                        "text": "個人認為這個政策方向不錯",
                        "normalArticleReplyCount": 1,
                        "createdAt": "2023-06-01T00:00:00.000Z",
                    },
                    {
                        "id": "a5_future",
                        "articleType": "TEXT",
                        "status": "NORMAL",
                        "text": "2025 年的新訊息，應被 cutoff 排除",
                        "normalArticleReplyCount": 1,
                        "createdAt": "2025-02-01T00:00:00.000Z",
                    },
                ],
            )
            _write_csv(
                root / "article_replies.csv",
                [
                    "articleId", "replyId", "negativeFeedbackCount",
                    "positiveFeedbackCount", "replyType", "status", "createdAt",
                ],
                [
                    {
                        "articleId": "a1", "replyId": "r_rumor", "negativeFeedbackCount": 0,
                        "positiveFeedbackCount": 5, "replyType": "RUMOR", "status": "NORMAL",
                        "createdAt": "2023-05-01T08:00:00.000Z",
                    },
                    {
                        "articleId": "a2", "replyId": "r_rumor", "negativeFeedbackCount": 0,
                        "positiveFeedbackCount": 3, "replyType": "RUMOR", "status": "NORMAL",
                        "createdAt": "2023-05-02T09:00:00.000Z",
                    },
                    {
                        "articleId": "a3", "replyId": "r_true", "negativeFeedbackCount": 0,
                        "positiveFeedbackCount": 4, "replyType": "NOT_RUMOR", "status": "NORMAL",
                        "createdAt": "2023-09-21T01:00:00.000Z",
                    },
                    {
                        "articleId": "a4", "replyId": "r_opinion", "negativeFeedbackCount": 0,
                        "positiveFeedbackCount": 2, "replyType": "OPINIONATED", "status": "NORMAL",
                        "createdAt": "2023-06-02T00:00:00.000Z",
                    },
                    {
                        "articleId": "a5_future", "replyId": "r_future", "negativeFeedbackCount": 0,
                        "positiveFeedbackCount": 1, "replyType": "RUMOR", "status": "NORMAL",
                        "createdAt": "2025-02-02T00:00:00.000Z",
                    },
                ],
            )
            _write_csv(
                root / "replies.csv",
                ["id", "type", "reference", "text", "createdAt"],
                [
                    {
                        "id": "r_rumor", "type": "RUMOR",
                        "reference": "https://tfc-taiwan.org.tw/articles/1",
                        "text": "並無臨床證據顯示熱檸檬水可抗癌。",
                        "createdAt": "2023-05-01T08:00:00.000Z",
                    },
                    {
                        "id": "r_true", "type": "NOT_RUMOR",
                        "reference": "https://www.cdc.gov.tw/notice",
                        "text": "疾管署確實宣布十月開打公費流感疫苗。",
                        "createdAt": "2023-09-21T01:00:00.000Z",
                    },
                    {
                        "id": "r_opinion", "type": "OPINIONATED",
                        "reference": "",
                        "text": "此屬個人意見，無涉真偽。",
                        "createdAt": "2023-06-02T00:00:00.000Z",
                    },
                ],
            )
            _write_csv(
                root / "reply_hyperlinks.csv",
                ["replyId", "url", "normalizedUrl", "title"],
                [
                    {
                        "replyId": "r_rumor",
                        "url": "https://tfc-taiwan.org.tw/articles/1?utm_source=line",
                        "normalizedUrl": "https://tfc-taiwan.org.tw/articles/1",
                        "title": "事實查核報告",
                    },
                ],
            )

            gold, claims = convert_cofacts_opendata(
                root,
                as_of="2024-01-01T00:00:00Z",
                include_non_factual=True,
            )
            by_id = {c["id"]: c for c in gold["cases"]}
            # Post-cutoff article a5_future must be excluded.
            self.assertNotIn("cofacts:a5_future", by_id)
            self.assertEqual("false", by_id["cofacts:a1"]["truth"])
            self.assertEqual("true", by_id["cofacts:a3"]["truth"])
            self.assertEqual("unverifiable", by_id["cofacts:a4"]["truth"])

            # Forwarded variants sharing replyId r_rumor share one event_id!
            self.assertEqual(by_id["cofacts:a1"]["event_id"], by_id["cofacts:a2"]["event_id"])
            self.assertTrue(by_id["cofacts:a1"]["source"]["traceable"])
            self.assertFalse(by_id["cofacts:a3"]["source"]["traceable"])
            self.assertEqual(4, len(claims))

            # Verify generated gold works seamlessly with factcircuit_score MCP tool.
            dummy_preds = {
                "schema_version": 1,
                "cases": [
                    {
                        "id": case["id"],
                        "as_of": case["as_of"],
                        "decision": case["truth"],
                        "probabilities": {
                            label: (1.0 if label == case["truth"] else 0.0)
                            for label in ("true", "false", "disputed", "unverifiable")
                        },
                        "source": (
                            {
                                "status": "resolved",
                                "roots": case["source"]["acceptable_root_sets"][0],
                                "edges": case["source"]["valid_edges"],
                            }
                            if case["source"]["traceable"]
                            else {"status": "unresolved", "roots": [], "edges": []}
                        ),
                        "evidence": case["evidence"],
                    }
                    for case in gold["cases"]
                ],
            }
            score_report = execute_tool("factcircuit_score", {"gold": gold, "predictions": dummy_preds})
            self.assertEqual(4, score_report["case_count"])
            self.assertEqual(1.0, score_report["metrics"]["VP"]["value"])
            self.assertEqual(1.0, score_report["metrics"]["SR"]["value"])

    def test_split_by_event_never_splits_same_event(self):
        cases = [
            {"id": f"c{i}", "event_id": f"ev{i // 2}", "as_of": "2026-01-01T00:00:00Z", "truth": "true"}
            for i in range(10)
        ]
        splits = split_by_event(cases, (0.6, 0.2, 0.2), seed=7)
        seen_events: set[str] = set()
        total = 0
        for bucket in splits.values():
            bucket_events = {c["event_id"] for c in bucket}
            self.assertEqual(set(), seen_events & bucket_events)
            seen_events |= bucket_events
            total += len(bucket)
        self.assertEqual(len(cases), total)

    def test_convert_fakenewsnet_rejects_missing_columns(self):
        with tempfile.TemporaryDirectory(prefix="fnn-bad-") as tmp:
            bad = Path(tmp) / "bad.csv"
            _write_csv(bad, ["wrong_col"], [{"wrong_col": "x"}])
            with self.assertRaisesRegex(ValueError, "missing required FakeNewsNet columns"):
                convert_fakenewsnet([(bad, "false", "politifact")])


if __name__ == "__main__":
    unittest.main()
