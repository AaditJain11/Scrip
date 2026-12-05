"""Tests for scrip.config strict schema validation (B6.1 and B17 R5)."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from typing import Any

import yaml

from scrip.config import ConfigError, load_profile, load_sources

REPO_PROFILE = Path(__file__).resolve().parent.parent / "profile.yaml"


def _base_profile() -> dict[str, Any]:
    return yaml.safe_load(REPO_PROFILE.read_text(encoding="utf-8"))


def _write_and_load(data: dict[str, Any]) -> Any:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "profile.yaml"
        p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return load_profile(p)


class TestConfig(unittest.TestCase):
    def test_load_repo_profile_yaml(self) -> None:
        cfg = load_profile(REPO_PROFILE)
        self.assertEqual(cfg.owner_github_username, "AaditJain11")
        self.assertEqual(cfg.timezone, "Asia/Kolkata")
        self.assertEqual(cfg.llm.provider, "gemini")
        self.assertEqual(cfg.llm.model, "gemini-3.8-flash")
        self.assertEqual(cfg.llm.lite_model, "gemini-3.5-flash-lite")
        self.assertEqual(cfg.llm.temperature, 0.2)
        self.assertEqual(cfg.llm.daily_call_budget, 25)
        self.assertEqual(cfg.region_mix, {"india": 0.8, "global": 0.2})
        self.assertEqual(len(cfg.topics), 13)
        self.assertFalse(cfg.allow_paywalled)
        self.assertEqual(cfg.max_excerpt_chars, 600)
        self.assertEqual(cfg.limits.prefilter_size, 40)
        self.assertEqual(cfg.limits.min_global_in_prefilter, 8)
        self.assertTrue(all(c.startswith("q-fin.") for c in cfg.arxiv_categories))

    def test_missing_file_raises_config_error(self) -> None:
        with self.assertRaises(ConfigError):
            load_profile("/nonexistent/profile.yaml")

    def test_omitted_limits_uses_defaults(self) -> None:
        data = _base_profile()
        del data["limits"]
        cfg = _write_and_load(data)
        self.assertEqual(cfg.limits.fresh_window_days, 7)
        self.assertEqual(cfg.limits.title_jaccard, 0.8)
        self.assertEqual(cfg.limits.region_bonus, 0.15)
        self.assertEqual(cfg.limits.min_global_in_prefilter, 8)

    def test_invalid_timezone_raises(self) -> None:
        data = _base_profile()
        data["timezone"] = "Mars/Olympus"
        with self.assertRaisesRegex(ConfigError, "timezone"):
            _write_and_load(data)

    def test_region_mix_must_sum_to_one(self) -> None:
        data = _base_profile()
        data["region_mix"] = {"india": 0.7, "global": 0.2}
        with self.assertRaisesRegex(ConfigError, "region_mix"):
            _write_and_load(data)

    def test_lanes_must_sum_to_one(self) -> None:
        data = _base_profile()
        data["lanes"] = {"fresh": 0.5, "thread": 0.3, "archive": 0.2, "research": 0.2}
        with self.assertRaisesRegex(ConfigError, "lanes"):
            _write_and_load(data)

    def test_missing_topic_keywords_raises(self) -> None:
        data = _base_profile()
        del data["topic_keywords"]["macro-economy"]
        with self.assertRaisesRegex(ConfigError, "macro-economy"):
            _write_and_load(data)

    def test_non_qfin_arxiv_category_raises(self) -> None:
        data = _base_profile()
        data["arxiv_categories"] = ["q-fin.ST", "cs.LG"]
        with self.assertRaisesRegex(ConfigError, "arxiv_categories"):
            _write_and_load(data)

    def test_strict_llm_and_excerpt_bounds(self) -> None:
        bad_provider = _base_profile()
        bad_provider["llm"]["provider"] = "openai"
        with self.assertRaisesRegex(ConfigError, "provider"):
            _write_and_load(bad_provider)

        bad_temp = _base_profile()
        bad_temp["llm"]["temperature"] = 2.5
        with self.assertRaisesRegex(ConfigError, "temperature"):
            _write_and_load(bad_temp)

        bad_budget = _base_profile()
        bad_budget["llm"]["daily_call_budget"] = 0
        with self.assertRaisesRegex(ConfigError, "daily_call_budget"):
            _write_and_load(bad_budget)

        bad_excerpt = _base_profile()
        bad_excerpt["max_excerpt_chars"] = 50
        with self.assertRaisesRegex(ConfigError, "max_excerpt_chars"):
            _write_and_load(bad_excerpt)

    def test_strict_limits_bounds(self) -> None:
        bad_jaccard = _base_profile()
        bad_jaccard["limits"]["title_jaccard"] = 0.0
        with self.assertRaisesRegex(ConfigError, "title_jaccard"):
            _write_and_load(bad_jaccard)

        bad_bonus = _base_profile()
        bad_bonus["limits"]["region_bonus"] = 1.5
        with self.assertRaisesRegex(ConfigError, "region_bonus"):
            _write_and_load(bad_bonus)

        bad_int = _base_profile()
        bad_int["limits"]["queue_cap"] = 0
        with self.assertRaisesRegex(ConfigError, "queue_cap"):
            _write_and_load(bad_int)

    def test_unknown_key_rejected_at_every_level(self) -> None:
        base = _base_profile()

        top = copy.deepcopy(base)
        top["unexpected_top"] = 1
        with self.assertRaisesRegex(ConfigError, "unexpected_top"):
            _write_and_load(top)

        daily = copy.deepcopy(base)
        daily["daily"]["extra_daily"] = 1
        with self.assertRaisesRegex(ConfigError, "extra_daily"):
            _write_and_load(daily)

        llm = copy.deepcopy(base)
        llm["llm"]["extra_llm"] = True
        with self.assertRaisesRegex(ConfigError, "extra_llm"):
            _write_and_load(llm)

        limits = copy.deepcopy(base)
        limits["limits"]["extra_limit"] = 10
        with self.assertRaisesRegex(ConfigError, "extra_limit"):
            _write_and_load(limits)

        tk = copy.deepcopy(base)
        tk["topic_keywords"]["crypto"] = ["bitcoin"]
        with self.assertRaisesRegex(ConfigError, "crypto"):
            _write_and_load(tk)

    def test_daily_counts_must_be_positive_integers(self) -> None:
        data = _base_profile()
        data["daily"]["deep_count"] = 0
        with self.assertRaisesRegex(ConfigError, "deep_count"):
            _write_and_load(data)


    def test_load_repo_sources_yaml(self) -> None:
        cfg = load_profile(REPO_PROFILE)
        sources = load_sources(
            Path(__file__).resolve().parent.parent / "sources.yaml",
            allowed_topics=cfg.topics,
        )
        self.assertGreaterEqual(len(sources), 11)
        self.assertLessEqual(len(sources), 40)
        by_id = {s.id: s for s in sources}
        self.assertEqual(by_id["daily-brief"].feed_url, "https://thedailybrief.zerodha.com/feed")
        self.assertEqual(by_id["varsity"].feed_url, "https://zerodha.com/varsity/feed/")
        self.assertGreaterEqual(sum(1 for s in sources if s.enabled), 1)
        self.assertIsNone(by_id["rbi"].feed_url)
        self.assertTrue(all(not s.archive.enabled for s in sources))

    def test_source_enabled_with_null_feed_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sources.yaml"
            p.write_text(
                yaml.safe_dump(
                    [
                        {
                            "id": "bad-src",
                            "name": "Bad",
                            "homepage": "https://example.com",
                            "feed_url": None,
                            "region": "india",
                            "tier": "core",
                            "default_kind": "analysis",
                            "kind_mode": "fixed",
                            "access": "free",
                            "topic_hints": [],
                            "archive": {"enabled": False, "type": "none", "url": None},
                            "enabled": True,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ConfigError, "enabled"):
                load_sources(p)

    def test_source_unknown_key_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sources.yaml"
            p.write_text(
                yaml.safe_dump(
                    [
                        {
                            "id": "bad-src",
                            "name": "Bad",
                            "homepage": "https://example.com",
                            "feed_url": "https://example.com/feed",
                            "region": "india",
                            "tier": "core",
                            "default_kind": "analysis",
                            "kind_mode": "fixed",
                            "access": "free",
                            "topic_hints": [],
                            "archive": {"enabled": False, "type": "none", "url": None},
                            "enabled": False,
                            "typo_key": 123,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ConfigError, "typo_key"):
                load_sources(p)


if __name__ == "__main__":
    unittest.main()
