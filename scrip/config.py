"""Configuration loader and strict schema validator for profile.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml


class ConfigError(ValueError):
    """Raised when profile.yaml is missing or fails schema validation."""


@dataclass(frozen=True)
class DailyConfig:
    deep_count: int
    skim_count: int
    deep_expiry_days: int
    skim_expiry_days: int


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    lite_model: str
    temperature: float
    daily_call_budget: int


@dataclass(frozen=True)
class LimitsConfig:
    fresh_window_days: int = 7
    fresh_window_relaxed_days: int = 14
    prefilter_size: int = 40
    title_jaccard: float = 0.8
    dedup_window_days: int = 3
    topic_window_days: int = 30
    region_window_days: int = 7
    region_bonus: float = 0.15
    threads_per_run: int = 3
    stale_days: int = 21
    queue_cap: int = 50
    source_failure_limit: int = 5
    fetch_timeout_seconds: int = 15
    max_items_per_feed: int = 50
    index_cap_per_source: int = 5000
    index_cap_total_mb: int = 20
    more_days: int = 7
    mute_days: int = 30
    min_global_in_prefilter: int = 8


@dataclass(frozen=True)
class ProfileConfig:
    owner_github_username: str
    timezone: str
    interests: str
    level: str
    region_mix: dict[str, float]
    topics: list[str]
    topic_keywords: dict[str, list[str]]
    daily: DailyConfig
    lanes: dict[str, float]
    llm: LLMConfig
    allow_paywalled: bool
    max_excerpt_chars: int
    blocked_domains: list[str] = field(default_factory=list)
    blocked_keywords: list[str] = field(default_factory=list)
    arxiv_categories: list[str] = field(default_factory=list)
    limits: LimitsConfig = field(default_factory=LimitsConfig)


_REQUIRED_TOP_KEYS = (
    "owner_github_username",
    "timezone",
    "interests",
    "level",
    "region_mix",
    "topics",
    "topic_keywords",
    "daily",
    "lanes",
    "llm",
    "allow_paywalled",
    "max_excerpt_chars",
    "blocked_domains",
    "blocked_keywords",
    "arxiv_categories",
)

_ALLOWED_TOP_KEYS = frozenset((*_REQUIRED_TOP_KEYS, "limits"))
_REGION_KEYS = ("india", "global")
_DAILY_KEYS = ("deep_count", "skim_count", "deep_expiry_days", "skim_expiry_days")
_LANE_KEYS = ("fresh", "thread", "archive", "research")
_LLM_KEYS = ("provider", "model", "lite_model", "temperature", "daily_call_budget")

_LIMIT_DEFAULTS: dict[str, int | float] = {
    "fresh_window_days": 7,
    "fresh_window_relaxed_days": 14,
    "prefilter_size": 40,
    "title_jaccard": 0.8,
    "dedup_window_days": 3,
    "topic_window_days": 30,
    "region_window_days": 7,
    "region_bonus": 0.15,
    "threads_per_run": 3,
    "stale_days": 21,
    "queue_cap": 50,
    "source_failure_limit": 5,
    "fetch_timeout_seconds": 15,
    "max_items_per_feed": 50,
    "index_cap_per_source": 5000,
    "index_cap_total_mb": 20,
    "more_days": 7,
    "mute_days": 30,
    "min_global_in_prefilter": 8,
}

def _reject_unknown_keys(
    data: dict[str, Any], allowed: set[str] | frozenset[str], ctx: str
) -> None:
    for key in data:
        if key not in allowed:
            raise ConfigError(f"{ctx}: unknown key '{key}'")


def _require_non_empty_str(data: dict[str, Any], key: str, ctx: str) -> str:
    val = data.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ConfigError(f"{ctx}: '{key}' must be a non-empty string")
    return val.strip()


def _require_str_list(
    data: dict[str, Any], key: str, ctx: str, *, allow_empty: bool = False
) -> list[str]:
    val = data.get(key)
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        raise ConfigError(f"{ctx}: '{key}' must be a list of non-empty strings")
    if not allow_empty and len(val) == 0:
        raise ConfigError(f"{ctx}: '{key}' must not be empty")
    return [x.strip() for x in val]


def _require_positive_int(data: dict[str, Any], key: str, ctx: str) -> int:
    val = data.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ConfigError(f"{ctx}: '{key}' must be a positive integer")
    return val


def _require_number(data: dict[str, Any], key: str, ctx: str) -> float:
    val = data.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConfigError(f"{ctx}: '{key}' must be a number")
    return float(val)


def _validate_weights(
    raw: Any, expected_keys: tuple[str, ...], ctx: str
) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise ConfigError(f"{ctx}: must be a mapping")
    _reject_unknown_keys(raw, set(expected_keys), ctx)
    weights: dict[str, float] = {}
    for key in expected_keys:
        if key not in raw:
            raise ConfigError(f"{ctx}: missing required key '{key}'")
        val = _require_number(raw, key, ctx)
        if val < 0.0 or val > 1.0:
            raise ConfigError(f"{ctx}: '{key}' must be between 0.0 and 1.0")
        weights[key] = val
    total = sum(weights.values())
    if abs(total - 1.0) > 0.001:
        raise ConfigError(f"{ctx}: weights must sum to 1.0 within 0.001 (got {total:.4f})")
    return weights


def _validate_limits(raw: Any, ctx: str) -> LimitsConfig:
    if raw is None:
        return LimitsConfig()
    if not isinstance(raw, dict):
        raise ConfigError(f"{ctx}: 'limits' must be a mapping")
    _reject_unknown_keys(raw, set(_LIMIT_DEFAULTS), f"{ctx} limits")

    parsed: dict[str, int | float] = {}
    for key, default in _LIMIT_DEFAULTS.items():
        if key not in raw:
            parsed[key] = default
            continue
        if key == "title_jaccard":
            val = _require_number(raw, key, f"{ctx} limits")
            if not (0.0 < val <= 1.0):
                raise ConfigError(f"{ctx} limits: '{key}' must satisfy 0.0 < value <= 1.0")
            parsed[key] = val
        elif key == "region_bonus":
            val = _require_number(raw, key, f"{ctx} limits")
            if not (0.0 <= val <= 1.0):
                raise ConfigError(f"{ctx} limits: '{key}' must satisfy 0.0 <= value <= 1.0")
            parsed[key] = val
        else:
            parsed[key] = _require_positive_int(raw, key, f"{ctx} limits")

    return LimitsConfig(**parsed)  # type: ignore[arg-type]


def load_profile(path: str | Path = "profile.yaml") -> ProfileConfig:
    """Load and strictly validate profile.yaml, raising ConfigError on any violation."""
    profile_path = Path(path)
    ctx = str(profile_path)
    if not profile_path.exists():
        raise ConfigError(f"Config file not found: {profile_path}")

    try:
        raw = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {profile_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"{ctx}: top-level value must be a mapping")

    _reject_unknown_keys(raw, _ALLOWED_TOP_KEYS, ctx)
    for key in _REQUIRED_TOP_KEYS:
        if key not in raw:
            raise ConfigError(f"{ctx}: missing required key '{key}'")

    owner = _require_non_empty_str(raw, "owner_github_username", ctx)
    tz_name = _require_non_empty_str(raw, "timezone", ctx)
    try:
        ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise ConfigError(f"{ctx}: invalid IANA timezone '{tz_name}' for 'timezone'") from exc

    interests = _require_non_empty_str(raw, "interests", ctx)
    level = _require_non_empty_str(raw, "level", ctx)
    region_mix = _validate_weights(raw["region_mix"], _REGION_KEYS, f"{ctx} region_mix")

    topics = _require_str_list(raw, "topics", ctx)
    if len(set(topics)) != len(topics):
        raise ConfigError(f"{ctx}: 'topics' must not contain duplicates")

    tk_raw = raw["topic_keywords"]
    if not isinstance(tk_raw, dict):
        raise ConfigError(f"{ctx}: 'topic_keywords' must be a mapping")
    _reject_unknown_keys(tk_raw, set(topics), f"{ctx} topic_keywords")
    topic_keywords: dict[str, list[str]] = {}
    for topic in topics:
        if topic not in tk_raw:
            raise ConfigError(f"{ctx} topic_keywords: missing keyword list for '{topic}'")
        topic_keywords[topic] = _require_str_list(tk_raw, topic, f"{ctx} topic_keywords")

    daily_raw = raw["daily"]
    if not isinstance(daily_raw, dict):
        raise ConfigError(f"{ctx}: 'daily' must be a mapping")
    _reject_unknown_keys(daily_raw, set(_DAILY_KEYS), f"{ctx} daily")
    for key in _DAILY_KEYS:
        if key not in daily_raw:
            raise ConfigError(f"{ctx} daily: missing required key '{key}'")
    daily = DailyConfig(
        deep_count=_require_positive_int(daily_raw, "deep_count", f"{ctx} daily"),
        skim_count=_require_positive_int(daily_raw, "skim_count", f"{ctx} daily"),
        deep_expiry_days=_require_positive_int(daily_raw, "deep_expiry_days", f"{ctx} daily"),
        skim_expiry_days=_require_positive_int(daily_raw, "skim_expiry_days", f"{ctx} daily"),
    )

    lanes = _validate_weights(raw["lanes"], _LANE_KEYS, f"{ctx} lanes")

    llm_raw = raw["llm"]
    if not isinstance(llm_raw, dict):
        raise ConfigError(f"{ctx}: 'llm' must be a mapping")
    _reject_unknown_keys(llm_raw, set(_LLM_KEYS), f"{ctx} llm")
    for key in _LLM_KEYS:
        if key not in llm_raw:
            raise ConfigError(f"{ctx} llm: missing required key '{key}'")
    provider = _require_non_empty_str(llm_raw, "provider", f"{ctx} llm")
    if provider != "gemini":
        raise ConfigError(f"{ctx} llm: 'provider' must be 'gemini' (got '{provider}')")
    model = _require_non_empty_str(llm_raw, "model", f"{ctx} llm")
    lite_model = _require_non_empty_str(llm_raw, "lite_model", f"{ctx} llm")
    temperature = _require_number(llm_raw, "temperature", f"{ctx} llm")
    if not (0.0 <= temperature <= 2.0):
        raise ConfigError(f"{ctx} llm: 'temperature' must be between 0.0 and 2.0")
    daily_call_budget = _require_positive_int(llm_raw, "daily_call_budget", f"{ctx} llm")
    llm = LLMConfig(
        provider=provider,
        model=model,
        lite_model=lite_model,
        temperature=temperature,
        daily_call_budget=daily_call_budget,
    )

    allow_paywalled = raw["allow_paywalled"]
    if not isinstance(allow_paywalled, bool):
        raise ConfigError(f"{ctx}: 'allow_paywalled' must be a boolean")

    max_excerpt_chars = raw["max_excerpt_chars"]
    if (
        isinstance(max_excerpt_chars, bool)
        or not isinstance(max_excerpt_chars, int)
        or not (100 <= max_excerpt_chars <= 2000)
    ):
        raise ConfigError(f"{ctx}: 'max_excerpt_chars' must be an integer between 100 and 2000")

    blocked_domains = _require_str_list(raw, "blocked_domains", ctx, allow_empty=True)
    blocked_keywords = _require_str_list(raw, "blocked_keywords", ctx, allow_empty=True)
    arxiv_categories = _require_str_list(raw, "arxiv_categories", ctx)
    for cat in arxiv_categories:
        if not cat.startswith("q-fin."):
            raise ConfigError(
                f"{ctx}: 'arxiv_categories' entry '{cat}' must start with 'q-fin.'"
            )

    limits = _validate_limits(raw.get("limits"), ctx) if "limits" in raw else LimitsConfig()

    return ProfileConfig(
        owner_github_username=owner,
        timezone=tz_name,
        interests=interests,
        level=level,
        region_mix=region_mix,
        topics=topics,
        topic_keywords=topic_keywords,
        daily=daily,
        lanes=lanes,
        llm=llm,
        allow_paywalled=allow_paywalled,
        max_excerpt_chars=max_excerpt_chars,
        blocked_domains=blocked_domains,
        blocked_keywords=blocked_keywords,
        arxiv_categories=arxiv_categories,
        limits=limits,
    )


def _is_valid_source_id(val: str) -> bool:
    return bool(val) and all(c in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in val)


@dataclass(frozen=True)
class ArchiveConfig:
    enabled: bool
    type: str
    url: str | None


@dataclass(frozen=True)
class SourceConfig:
    id: str
    name: str
    homepage: str
    feed_url: str | None
    region: str
    tier: str
    default_kind: str
    kind_mode: str
    access: str
    topic_hints: list[str]
    archive: ArchiveConfig
    enabled: bool


_SOURCE_KEYS = frozenset(
    (
        "id",
        "name",
        "homepage",
        "feed_url",
        "region",
        "tier",
        "default_kind",
        "kind_mode",
        "access",
        "topic_hints",
        "archive",
        "enabled",
    )
)
_ARCHIVE_KEYS = frozenset(("enabled", "type", "url"))
_VALID_REGIONS = frozenset(("india", "global"))
_VALID_TIERS = frozenset(("core", "trusted", "experimental"))
_VALID_KINDS = frozenset(("news", "analysis", "explainer", "research", "story"))
_VALID_KIND_MODES = frozenset(("fixed", "auto"))
_VALID_ACCESS = frozenset(("free", "metered", "paywalled", "unknown"))
_VALID_ARCHIVE_TYPES = frozenset(("sitemap", "archive_page", "none"))


def _require_https_url(val: Any, key: str, ctx: str, *, allow_null: bool = False) -> str | None:
    if val is None and allow_null:
        return None
    if not isinstance(val, str) or not val.startswith("https://") or len(val) <= len("https://"):
        raise ConfigError(f"{ctx}: '{key}' must be an https URL")
    return val.strip()


def load_sources(
    path: str | Path = "sources.yaml",
    allowed_topics: list[str] | None = None,
) -> list[SourceConfig]:
    """Load and strictly validate sources.yaml per B6.2 and B17 R5."""
    src_path = Path(path)
    ctx = str(src_path)
    if not src_path.exists():
        raise ConfigError(f"Sources file not found: {src_path}")

    try:
        raw = yaml.safe_load(src_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {src_path}: {exc}") from exc

    if not isinstance(raw, list):
        raise ConfigError(f"{ctx}: top-level value must be a list")

    seen_ids: set[str] = set()
    allowed_topic_set = set(allowed_topics) if allowed_topics is not None else None
    sources: list[SourceConfig] = []

    for idx, entry in enumerate(raw):
        ectx = f"{ctx}[{idx}]"
        if not isinstance(entry, dict):
            raise ConfigError(f"{ectx}: each source must be a mapping")
        _reject_unknown_keys(entry, _SOURCE_KEYS, ectx)
        for key in _SOURCE_KEYS:
            if key not in entry:
                raise ConfigError(f"{ectx}: missing required key '{key}'")

        sid = _require_non_empty_str(entry, "id", ectx)
        if not _is_valid_source_id(sid):
            raise ConfigError(
                f"{ectx}: 'id' must contain only lowercase letters, digits, and hyphens"
            )
        if sid in seen_ids:
            raise ConfigError(f"{ectx}: duplicate source 'id' '{sid}'")
        seen_ids.add(sid)

        name = _require_non_empty_str(entry, "name", ectx)
        homepage = _require_https_url(entry["homepage"], "homepage", ectx)
        assert homepage is not None
        feed_url = _require_https_url(entry["feed_url"], "feed_url", ectx, allow_null=True)

        region = _require_non_empty_str(entry, "region", ectx)
        if region not in _VALID_REGIONS:
            raise ConfigError(f"{ectx}: invalid 'region' '{region}'")

        tier = _require_non_empty_str(entry, "tier", ectx)
        if tier not in _VALID_TIERS:
            raise ConfigError(f"{ectx}: invalid 'tier' '{tier}'")

        default_kind = _require_non_empty_str(entry, "default_kind", ectx)
        if default_kind not in _VALID_KINDS:
            raise ConfigError(f"{ectx}: invalid 'default_kind' '{default_kind}'")

        kind_mode = _require_non_empty_str(entry, "kind_mode", ectx)
        if kind_mode not in _VALID_KIND_MODES:
            raise ConfigError(f"{ectx}: invalid 'kind_mode' '{kind_mode}'")

        access = _require_non_empty_str(entry, "access", ectx)
        if access not in _VALID_ACCESS:
            raise ConfigError(f"{ectx}: invalid 'access' '{access}'")

        topic_hints = _require_str_list(entry, "topic_hints", ectx, allow_empty=True)
        if allowed_topic_set is not None:
            for th in topic_hints:
                if th not in allowed_topic_set:
                    raise ConfigError(f"{ectx}: unknown topic '{th}' in 'topic_hints'")

        arch_raw = entry["archive"]
        actx = f"{ectx}.archive"
        if not isinstance(arch_raw, dict):
            raise ConfigError(f"{actx}: 'archive' must be a mapping")
        _reject_unknown_keys(arch_raw, _ARCHIVE_KEYS, actx)
        for key in _ARCHIVE_KEYS:
            if key not in arch_raw:
                raise ConfigError(f"{actx}: missing required key '{key}'")
        if not isinstance(arch_raw["enabled"], bool):
            raise ConfigError(f"{actx}: 'enabled' must be a boolean")
        arch_type = _require_non_empty_str(arch_raw, "type", actx)
        if arch_type not in _VALID_ARCHIVE_TYPES:
            raise ConfigError(f"{actx}: invalid 'type' '{arch_type}'")
        arch_url = _require_https_url(arch_raw["url"], "url", actx, allow_null=True)
        archive = ArchiveConfig(enabled=arch_raw["enabled"], type=arch_type, url=arch_url)

        enabled = entry["enabled"]
        if not isinstance(enabled, bool):
            raise ConfigError(f"{ectx}: 'enabled' must be a boolean")
        if feed_url is None and enabled:
            raise ConfigError(f"{ectx}: 'enabled' must be false when 'feed_url' is null")

        sources.append(
            SourceConfig(
                id=sid,
                name=name,
                homepage=homepage,
                feed_url=feed_url,
                region=region,
                tier=tier,
                default_kind=default_kind,
                kind_mode=kind_mode,
                access=access,
                topic_hints=topic_hints,
                archive=archive,
                enabled=enabled,
            )
        )

    return sources
