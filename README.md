# Scrip

Personal daily finance-reading agent running on **GitHub Actions** and **Gemini free tier** (80% India / 20% global, zero-cost, zero external server).

Every morning at **07:00 IST (`01:30 UTC`)**, Scrip fetches curated finance feeds and recent arXiv `q-fin` papers, searches your open learning threads and optional sitemap archive index, ranks a 40-item shortlist, and opens up to **3 GitHub Issues** (**1 deep read + 2 skims**). You read, reply with what you understood and your open questions/gaps, and Scrip saves structured Markdown notes, extracts learning threads, and steers future picks toward what you want to understand next.

## Workflows (`.github/workflows/`)

| Workflow | File | Schedule / Trigger | Purpose |
| --- | --- | --- | --- |
| **Scrip CI** | `ci.yml` | Push / PR on `main`, manual | Runs `ruff check .` and `pytest -v` |
| **Scrip Dry Run** | `dry-run.yml` | Manual | Verifies starter feeds and prints `docs/source-report.md` |
| **Scrip Daily Dry Run** | `daily-dry-run.yml` | Manual | Runs `python -m scrip.daily --dry-run` with zero side effects |
| **Scrip Daily Picks** | `daily.yml` | Daily `30 1 * * *` (07:00 IST) & manual | Expires unread picks, retries pending extractions, creates daily pick issues, commits state |
| **Scrip On Comment** | `on-comment.yml` | `issue_comment` (created, edited) | Owner-only handler for reflection notes, shortcuts, and slash commands |
| **Scrip Index** | `index.yml` | Weekly `0 2 * * 0` (Sun 07:30 IST) & manual | Incremental sitemap indexing (for opt-in sources) and recovery retry for auto-disabled feeds |
| **Scrip On Add Link** | `on-add-link.yml` | `issues` (opened, `add-link` label) | Owner-only handler for `.github/ISSUE_TEMPLATE/add-link.yml` |

## Commands (Comment on Any `scrip` Issue)

Commands must be the **entire** single-line comment (case-insensitive):

- **On open pick issues:**
  - `skip` — closes the issue and marks the item `skipped` in `seen.json` and `stats.json`
  - `later` — adds the item to `queue.json` (cap 50), labels `queued`, and closes the issue
  - `no gaps` — saves a note with `understood_empty: true` and no gaps
  - Or reply with `## Understood` and `## Gaps` sections (or unstructured prose split automatically)
- **On any `scrip` issue (open or closed):**
  - `/resolve t_<n>`, `/drop t_<n>`, `/boost t_<n>` — manage open learning threads in `threads.json`
  - `/promote <item_id> [deep]` — schedule a queued item as a `skim` (default) or `deep` pick on the next daily run
  - `/unqueue <item_id>` — remove an item from `queue.json`
  - `/more <topic>`, `/mute <topic>` — boost (`+0.3` need) or mute a topic in `steering.json` (one active state per topic)
  - `/source add <https feed url> <india|global> <core|trusted|experimental>` — safely validate (HTTPS, port 443, public IPs across all redirect hops, max 40 sources) and append a feed to `sources.yaml`
  - `/source drop <source id>` — disable a source (`enabled: false`, never deletes)
  - `/source tier <source id> <core|trusted|experimental>` — change a source's tier

## Adding Any Link Manually
Open a new issue using the **Add Link** form (`.github/ISSUE_TEMPLATE/add-link.yml`) with an `https://` URL, action (`read` or `queue`), `region`, `kind`, and optional `Understood` / `Gaps`. Scrip fetches metadata politely under `robots.txt` (1 MB cap, full HTML discarded immediately), and either queues it, logs your note immediately, or converts the issue into a `deep` pick.

## Repository Layout

- `profile.yaml` — topics, keyword lists, region mix (`0.80` India / `0.20` global), lane weights, limits, and Gemini model config
- `sources.yaml` — curated feed definitions (`archive.enabled: false` by default per D4)
- `scrip/` — Python 3.11 package (`daily.py`, `candidates.py`, `ranker.py`, `notes.py`, `threads.py`, `expiry.py`, `index.py`, `sources_mgmt.py`, `queue_mgmt.py`, `add_link.py`, `issues.py`, `prompts_pack.py`, `sources/`)
- `notes/` — saved Markdown notes (`YYYY-MM-DD-<slug>.md`)
- `runs/` — daily run logs (`YYYY-MM-DD.log.json`, including `trigger`, `lane_counts`, `threads_searched`, `picks`, and `thread_deep_skipped_low_score`)
- State files: `seen.json`, `stats.json`, `topics.json`, `steering.json`, `source_state.json`, `queue.json`, `threads.json`

## Local Development & Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check .
pytest -v
```

Runtime dependencies (`requirements.txt`): `pyyaml`, `requests`, `feedparser`, `defusedxml`.
