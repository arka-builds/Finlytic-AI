# Changelog

## 2026-11-28 — Interactive dashboard

### Added
- `src/dashboard_ui.py`: the Dashboard page is now fully interactive.
  - Filter bar (period presets, custom range, category multiselect, reset) that drives every card and chart.
  - KPI cards with period-over-period deltas, sparklines and hover effects.
  - Cash-flow chart with bar/line/area toggle, daily/weekly/monthly granularity, range buttons and a cumulative-net overlay.
  - Category chips + donut: pick a category to pull its slice out and open a drill-down (metrics, monthly chart, top transactions).
  - Tabs: Categories (ranked bars, click-to-zoom treemap), Trends (rolling average with range slider, weekday x week heatmap), Forecast & health (prediction gauge).
- `tests/test_dashboard_ui.py` (7 tests) and new screenshots in `docs/screenshots/`.

### Fixed
- `.streamlit` was an empty file instead of a directory, which crashed `streamlit run`; it is now a folder holding `config.toml` (dark theme + `fileWatcherType`).
- Dashboard "Savings" used `abs(income - expenses)`, so a deficit displayed as positive savings. It now shows the true net and switches to "NET DEFICIT".
- Many dashboard classes (`mini-card`, `prediction-card`, `health-card`, ...) had no CSS; styles added to `assets/styles.css`.

## 2026-11-26 — AI engineering upgrade

### Added
- Tool-calling agent (`src/agent.py`): 8 validated tools, offline planner, OpenAI function-calling loop, guardrails, visible tool trace in the chat UI (agent mode on by default).
- Hybrid retrieval: BM25 + dense/TF-IDF fused with reciprocal rank fusion, per-ranker relevance gates, per-ranker scores in results.
- Numbered citations and a Sources footer for RAG answers.
- Retrieval evaluation (`evals/`, `docs/RAG_EVAL.md`): 36 labelled questions, hit@k, MRR, off-topic rejection.
- 24 new tests (62 total), including a scripted fake OpenAI client and a retrieval quality floor.

## 2026-11-25 — Portfolio polish

### Fixed
- **Budget page compared monthly limits with lifetime spending.** It now has a month selector and uses that month's spending.
- Mock LLM replies for needs-vs-wants and savings rate showed literal `\n` sequences.
- Chat applied a hidden 0.40 relevance filter by regex-parsing a formatted string, which starved the TF-IDF fallback. Retrieval now returns structured results with per-mode thresholds.
- Logged-in name/email are HTML-escaped in sidebar markup.
- Branding unified to "Finlytic AI".

### Security
- PBKDF2 raised to 600,000 iterations with a versioned format; old hashes verify and upgrade on login.
- Password-reset codes are hashed, with a 5-attempt limit; on-screen display is configurable.

### Added
- Naive-baseline comparison for the expense forecast.
- Regenerated, seeded demo dataset; demo dates re-based to today on seeding.
- `FINLYTIC_DATA_DIR`, Dockerfile, GitHub Actions CI, MIT license, screenshots, interview guide.
- End-to-end Streamlit smoke test and tests for the above (38 total).

### Changed
- CSS moved to `assets/styles.css`; data access moved to `src/repository.py`.
- Dark theme set in `.streamlit/config.toml`; deprecated `use_container_width` replaced (Streamlit ≥ 1.50).
- README rewritten to describe only features that exist.

### Removed
- `app_final_polished.py` (stale UI copy), the broken terminal CLI and its helpers, legacy `finance.db` code, scratch scripts, committed caches, `AUDIT_REPORT.md` (folded into this log).

## Earlier
Reliability and audit work: user-scoped databases, budget CRUD, daily forecast aggregation, multi-feature anomaly detection, TF-IDF retrieval fallback, mock-mode disclosure.
