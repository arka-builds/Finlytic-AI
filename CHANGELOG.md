# Changelog

## 2026-11-30 — Finlytic AI 2.2 cleanup and packaging fixes

- Removed the stale `app_final_polished.py` application copy; `app.py` remains the sole Streamlit entry point.
- Removed the misspelled, outdated `architechture.md`; `architecture.md` is the canonical architecture document.
- Kept `data/transactions.csv` and `data/budgets.csv` as bundled synthetic demo seed data so fresh accounts can be populated from a clean clone.
- Changed `FINLYTIC_SHOW_RESET_CODE` to `false` by default; enable it only for a local demo when no email delivery is configured.
- Updated repository badge and clone links to the canonical `arka-builds/Finlytic-AI` URL.

## UI/UX overhaul

- **Structure:** page code moved from `app.py` into `src/ui/` (`auth_view`, `transactions_view`, `budget_view`, `advisor_view`, `chat_view`, `knowledge_view`, `anomaly_view`, shared `components`). `app.py` keeps routing and the rule-based chat helpers.
- **Login / registration:** compact layout with a finance illustration, inline field-level validation, live password-strength meter with checklist (the built-in eye icon toggles visibility).
- **Dashboard:** new presets (7 days, this/last month), wrapping period pills, equal-height KPI cards, key-insight cards, income/expense/savings strip, clearer tooltips, axis titles and legends, forecast likely range (± MAE) with a confidence label.
- **Transactions:** pagination, sorting, row selection with clear Edit/Delete buttons, delete confirmation (now HTML-escaped), active-filter chips, empty states, flash messages.
- **Budget:** progress bars, distinct Safe / Warning / Exceeded badges (icon + label + colour), remaining amounts, budget-vs-actual and usage charts, friendlier create/edit/delete forms.
- **Finance Chat:** user vs AI message styling, suggested-question buttons, typing indicator, citation cards with relevance, clickable `[n]` citations, history panel with "ask again", confirmed clear.
- **AI Advisor:** priority-labelled recommendation cards, warnings up top, rule-based insights and AI-generated recommendations in separate tabs, long responses collapse.
- **Knowledge Base (new page):** search the RAG index, see retrieved passages with relevance, no-result state, topics list.
- **Anomaly Detection:** severity (High / Medium / Low), plain-language reason per transaction, timeline highlighting flagged points.
- **Navigation / responsive:** grouped sidebar sections, consistent page headers, tablet/phone rules, no chart overflow.
- **CSS:** added styles for classes that were used but undefined (`ui-card`, `section-head`, `hero-kicker`, ...).
- **Tests:** 18 new tests; three source-text tests now read the moved view files.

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
