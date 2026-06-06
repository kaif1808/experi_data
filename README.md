# Valdoria Prediction Market — Data Analysis Repository

This repository contains the exported session data and analysis pipeline for the **Valdoria Prediction Market** experiment. It is a companion to the main experiment server repository, which runs the live sessions. Everything here is concerned with **reading and analysing** the data that the experiment produces; there is no server code in this repo.

For the exploratory machine-learning pass over `experiment_2/`, see [`valdoria_ml_analysis.qmd`](valdoria_ml_analysis.qmd). That notebook covers role detection and mispricing, return heterogeneity, trade anomaly detection, strategy consistency, and exploratory causal moderation. It is explicitly framed as exploratory because the current exported sample is only 3 sessions, so the analysis relies on session-held-out evaluation where possible and avoids confirmatory claims.

---

## Experiment Overview

Valdoria is a laboratory prediction-market experiment studying information aggregation under heterogeneous information. Participants trade on binary outcome markets using an **LMSR (Logarithmic Market Scoring Rule)** automated market maker. Across four sequential markets in a session, the information structure varies by stage:

| Stage | Market | Information structure |
|-------|--------|-----------------------|
| 1 | Market 1 | Symmetric baseline — no private signals delivered to anyone |
| 2 | Market 2 | Heterogeneous signals: uninformed, semi-informed (θ = 0.65), insider (θ = 0.85) |
| 3 | Market 3 | Same tiers as Stage 2; some insiders also receive whale endowments |
| 4 | Market 4 | Same tiers as Stage 2 |

Each market runs for **5 rounds** of approximately 90 seconds each. Participants rotate through roles across markets according to a pre-assigned rotation matrix (the `rotation_id` in the sessions table). At session close, the top three participants by total token balance win prizes of €5, €3, and €2 respectively.

A **Holt-Laury 10-row** risk elicitation task is completed before trading begins, providing a CRRA-compatible risk-preference covariate for each participant.

---

## Data Provenance

The CSV files in this repository are exported from the **PostgreSQL database** that backs the experiment server. The database schema is defined in `alembic/versions/00058f3d1f5a_initial_schema.py` in the main repo, managed by SQLAlchemy/Alembic.

There are two export paths:

**Admin panel export** — available at `/admin/sessions/{id}/export.csv` (trades only) and `/admin/sessions/{id}/export.json` (full session JSON). These are the most common export routes during live sessions.

**Analysis pipeline export** — `analysis/export_session_metrics.py` in the main repo reads directly from the database via `analysis/load.py` and writes the full set of tables. This is the source for the CSV files in this repository. To regenerate them for a new session:

```bash
# From the main experiment repo root
python -m analysis.export_session_metrics --session-id <N> --outdir /path/to/this/repo/data/
```

The CSV files reflect the **live pilot data** collected so far. Row counts are approximate and will grow as further sessions are run.

---

## File Manifest

```
data/
├── sessions.csv                 # One row per experimental session
├── participants.csv             # One row per registered participant
├── participants_sessions.csv    # Junction: which participants appeared in which sessions
├── markets.csv                  # One row per market (4 per session)
├── rounds.csv                   # One row per round (5 per market, 20 per session)
├── trades.csv                   # Every trade executed across all sessions
├── signals.csv                  # Every private signal drawn (inc. suppressed Stage-1 signals)
├── market_resolutions.csv       # Resolution outcome for each market
├── market_roles.csv             # Role assignment and final balances per participant per market
├── quiz_attempts.csv            # Comprehension quiz results per participant
├── risk_elicitation.csv         # Holt-Laury responses per participant
├── debrief.csv                  # Post-session debrief survey responses
└── tournament_rankings.csv      # Final tournament standings and prize amounts
```

---

## Data Schema

All timestamps are timezone-aware ISO 8601 strings in UTC (format `YYYY-MM-DD HH:MM:SS.ffffff+00`).

---

### `sessions.csv`

One row per experimental session. This is the top-level grouping unit for all other tables.

| Column | Type | Description |
|--------|------|-------------|
| `id` | integer | Primary key. Referenced as `session_id` in all other tables. |
| `created_at` | timestamp | When the session was created by the admin. |
| `closed_at` | timestamp | When the session was closed (tournament computed). Null if still open. |
| `session_label` | string | Human-readable label assigned by the experimenter, e.g. `S2026-05-29-A`. |
| `rotation_id` | integer | Index (1-indexed) into the pre-computed role-rotation matrix. Determines which participant gets which role in which market. |
| `scenario_order` | string | Comma-separated list of scenario IDs in the order they were run, e.g. `C,A,B,D`. |
| `notes` | string | Free-text notes entered by the experimenter. Often null. |
| `lmsr_b_parameter` | float | The LMSR liquidity parameter `b` used for all markets in this session. Higher values mean less price impact per trade. |
| `show_tournament_payout_screen` | boolean | Whether the debrief screen revealed the tournament payout breakdown to participants. |
| `treated_count` | integer | Number of participants assigned to a non-uninformed role in the treated stages. |

---

### `participants.csv`

One row per participant, across all sessions. Participants are identified by an anonymised ID.

| Column | Type | Description |
|--------|------|-------------|
| `id` | string | Primary key (e.g. `P01`, `P02`). Used as `participant_id` in all other tables. |
| `join_token` | string | One-time join token. Null in exports — tokens are cleared after first use. |
| `external_id` | string | Optional experimenter-supplied external identifier (e.g. a Prolific ID). Null if not used. |
| `created_at` | timestamp | When the participant record was first created. |

---

### `participants_sessions.csv`

Junction table. One row per (participant, session) pair. A participant who appeared in two sessions has two rows.

| Column | Type | Description |
|--------|------|-------------|
| `session_id` | integer | Foreign key → `sessions.id`. |
| `participant_id` | string | Foreign key → `participants.id`. |
| `join_token` | string | Per-session join token. Null in exports after use. |
| `joined_at` | timestamp | When the participant first connected to this session. |
| `flow_step` | string | Last recorded step in the participant flow. One of: `consent`, `instructions`, `quiz`, `risk`, `lobby`, `trading`, `debrief`, `complete`. |

---

### `markets.csv`

One row per market. Each session contains 4 markets (market numbers 1–4) run sequentially.

| Column | Type | Description |
|--------|------|-------------|
| `id` | integer | Primary key. Referenced as `market_id` in downstream tables. |
| `session_id` | integer | Foreign key → `sessions.id`. |
| `market_number` | integer | Position within the session (1–4). Market 1 is always the Stage-1 symmetric baseline. |
| `scenario_id` | string | Single-letter scenario label (`A`, `B`, `C`, or `D`). Identifies the narrative bulletin shown to participants. |
| `true_probability` | float | The true probability of the YES outcome, drawn at market creation. Used as the ground truth for all accuracy metrics. |
| `stage` | integer | Experimental stage (1–4). Determines the signal structure. Stage 1: no signals. Stages 2–4: heterogeneous signals. |
| `b_parameter` | float | The LMSR `b` parameter for this specific market. Normally equals `sessions.lmsr_b_parameter` but may differ if overridden. |
| `q_yes` | float | Cumulative YES-contract holdings in the LMSR at market close. Together with `q_no`, defines the final market price. |
| `q_no` | float | Cumulative NO-contract holdings in the LMSR at market close. |
| `opened_at` | timestamp | When the admin opened this market. |
| `closed_at` | timestamp | When the market was resolved. |
| `is_practice` | boolean | True if this market was a practice round excluded from tournament scoring and primary analysis. |

**Derived quantity:** The LMSR price at any point is `exp(q_yes/b) / (exp(q_yes/b) + exp(q_no/b))`.

---

### `rounds.csv`

One row per trading round. Each market contains 5 rounds.

| Column | Type | Description |
|--------|------|-------------|
| `id` | integer | Primary key. Referenced as `round_id` in trades and signals. |
| `market_id` | integer | Foreign key → `markets.id`. |
| `round_number` | integer | Position within the market (1–5). |
| `opened_at` | timestamp | When the round started. |
| `closed_at` | timestamp | When the round ended (admin-closed or 90-second deadline). |
| `opening_price` | float | LMSR YES-price at the start of the round. |
| `closing_price` | float | LMSR YES-price at the end of the round. |
| `bayesian_benchmark` | float | Server-computed rational benchmark price at round close: the Bayesian posterior `P(YES)` given all signals delivered to informed participants up to this point. Used as the reference price for accuracy and deviation metrics. |

**Note on Stage-1 benchmarks:** In Stage 1 (Market 1), signals are drawn but suppressed (`delivered=False` in `signals.csv`). The `bayesian_benchmark` in rounds for Stage 1 is therefore computed from those drawn-but-suppressed signals, making it a counterfactual benchmark rather than a realised one. This is intentional (see the Stage-1 design note in `VALDORIA_AGENT_BIBLE.md`) and makes the deviation metric directly comparable across all four stages.

---

### `trades.csv`

One row per trade execution. This is the highest-volume table and the primary source for price-path analysis.

| Column | Type | Description |
|--------|------|-------------|
| `id` | integer | Primary key. |
| `round_id` | integer | Foreign key → `rounds.id`. |
| `participant_id` | string | Foreign key → `participants.id`. |
| `direction` | string | `yes` or `no`. The contract type purchased. |
| `quantity` | integer | Number of contracts purchased. Max 20 per submission (enforced server-side). |
| `cost` | float | Token cost of this trade, as computed by the LMSR cost function. |
| `price_before` | float | LMSR YES-price immediately before the trade was applied. |
| `price_after` | float | LMSR YES-price immediately after the trade was applied. |
| `q_yes_after` | float | Market-level cumulative YES holdings after this trade. |
| `q_no_after` | float | Market-level cumulative NO holdings after this trade. |
| `executed_at` | timestamp | Execution timestamp (server time). |

**Joining to markets:** `trades` does not carry a `market_id` directly. Join via `rounds`: `trades.round_id → rounds.id → rounds.market_id`.

---

### `signals.csv`

One row per private signal draw. Every informed participant receives one signal per round; uninformed participants receive none. In Stage 1, signals are drawn for all participants but not delivered.

| Column | Type | Description |
|--------|------|-------------|
| `id` | integer | Primary key. |
| `round_id` | integer | Foreign key → `rounds.id`. |
| `participant_id` | string | Foreign key → `participants.id`. |
| `signal_value` | string | `H` (high, evidence for YES) or `L` (low, evidence for NO). |
| `theta` | float | Signal precision used for this draw. `0.65` = semi-informed tier; `0.85` = insider tier. All Stage-1 draws use `0.65`. |
| `posterior` | float | The participant's Bayesian posterior `P(YES)` after updating on all signals received up to and including this round. |
| `delivered` | boolean | `False` for Stage-1 signals (drawn but suppressed). `True` for all other signals. Only `True` signals were shown to participants. |
| `delivered_at` | timestamp | Timestamp of the draw (not of delivery to the client). |
| `rng_seed` | string | Hex seed used for this draw, keyed on `(session_id, market_id, round_id, participant_id)`. Enables deterministic reproduction of the signal sequence from logs. |

---

### `market_resolutions.csv`

One row per market. Records the final outcome and the random seed used to resolve the market.

| Column | Type | Description |
|--------|------|-------------|
| `market_id` | integer | Foreign key → `markets.id`. |
| `outcome` | integer | `1` if YES occurred; `0` if NO occurred. |
| `resolved_at` | timestamp | When the resolution was committed. |
| `rng_seed` | string | Hex seed used to draw the outcome from `true_probability`. Enables audit of the resolution draw. |

---

### `market_roles.csv`

One row per (participant, market) pair. Records role assignment, endowment, and final balance.

| Column | Type | Description |
|--------|------|-------------|
| `market_id` | integer | Foreign key → `markets.id`. |
| `participant_id` | string | Foreign key → `participants.id`. |
| `role_tier` | string | One of `uninformed`, `semi_informed`, `insider`, `whale_semi`, `whale_insider`. Determines signal precision and endowment. |
| `endowment_tokens` | float | Tokens given to the participant at the start of this market. Standard = 100; whales = 400. |
| `starting_balance` | float | Token balance when the first round opened. Should equal `endowment_tokens` for the first market; includes any carry-forward from earlier markets in later ones. |
| `final_balance` | float | Token balance after the market resolved and payouts were settled. Null if the market is not yet resolved. |
| `yes_held` | float | YES contracts held at market close (before resolution settlement). |
| `no_held` | float | NO contracts held at market close (before resolution settlement). |

**Return computation:** `return_tokens = final_balance - endowment_tokens`. `return_ratio = return_tokens / endowment_tokens`.

---

### `quiz_attempts.csv`

One row per (participant, quiz) pair. Participants must pass the comprehension quiz before entering the lobby.

| Column | Type | Description |
|--------|------|-------------|
| `session_id` | integer | Foreign key → `sessions.id`. |
| `participant_id` | string | Foreign key → `participants.id`. |
| `quiz_name` | string | Quiz identifier. Currently always `comprehension`. |
| `attempts` | integer | Number of attempts before passing (or final attempt if still failed). |
| `final_correct` | boolean | Whether the participant eventually passed. |
| `raw_answers` | string (JSON) | JSON object mapping question IDs to the participant's final submitted answers. Parse with `json.loads()`. |

---

### `risk_elicitation.csv`

One row per participant per session. Contains Holt-Laury 10-row responses.

| Column | Type | Description |
|--------|------|-------------|
| `session_id` | integer | Foreign key → `sessions.id`. |
| `participant_id` | string | Foreign key → `participants.id`. |
| `instrument` | string | Risk instrument used. Currently always `holt_laury_10`. |
| `switch_point` | float | Row at which the participant switched from Option A (safe lottery) to Option B (risky lottery). Range 1–10. Monotone switchers only; non-monotone responses are recorded but flagged. Higher switch point → more risk averse. |
| `raw_choices` | string (JSON) | JSON object mapping row numbers (`"1"`–`"10"`) to `"A"` or `"B"`. Parse with `json.loads()`. |

**CRRA interpretation:** Under expected utility with a CRRA utility function, each switch point corresponds to a range of the relative risk-aversion coefficient `r`. A switch at row 4 corresponds approximately to `r ∈ [0.15, 0.41]` (risk neutral to slightly risk averse); a switch at row 1 indicates strong risk seeking.

---

### `debrief.csv`

One row per participant per session. Post-session survey submitted at the debrief screen.

| Column | Type | Description |
|--------|------|-------------|
| `session_id` | integer | Foreign key → `sessions.id`. |
| `participant_id` | string | Foreign key → `participants.id`. |
| `answers` | string (JSON) | JSON object with free-text and categorical debrief responses. Keys observed include `strategy`, `experimental_economics`, `prediction_market_literature`, `prediction_market_use`. Parse with `json.loads()`. |
| `submitted_at` | timestamp | When the debrief form was submitted. |

---

### `tournament_rankings.csv`

One row per participant per session. Final tournament standings computed at session close.

| Column | Type | Description |
|--------|------|-------------|
| `session_id` | integer | Foreign key → `sessions.id`. |
| `participant_id` | string | Foreign key → `participants.id`. |
| `total_tokens` | float | Sum of `final_balance` across all markets in the session. The tournament ranking criterion. |
| `rank` | integer | Final rank (1 = highest total tokens). Ties use shared-prize mode by default: tied participants share the higher prize, and the next rank is skipped. |
| `prize_eur` | float | Euro prize awarded: 5.0 (rank 1), 3.0 (rank 2), 2.0 (rank 3), 0.0 (rank 4+). |
| `computed_at` | timestamp | When the ranking was computed (session close time). |
| `paid_at` | timestamp | When the experimenter marked payment as confirmed. Null if not yet paid. |

---

## Entity Relationship Summary

```
sessions ──< markets ──< rounds ──< trades
                │               └──< signals
                └──< market_resolutions
                └──< market_roles

sessions ──< participants_sessions >── participants
                │
                ├──< quiz_attempts
                ├──< risk_elicitation
                ├──< debrief
                └──< tournament_rankings
```

The key join path for most analyses is:

```
sessions → markets (via session_id)
         → rounds  (via market_id)
         → trades  (via round_id)
         → signals (via round_id)
```

The role covariate lives in `market_roles` and joins on `(market_id, participant_id)`.

---

## Suggested Join Recipe (pandas)

```python
import pandas as pd
import json

sessions          = pd.read_csv("data/sessions.csv")
markets           = pd.read_csv("data/markets.csv")
rounds            = pd.read_csv("data/rounds.csv")
trades            = pd.read_csv("data/trades.csv")
signals           = pd.read_csv("data/signals.csv")
market_resolutions= pd.read_csv("data/market_resolutions.csv")
market_roles      = pd.read_csv("data/market_roles.csv")
quiz_attempts     = pd.read_csv("data/quiz_attempts.csv")
risk_elicitation  = pd.read_csv("data/risk_elicitation.csv")
debrief           = pd.read_csv("data/debrief.csv")
tournament        = pd.read_csv("data/tournament_rankings.csv")
participants      = pd.read_csv("data/participants.csv")
participant_sessions = pd.read_csv("data/participants_sessions.csv")

# Build a flat trades table with session/market/stage context
trades_full = (
    trades
    .merge(rounds[["id", "market_id", "round_number", "bayesian_benchmark"]],
           left_on="round_id", right_on="id", suffixes=("", "_round"))
    .merge(markets[["id", "session_id", "market_number", "stage",
                    "scenario_id", "true_probability", "b_parameter", "is_practice"]],
           left_on="market_id", right_on="id", suffixes=("", "_market"))
    .merge(market_roles[["market_id", "participant_id", "role_tier",
                          "endowment_tokens", "final_balance"]],
           on=["market_id", "participant_id"], how="left")
)

# Attach risk-aversion covariate
trades_full = trades_full.merge(
    risk_elicitation[["session_id", "participant_id", "switch_point"]],
    on=["session_id", "participant_id"], how="left"
)

# Filter to non-practice markets only
trades_analysis = trades_full[~trades_full["is_practice"]]
```

---

## Primary Outcome Variables

These are the eight variables defined as primary measures in the experiment design. The `analysis/outcomes.py` module in the main repo computes all of them from the data tables above.

| Variable | Definition | Key columns |
|----------|-----------|-------------|
| **Price accuracy** | Absolute deviation of closing price from `true_probability` | `rounds.closing_price`, `markets.true_probability` |
| **Convergence speed** | Earliest round in which price stays within a threshold of `bayesian_benchmark` | `rounds.closing_price`, `rounds.bayesian_benchmark` |
| **Price path deviation** | Mean absolute deviation of closing prices from `bayesian_benchmark` across rounds | `rounds.closing_price`, `rounds.bayesian_benchmark` |
| **Insider returns** | `final_balance − endowment_tokens` for insider-tier participants | `market_roles.final_balance`, `market_roles.endowment_tokens`, `market_roles.role_tier` |
| **Return inequality** | Gini coefficient of `final_balance` across all participants in a market | `market_roles.final_balance` |
| **Trading volume** | Total contracts traded per round | `trades.quantity` |
| **Price impact** | Mean absolute `price_after − price_before` per trade | `trades.price_before`, `trades.price_after` |
| **Information revelation correlation** | Correlation between round-level `closing_price` and `bayesian_benchmark` | `rounds.closing_price`, `rounds.bayesian_benchmark` |

---

## Design Notes for Analysts

**Stage 1 signals are counterfactual.** Rows in `signals.csv` with `delivered = False` were drawn by the server but never shown to participants. They exist so that the Bayesian benchmark in `rounds.bayesian_benchmark` can be computed on equal footing with Stages 2–4. Do not treat these as real information received by participants.

**Role rotation is balanced.** The `rotation_id` in `sessions.csv` indexes a pre-computed matrix that ensures each participant occupies each role tier in at least one market across a session. Within-subject analysis is therefore possible: a participant's behaviour can be compared across their uninformed, semi-informed, and insider markets.

**Tournament rankings are not shown during the session.** Participants see only their own per-market balance in real time. The full ranking is revealed only on the debrief screen. This means tournament incentive effects should be approximately constant across rounds rather than varying with interim rank. A robustness check is available in `analysis/03_robustness.ipynb`: regress `price_path_deviation` on cumulative interim balance position.

**The LMSR b parameter determines price sensitivity.** A larger `b` means more tokens are required to move the price by a given amount. The `lmsr_b_parameter` in `sessions.csv` (and `b_parameter` in `markets.csv`) is the single most important design parameter for comparing liquidity across sessions. Sessions with different `b` values should not be pooled for price-impact analysis without normalisation.

**Holt-Laury switch points above 7 are unusual.** Non-monotone responses (e.g. switching back from B to A) are recorded verbatim in `raw_choices` but the `switch_point` may be unreliable for those participants. Flag them before including in CRRA regressions.

---

## Analysis Notebooks

The `analysis/` folder in the main repo contains three Jupyter notebooks:

| Notebook | Purpose |
|----------|---------|
| `01_pilot_review.ipynb` | Single-session exploratory review: price paths, volume, role distributions |
| `02_main_analysis.ipynb` | Multi-session treatment panel, stage contrasts, tournament robustness check |
| `03_robustness.ipynb` | Sensitivity checks: b-parameter variation, non-monotone Holt-Laury exclusion, Stage-1 benchmark comparison |

---

## Current Data Snapshot

As of the data export in this repository:

| Table | Rows |
|-------|------|
| sessions | 2 |
| participants | 9 |
| participants_sessions | 18 |
| markets | 10 |
| rounds | 42 |
| trades | 3,459 |
| signals | 168 |
| market_resolutions | 8 |
| market_roles | 90 |
| quiz_attempts | 18 |
| risk_elicitation | 18 |
| debrief | 18 |
| tournament_rankings | 18 |

This is the **first main dataset** from the experiment (2 sessions, 9 participants, 3,459 trades). Additional sessions will be appended to these files as data collection continues; the schema will not change.
