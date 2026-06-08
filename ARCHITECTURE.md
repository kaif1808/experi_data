# Valdoria Prediction Market — Full Architecture

## Overview

Valdoria is an **experimental economics platform** implementing a multi-round prediction market experiment. Core purpose: orchestrate trading sessions where participants trade on uncertain outcomes (YES/NO binary events) using an LMSR (Logarithmic Market Scoring Rule) market maker, with information access determined by role-based Bayesian signal delivery.

Participants trade through a real-time WebSocket interface, prices update continuously as holdings shift, and outcomes resolve based on groundtruth probabilities set by experiment design. Platform supports multiple sessions concurrently, role rotation across markets, and tournament ranking with final payouts.

---

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                        CLIENT (React 18)                           │
│  ┌─────────────┬──────────────┬────────────┬──────────────┐        │
│  │ ParticipantFlow │ TradingScreen │ Lobby  │ AdminPanel   │        │
│  └────────┬────┴──────┬───────┴───────┬────┴──────┬───────┘        │
│           └────────┬──────────────────┬─────────┬──────────┘        │
│                    │ Socket.io Client │ Cookies │ HTTPS             │
└────────────────────┼──────────────────┼─────────┼──────────────────┘
                     │                  │         │
                     ▼                  ▼         ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    SERVER (FastAPI + Socket.io)                    │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  API Routes:                                                │  │
│  │  ├─ POST /auth/join (one-time token → session cookie)      │  │
│  │  ├─ POST /participant-flow (consent, quiz, debrief)        │  │
│  │  ├─ GET  /admin/sessions (list, create)                    │  │
│  │  ├─ POST /admin/sessions/{id}/market/start                 │  │
│  │  ├─ POST /admin/sessions/{id}/round/start                  │  │
│  │  ├─ GET  /fetch_market (snapshot prices, holdings)         │  │
│  │  └─ POST /emergency/* (force close round/market/session)   │  │
│  └──────────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  Socket.io Events (Bidirectional):                          │  │
│  │  Client → Server:                                           │  │
│  │    ├─ /trade (submit order)                                 │  │
│  │    └─ (custom event handlers)                               │  │
│  │  Server → Client (broadcast):                               │  │
│  │    ├─ price_update (per-round)                              │  │
│  │    ├─ round_started (deadline, bulletin)                    │  │
│  │    ├─ market_outcome_public (outcome + true_prob)           │  │
│  │  Server → Client (private/roomed):                          │  │
│  │    ├─ market_resolved (payout, balance, PnL)               │  │
│  │    ├─ intelligence_alert (posterior signal)                 │  │
│  │    └─ debrief_ready                                         │  │
│  └──────────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  Core Subsystems:                                            │  │
│  │  ├─ Orchestrator (session/market/round state machine)       │  │
│  │  ├─ LMSR Engine (price discovery, liquidity)                │  │
│  │  ├─ Bayesian Signal Generation (theta-based posterior)      │  │
│  │  ├─ Role Rotation (treated vs control, endowments)          │  │
│  │  └─ Scenarios (narrative bulletins, no actionable prob)     │  │
│  └──────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│               PostgreSQL / SQLite (Persistent State)                │
│  Tables:                                                            │
│  ├─ sessions, participants, participant_sessions                   │
│  ├─ markets, market_roles, rounds, trades                          │
│  ├─ signals, market_resolutions                                    │
│  ├─ debrief_responses, quiz_attempts, risk_elicitations            │
│  ├─ admin_actions (audit trail)                                    │
│  └─ tournament_rankings (final payouts)                            │
└─────────────────────────────────────────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
    Analysis        Calibration         ABM
    (outcomes.py)   (validators)      (identification)
```

---

## Core Subsystems

### 1. Orchestrator (`server/orchestrator.py`)

**Role:** Session & round state machine. Routes transitions between market phases, enforces deadlines, resolves outcomes, computes tournaments.

**State Machine:**
```
idle
  ↓ [start_session()]
session_open
  ├─ [restore_from_db() on startup]
  ├─ [start_market()]
  │    ↓
  │  market_open
  │    ├─ [start_round()]
  │    │    ↓
  │    │  round_open (90s deadline)
  │    │    ├─ [trades accumulate]
  │    │    ├─ [price_update broadcast every ~100ms]
  │    │    └─ [round_deadline triggers end]
  │    │      ↓
  │    │  round_closed
  │    │    ├─ [volume computed]
  │    │    ├─ [next round or market_resolve]
  │    │
  │    └─ [market_resolve()]
  │         ├─ [outcome sampled from Bernoulli(true_prob)]
  │         ├─ [payouts computed: yes_held * outcome + no_held * (1-outcome)]
  │         ├─ [balances updated]
  │         ├─ [market_outcome_public broadcast]
  │         ├─ [market_resolved per-participant]
  │         └─ [next market or session_resolve]
  │
  └─ [session_resolve()]
       ├─ [tournament rankings computed (total tokens across all markets)]
       ├─ [ties broken by tie_break_mode: 'shared_prize' or 'random']
       ├─ [session_closed emitted]
       └─ session_closed
```

**Key Methods:**
- `start_session(label, rotation_id, subject_count)` — Initializes `SessionState`, creates DB session record
- `start_market(session_id, market_number)` — Loads market config, initializes roles, emits `MarketStartedEvent`
- `start_round(session_id, market_id, round_number)` — Sets deadline `round_deadline_unix_ms`, emits `RoundStartedEvent` with bulletin
- `close_round(session_id, market_id, round_id)` — Computes round volume, broadcasts `RoundEndedEvent`
- `resolve_market(session_id, market_id)` — Samples outcome, updates balances, broadcasts resolution events
- `resolve_session(session_id)` — Computes tournament rankings via `_compute_tournament_rankings()`, marks session closed
- `restore_from_db()` — On startup, recovers session state from DB for crash recovery

**Caching:**
- `sessions: dict[int, SessionState]` — In-memory session state cache (market/round/participant snapshots)
- Periodically synced to DB on critical state changes (market open, round close, resolution)

---

### 2. LMSR Market Maker (`server/lmsr.py`)

**Role:** Continuous price discovery & liquidity provision via Logarithmic Market Scoring Rule.

**Core Functions:**

```python
# Cumulative cost function (exponential-family)
cost_function(q_yes, q_no, b) → float
  Returns: b * max(q_yes, q_no) + b * log(exp((q_yes-q_no)/b) + exp((q_no-q_yes)/b))

# Marginal price (probability of YES outcome)
price(q_yes, q_no, b) → float
  Returns: 1 / (1 + exp(-(q_yes - q_no) / b))
  ∈ [0, 1] — pricing curve shaped by b parameter

# Trade cost (delta cost)
cost(q_yes, q_no, d_yes, d_no, b) → float
  Returns: cost_function(q_yes + d_yes, q_no + d_no, b) - cost_function(q_yes, q_no, b)

# Price impact
price_impact(q_yes, q_no, d_yes, d_no, b) → float
  Returns: price_after(...) - price_before(...)
  Large buys move price against trader; elasticity scales with 1/b
```

**Parameters:**
- `b` — Liquidity parameter (default 36, configurable per session via `lmsr_b_parameter`)
  - Larger `b` → more liquidity, flatter price curve, less price impact
  - Smaller `b` → less liquidity, steeper price curve, high slippage

**Market State:**
- `q_yes` — Cumulative shares of YES held by market maker
- `q_no` — Cumulative shares of NO held by market maker
- Initial state: `q_yes = q_no = 0` (no positions)
- Trade `(d_yes, d_no)` updates holdings: `q_yes += d_yes`, `q_no += d_no`

**Trade Settlement:**
- Participant pays `cost(q_yes, q_no, d_yes, d_no, b)` in tokens
- Participant receives `(d_yes, d_no)` shares in holdings
- Price moves from `price(q_yes, q_no, b)` to `price(q_yes + d_yes, q_no + d_no, b)`

---

### 3. Bayesian Signal Generation (`server/bayesian.py`)

**Role:** Generate private information signals and compute informed posteriors.

**Signal Model:**

```
true_outcome ∈ {0, 1}  (groundtruth)
theta ∈ (0.5, 1.0)     (information quality)

Signal ∈ {S+, M+, N, M-, S-}  (5-level discrete signal)
  Drawn via: Pr(signal | true_outcome, theta) ∝ exp(direction * alpha * SIGNAL_SCORE[signal])
  Where: alpha = log(theta / (1 - theta)) / 4
         direction = +1 if true_outcome==1 else -1

Example (true_outcome=1, theta=0.85):
  Pr(S+ | 1, 0.85) ≈ 0.68  (strong signal favors YES)
  Pr(M+) ≈ 0.20
  Pr(N) ≈ 0.08
  Pr(M-) ≈ 0.03
  Pr(S-) ≈ 0.01
```

**Posterior Update (Bayesian):**

```python
update_posterior(prior, signal, theta) → float
  Posterior = prior * LR / (prior * LR + (1 - prior))
  Where: LR = exp(2 * alpha * SIGNAL_SCORE[signal])
             = likelihood ratio for signal given theta

Example (prior=0.5, signal=M+, theta=0.85):
  LR ≈ 1.82
  Posterior ≈ 0.5 * 1.82 / (0.5 * 1.82 + 0.5) ≈ 0.645
```

**Delivery:**

- **Uninformed tier (theta=0):** Signals drawn but NOT delivered. Participant sees only prior.
- **Informed tier (theta ∈ {0.65, 0.85}):** Posterior delivered via `intelligence_alert` event.
- **Stage 1 special case:** All participants uninformed (symmetric baseline). Signals drawn, suppressed.

**Signal Generation Workflow:**
1. `draw_signal(true_outcome, theta, rng)` — Samples signal for participant
2. Stored in `Signal` table (participant_id, market_id, round_id, value, theta, seed)
3. `get_intelligence_assessment(participant, market, round)` — Queries signal, computes posterior, emits event (or suppresses if uninformed)

---

### 4. Role Rotation & Endowment Assignment (`server/roles.py`)

**Role:** Deterministic assignment of information tiers and token endowments per market per participant.

**Experimental Design:**

| Market | Baseline | Treated Tier | Untreated Tier |
|--------|----------|-------------|----------------|
| **1 (Control)** | All uninformed | — | uninformed (100 tokens) |
| **2 (Info Exposure)** | Control group | informed (100 tokens) | uninformed (100 tokens) |
| **3 (Wealth Effect)** | Control group | uninformed (400 tokens) | uninformed (100 tokens) |
| **4 (Combined)** | Control group | informed (400 tokens) | uninformed (100 tokens) |

**Assignment Logic:**

```python
get_assignment(session_id, rotation_id, participant_id, market_number) → MarketAssignment:

  Market 1:
    All participants → uninformed, 100 tokens (stage 1 baseline)
  
  Market 2:
    Deterministic shuffle(rotation_id, market_number, session_id)
    Top treated_count → informed, 100 tokens
    Rest → uninformed, 100 tokens
  
  Market 3:
    Same shuffle as Market 2
    Top treated_count → uninformed, 400 tokens (wealth only)
    Rest → uninformed, 100 tokens
  
  Market 4:
    Same shuffle as Market 2
    Top treated_count → informed, 400 tokens (information + wealth)
    Rest → uninformed, 100 tokens
```

**Seeding (Reproducibility):**
```
seed_material = f"{session_id}:{market_number}:{rotation_id}:{subject_count}:{treated_count}"
seed = SHA256(seed_material)  # Deterministic, replayable
```

---

### 5. Scenarios & Narrative (`server/scenarios.py`)

**Role:** Provide narrative context (engagement) without revealing outcome probability.

**Bulletin Types:**

1. **Priming Bulletin** (Round 1, per-scenario)
   - Sets narrative stage (no actionable info)
   - Example: "Markets in Scenario A involve a hypothetical tech IPO..."

2. **Round Bulletin** (all rounds, per true_outcome)
   - Engagement content tied to groundtruth
   - Example: "Q2 earnings missed consensus" (outcome=0)
   - Intentionally ambiguous on probability

3. **Scenario Map** (A, B, C, D)
   - Scenario A: Tech IPO narrative
   - Scenario B: Election narrative
   - Scenario C: Baseline (control)
   - Scenario D: Mixed scenario

**Immutability:**
- Pre-written, frozen by `(market, round, true_outcome)` key
- Prevents experimenter bias during live rounds

---

### 6. Database Models (`server/db_models.py`)

**Core Tables:**

```
┌─ SessionModel
│  ├─ id (PK)
│  ├─ created_at, closed_at
│  ├─ session_label
│  ├─ rotation_id (for role determinism)
│  ├─ scenario_order (A/B/C/D sequence)
│  ├─ lmsr_b_parameter
│  ├─ treated_count
│  └─ show_tournament_payout_screen

├─ Participant
│  ├─ id (PK, UUID)
│  ├─ join_token (unique, one-time use)
│  ├─ external_id (study platform ID)
│  └─ created_at

├─ ParticipantSession
│  ├─ (session_id, participant_id) — composite PK
│  ├─ join_token (for cookie reconnect)
│  ├─ joined_at
│  └─ flow_step (consent → instructions → quiz → debrief)

├─ Market
│  ├─ id (PK)
│  ├─ session_id (FK)
│  ├─ market_number (1-4 or 0 for practice)
│  ├─ is_practice
│  ├─ scenario_id (A/B/C/D)
│  ├─ true_probability (0.0-1.0)
│  ├─ stage (1-4)
│  ├─ b_parameter (LMSR liquidity)
│  ├─ q_yes, q_no (market maker holdings)
│  ├─ opened_at, closed_at
│  └─ UQ(session_id, market_number)

├─ MarketRole
│  ├─ (market_id, participant_id) — composite PK
│  ├─ role_tier (uninformed, informed)
│  ├─ endowment_tokens
│  ├─ starting_balance (after initial trade clearing)
│  ├─ final_balance (post-resolution)
│  ├─ yes_held, no_held (portfolio at round close)
│  └─ CH: role_tier IN ('uninformed', 'informed')

├─ Round
│  ├─ id (PK)
│  ├─ market_id (FK)
│  ├─ round_number (1-5)
│  ├─ opened_at
│  ├─ round_deadline_unix_ms
│  ├─ closed_at
│  ├─ round_volume_yes, round_volume_no
│  └─ UQ(market_id, round_number)

├─ Trade
│  ├─ id (PK)
│  ├─ round_id (FK)
│  ├─ participant_id (FK)
│  ├─ d_yes, d_no (shares purchased)
│  ├─ cost (tokens spent)
│  ├─ price_before, price_after
│  ├─ q_yes_after, q_no_after (market state post-trade)
│  ├─ balance_after (participant cash)
│  ├─ yes_held, no_held (portfolio post-trade)
│  ├─ created_at
│  └─ Index on (round_id, participant_id)

├─ Signal
│  ├─ id (PK)
│  ├─ participant_id (FK)
│  ├─ market_id (FK)
│  ├─ round_id (FK)
│  ├─ value (S+, M+, N, M-, S-)
│  ├─ theta (0.65 or 0.85)
│  ├─ posterior (updated belief post-signal)
│  ├─ delivered (boolean — suppressed for uninformed)
│  ├─ seed (for reproducibility)
│  └─ created_at

├─ MarketResolution
│  ├─ market_id (PK/FK)
│  ├─ outcome (0 or 1)
│  ├─ resolved_at
│  └─ true_probability (what was groundtruth)

├─ DebriefResponse
│  ├─ id (PK)
│  ├─ participant_id (FK)
│  ├─ session_id (FK)
│  ├─ answers (JSON, includes consent seed)
│  └─ created_at

├─ QuizAttempt
│  ├─ id (PK)
│  ├─ participant_id (FK)
│  ├─ session_id (FK)
│  ├─ passed (boolean)
│  ├─ created_at
│  └─ Text dump of Q/A

├─ RiskElicitation
│  ├─ id (PK)
│  ├─ participant_id (FK)
│  ├─ session_id (FK)
│  ├─ choice (A-D scale)
│  └─ created_at

├─ AdminAction
│  ├─ id (PK)
│  ├─ admin_user (who issued override)
│  ├─ session_id (FK)
│  ├─ market_id (FK nullable)
│  ├─ round_id (FK nullable)
│  ├─ action_type (round_close, market_resolve, session_close)
│  ├─ reason (mandatory, 1-500 chars, audit trail)
│  ├─ created_at
│  └─ Index on (session_id, created_at)

└─ TournamentRanking
   ├─ id (PK)
   ├─ session_id (FK)
   ├─ rank (1, 2, 3, ...)
   ├─ participant_id (FK)
   ├─ total_tokens (sum across all markets)
   ├─ payout_eur (5.0, 3.0, 2.0 for top 3; null for rest)
   ├─ payment_status (pending, paid, failed)
   └─ UQ(session_id, rank)
```

**Constraints & Indexes:**
- All foreign keys have `ondelete="CASCADE"` for clean session cleanup
- Composite unique constraints prevent duplicate markets, rounds per session
- Check constraints enforce market_number ∈ [0,1,2,3,4], round_number ∈ [1,5], role_tier ∈ {uninformed, informed}
- Indexes on frequent lookups: (round_id, participant_id), (market_id, participant_id)

---

## Real-Time Event Flow

### Price Update Broadcast (per ~100ms)

```
[Participant sends trade via /trade event]
  ↓
[Server.handle_trade()]
  ├─ Validate trade against balance, max_purchasable(b)
  ├─ Deduct cost from balance
  ├─ Update participant holdings (yes_held, no_held)
  ├─ Update market maker holdings (q_yes, q_no)
  ├─ Save Trade record to DB
  └─ Emit PriceUpdateEvent
     ├─ broadcast to all participants in room
     ├─ includes: new_price, q_yes, q_no, volume
     └─ ~every 100ms via timer

[Clients receive price_update]
  └─ Re-render TradingScreen with new price
```

### Round Lifecycle Events

```
[Admin triggers round start]
  ├─ orchestrator.start_round(session_id, market_id, round_number)
  ├─ Set round_deadline_unix_ms = now + 90_000 ms
  ├─ Draw all signals for this round (stored in DB, not yet delivered)
  ├─ Emit RoundStartedEvent
  │  ├─ round_number, round_deadline_unix_ms
  │  ├─ priming_bulletin (if round==1)
  │  └─ broadcast to all participants
  │
  └─ Client-side:
     ├─ Parse deadline
     ├─ Show countdown timer
     └─ Enable /trade event listening

[90 seconds elapse or admin triggers early close]
  ├─ orchestrator.close_round(session_id, market_id, round_id)
  ├─ Compute round_volume_yes, round_volume_no (sum of d_yes, d_no trades)
  ├─ Emit RoundEndedEvent
  │  ├─ round_volume, final price
  │  └─ broadcast
  │
  └─ Client-side:
     ├─ Disable /trade input
     ├─ Show summary (volume, final price, personal PnL)
     └─ Wait for next round or market resolution
```

### Market Resolution Events

```
[Round 5 closes or admin forces market resolve]
  ├─ orchestrator.resolve_market(session_id, market_id)
  │
  ├─ [Public Event] MarketOutcomePublicEvent
  │  ├─ outcome (0 or 1)
  │  ├─ true_probability (what groundtruth was)
  │  └─ broadcast to ALL participants
  │
  ├─ [Private Event] MarketResolvedEvent (per participant)
  │  ├─ payout (yes_held * outcome + no_held * (1-outcome))
  │  ├─ balance_after (endowment - cost + payout)
  │  ├─ pnl (balance_after - starting_balance)
  │  └─ roomed event (only recipient sees)
  │
  └─ Client-side:
     ├─ Show outcome & groundtruth
     ├─ Show personal payout & PnL
     └─ Enable next market or debrief flow
```

### Intelligence Alert (Signal Delivery)

```
[Market starts, round starts]
  ├─ All signals drawn and stored in DB
  ├─ For each informed participant in this market:
  │  ├─ Query Signal record
  │  ├─ Compute posterior = update_posterior(prior, signal, theta)
  │  ├─ Emit intelligence_alert event (private/roomed)
  │  │  ├─ posterior (not the raw signal, only the updated belief)
  │  │  ├─ stage (what information stage is this)
  │  │  └─ participant receives only, not broadcast
  │  │
  │  └─ For uninformed: no event emitted
  │
  └─ Client-side (informed participant):
     └─ Parse posterior, update personal belief, use in trading decision
```

---

## Participant Journey (Data Flow)

```
1. DISCOVERY
   ├─ Ad or study platform recruits participant
   ├─ Participant receives JOIN_TOKEN (unique, one-time)
   └─ Participant navigates to https://experiment.com/join?token=...

2. AUTHENTICATION
   ├─ POST /auth/join { token }
   ├─ Server validates token against Participant.join_token
   ├─ Server creates/updates ParticipantSession record
   ├─ Server invalidates Participant.join_token (one-time use)
   ├─ Server issues HTTP-only session cookie
   └─ Client stores cookie, subsequent requests auto-include

3. CONSENT & FLOW
   ├─ GET /participant-flow (metadata: consent_text, instructions, quiz_questions)
   ├─ ParticipantFlow component renders sequence:
   │  ├─ ConsentScreen (checkbox + seed generation)
   │  ├─ InstructionsScreen (rules, LMSR mechanics, role explanation)
   │  ├─ QuizScreen (comprehension check, 3 attempts allowed)
   │  ├─ RiskElicitationScreen (choice A-D)
   │  └─ ReadyScreen (waiting for session start)
   │
   └─ POST /participant-flow { step, answers }
      ├─ Stores DebriefResponse, QuizAttempt, RiskElicitation
      ├─ Updates ParticipantSession.flow_step
      └─ Validates completion before market open

4. SESSION STARTS
   ├─ Admin POST /admin/sessions/{id}/start
   ├─ Orchestrator.start_session() → SessionPhase.SESSION_OPEN
   ├─ Participant sees Lobby (waiting for market 1)
   └─ Socket.io connects with session context

5. MARKET 1 (CONTROL)
   ├─ Admin POST /admin/sessions/{id}/market/1/start
   ├─ Orchestrator.start_market(1)
   │  ├─ Load config: scenario C, true_probability=0.6, stage=1
   │  ├─ All participants assigned: role_tier=uninformed, endowment=100
   │  ├─ Emit MarketStartedEvent (endowment displayed)
   │  └─ Participant sees TradingScreen (balance=100, price=0.5)
   │
   ├─ 5 Rounds @ 90 seconds each
   │  ├─ RoundStartedEvent (countdown timer, bulletin)
   │  ├─ Participant.socket.emit('/trade', { direction, amount })
   │  ├─ Server validates, updates holdings, broadcasts price_update
   │  ├─ RoundEndedEvent (volume, final price)
   │  └─ Participant checks personal holdings & balance
   │
   └─ Market resolves
      ├─ MarketOutcomePublicEvent (outcome=0 or 1)
      ├─ MarketResolvedEvent private (payout, balance, PnL)
      └─ Participant proceeds to Market 2 or debrief

6. MARKETS 2-4 (TREATMENT)
   ├─ Roles assigned via deterministic shuffle (rotation_id, market_number)
   ├─ Market 2: informed subset (theta=0.85) vs control (theta=0)
   ├─ Market 3: wealth effect (400 tokens for treated, 100 for control)
   ├─ Market 4: combined (informed + wealth for treated)
   │
   └─ Informed participants:
      ├─ Round starts, signal drawn
      ├─ IntelligenceAlert event (posterior)
      ├─ Participant updates belief, trades accordingly
      └─ Others (uninformed) see only prior

7. DEBRIEF
   ├─ Session closes, tournament computed
   ├─ DebriefScreen shows:
   │  ├─ Final balance (sum across all markets)
   │  ├─ Tournament rank (1-N)
   │  ├─ Payout (€5/€3/€2 for top 3, or €0)
   │  └─ Open-ended feedback questions
   │
   └─ POST /participant-flow { step: 'debrief', answers }
      └─ Stores debrief_responses.answers (JSON)

8. EXPORT & ANALYSIS
   ├─ analysis/export_session_metrics.py
   ├─ Queries all sessions, markets, trades, signals
   ├─ Computes outcome metrics:
   │  ├─ price_accuracy (|final_price - outcome|)
   │  ├─ convergence_speed (how fast price moved toward outcome)
   │  ├─ trading_volume (total shares per round)
   │  ├─ informed_returns (treated vs control PnL)
   │  ├─ information_revelation (signal-price correlation)
   │  └─ many others
   │
   └─ Exports CSVs: treatment_panel.csv, benchmark.csv, etc.
```

---

## Calibration & Validation Tools (`calibration/`)

### 1. Signal Validator (`signal_validator.py`)

Validates Bayesian signal generation under different θ values.

```bash
python3 calibration/signal_validator.py --samples 10000 --theta 0.85 --true-outcome 1
```

Outputs:
- Distribution of signals drawn (S+, M+, N, M-, S-)
- Posterior beliefs for each signal
- Empirical validation vs theory

### 2. Benchmark Validator (`benchmark_validator.py`)

Recomputes Bayesian benchmark price from market signals.

```bash
python3 calibration/benchmark_validator.py --session-id 1
```

Logic:
```python
# For each participant, each round:
signals = [get_signal(p, market, round) for p in all_participants]
posteriors = [update_posterior(prior, s.value, s.theta) for s in signals]
benchmark_price = aggregate_posteriors(posteriors)  # Weighted average
```

Compares benchmark against observed market price → measures **information revelation**.

### 3. B Parameter Sweep (`b_sweep.py`)

Sensitivity analysis on LMSR liquidity parameter.

```bash
python3 calibration/b_sweep.py --b-values 18 36 72 144
```

Measures:
- Price impact (slippage) at different b values
- Volume efficiency (shares traded per token spent)
- Spread sensitivity

### 4. ABM (Agent-Based Model) Calibration (`calibration/abm/`)

Simulates trading behavior under different parameters to match empirical outcomes.

### 5. Identification ABM (`calibration/idabm/`)

Extends ABM to identify causal effects of information vs wealth on trading behavior.

---

## API Endpoints (FastAPI Routes)

### Authentication
- `POST /auth/join` — Exchange one-time token for session cookie

### Participant Flow
- `GET /participant-flow` — Fetch flow metadata (questions, instructions)
- `POST /participant-flow` — Submit flow responses (consent, quiz, debrief)

### Trading
- `Socket.io /trade` — Place order (real-time WebSocket)
- `GET /fetch_market` — Snapshot (price, holdings, balance)

### Admin Control
- `GET /admin/sessions` — List all sessions
- `POST /admin/sessions` — Create new session
- `POST /admin/sessions/{id}/start` — Open session
- `POST /admin/sessions/{id}/market/{number}/start` — Open market
- `POST /admin/sessions/{id}/round/{number}/start` — Open round
- `GET /admin/sessions/{id}/tournament/provisional` — Running rankings (mid-session)
- `GET /admin/sessions/{id}/tournament` — Final rankings (post-session)
- `POST /emergency/round_close` — Force close round (audit logged)
- `POST /emergency/market_resolve` — Force resolve market (audit logged)
- `POST /emergency/session_close` — Force close session (audit logged)

### Static / SPA
- `GET /` — Serve client SPA (React build)
- `GET /app` — Alternative SPA entry point

---

## Socket.io Events

### Client → Server

```typescript
// Trade placement
emit('/trade', {
  direction: 'yes' | 'no',
  amount: number  // shares to buy
})
```

### Server → Client (Broadcast)

```typescript
// Price update (real-time during round)
emit('price_update', {
  round_number: number,
  new_price: number,
  q_yes: number,
  q_no: number,
  volume_yes: number,
  volume_no: number
})

// Round lifecycle
emit('round_started', {
  round_number: number,
  round_deadline_unix_ms: number,
  bulletin: string  // narrative content
})

emit('round_ended', {
  round_number: number,
  final_price: number,
  volume_yes: number,
  volume_no: number
})

// Market outcome (public)
emit('market_outcome_public', {
  market_number: number,
  outcome: 0 | 1,
  true_probability: number
})
```

### Server → Client (Private/Roomed)

```typescript
// Market payout
emit('market_resolved', {
  market_number: number,
  payout: number,
  balance_after: number,
  pnl: number,
  yes_held: number,
  no_held: number
})

// Signal delivery
emit('intelligence_alert', {
  posterior: number,
  stage: number,
  round_number: number
})

// Debrief ready
emit('debrief_ready', {
  session_closed: boolean,
  tournament_ranking: number,
  final_balance: number
})

// Trade confirmation
emit('trade_confirmed', {
  trade_id: number,
  cost: number,
  price_before: number,
  price_after: number,
  yes_held: number,
  no_held: number,
  balance_after: number
})
```

---

## Crash Recovery & State Persistence

**On Server Restart:**

1. `orchestrator.restore_from_db()`
   - Queries SessionModel for all non-closed sessions
   - For each session, rebuilds SessionState cache
   - Recovers current market_number, round_number, phase
   - Restores participant holdings from Trade history

2. **Reconnection Logic:**
   - Client sends session cookie
   - Server validates against ParticipantSession.join_token (cookie-bound)
   - Allows seamless rejoin mid-round

3. **Transaction Safety:**
   - All state changes (trades, round close, market resolve) committed to DB **before** events emitted
   - Prevents orphaned trades if event broadcast fails

---

## Key Design Decisions

### 1. Role Determinism via Seeding
- Rotation ID + session ID + market number → deterministic shuffle
- Replayable: same seed → same role assignments
- Prevents experimenter bias in treatment allocation

### 2. Signal Suppression for Uninformed
- Signals drawn for ALL tiers (stage 1 audit trail)
- Informed tier: posterior delivered
- Uninformed tier: signal drawn but posterior suppressed
- Enables post-hoc analysis of "what they didn't know"

### 3. Two-Phase Event Publishing
- **Public events** (outcome, volume) — broadcast to all
- **Private events** (payout, posterior) — roomed to individual
- Prevents information leakage (e.g., don't reveal others' payouts)

### 4. Immutable Narratives
- Bulletins pre-written, frozen by (market, round, true_outcome)
- Prevents experimenter from adjusting narrative mid-round
- Ensures reproducibility

### 5. Audit Trail for Emergency Overrides
- All force-close operations logged to AdminAction table
- Mandatory reason field (1-500 chars)
- Enables reconstruction of "why this session was interrupted"

### 6. No Soft Deletes
- Clean CASCADE deletes on session close
- Encourages complete session cleanup rather than orphaned records
- Simplifies analysis (no need to filter "is_deleted = false")

---

## Performance & Scaling Considerations

### Current Bottlenecks
- WebSocket broadcast (`price_update` every ~100ms) to N participants
- LMSR cost function (exponential math) per trade
- Bayesian posterior update (logarithm per signal)

### Optimization Opportunities
- **Caching:** Price snapshots cached in-memory between broadcasts
- **Batch Updates:** Trades coalesced, single broadcast per 100ms window
- **SQL Indexing:** Composite indexes on (round_id, participant_id), (market_id, participant_id)
- **Connection Pooling:** SQLAlchemy pool size tuned for Heroku dyno concurrency limits

### Load Testing Gaps
- Multi-session concurrency (16 participants × 3+ markets × 5 rounds each)
- Heroku WebSocket persistence across dyno restart
- Price broadcast latency percentiles (p50, p95, p99)
- DB connection pool exhaustion under load

---

## File Organization

```
PredictionMarket/
├── server/
│   ├── server.py                 # FastAPI + Socket.io app
│   ├── orchestrator.py           # State machine (session/market/round)
│   ├── lmsr.py                   # Market maker (price, cost, liquidity)
│   ├── bayesian.py               # Signal generation, posterior update
│   ├── roles.py                  # Role rotation, deterministic assignment
│   ├── scenarios.py              # Narrative bulletins (frozen)
│   ├── portfolio.py              # Holdings computation
│   ├── db.py                     # SQLAlchemy setup, session factory
│   ├── db_models.py              # ORM models (all tables)
│   ├── events.py                 # Pydantic event definitions
│   ├── config.py                 # Environment loading
│   └── __init__.py
│
├── client/
│   ├── src/
│   │   ├── App.jsx               # Root router, Socket.io setup
│   │   ├── views/
│   │   │   ├── ParticipantFlow.jsx    # Consent, quiz, debrief
│   │   │   ├── TradingScreen.jsx      # Real-time market, order placement
│   │   │   ├── Lobby.jsx              # Waiting room
│   │   │   └── AdminPanel.jsx         # Session/market control, overrides
│   │   ├── types/
│   │   │   └── events.ts         # TypeScript interfaces (Socket.io events)
│   │   ├── index.css
│   │   └── main.jsx
│   ├── public/
│   ├── index.html
│   ├── vite.config.js
│   ├── package.json
│   └── dist/                     # Built SPA (served by server at /app)
│
├── calibration/
│   ├── signal_validator.py       # Validate signal generation
│   ├── benchmark_validator.py    # Recompute Bayesian benchmark
│   ├── b_sweep.py                # LMSR liquidity sensitivity
│   ├── simulate_market.py        # Deterministic trade replay
│   ├── abm/                      # Agent-based model calibration
│   │   ├── config.py
│   │   ├── runner.py
│   │   └── ...
│   └── idabm/                    # Identification ABM (treatment effects)
│       └── ...
│
├── analysis/
│   ├── export_session_metrics.py # Export treatment panel + outcomes
│   ├── outcomes.py               # Outcome metric computations
│   ├── benchmark_recompute.py    # Independent posterior verification
│   ├── output/                   # CSVs from export runs
│   └── *.ipynb                   # Jupyter notebooks (exploratory)
│
├── tests/
│   ├── test_api_smoke.py         # API contract (tokens, flow, consent)
│   ├── test_emergency_overrides.py   # Force-close endpoints, audit log
│   ├── test_benchmark_recompute.py   # Posterior computation
│   ├── test_outcomes.py          # Metric functions
│   ├── test_dashboard_and_socket.py  # Socket.io event emission
│   ├── test_full_session_flow.py     # End-to-end orchestration
│   └── ~25 other test files
│
├── migrations/                   # Alembic migration scripts
│   ├── env.py
│   ├── script.py.mako
│   └── versions/
│       ├── 0001_initial_schema.py
│       └── ...
│
├── scripts/
│   ├── run_local_smoke.sh        # Local smoke test script
│   └── ...
│
├── CLAUDE.md                     # Quick commands & architecture overview
├── ARCHITECTURE.md               # This file (full architecture details)
├── Procfile                      # Heroku deployment config
├── requirements.txt              # Python dependencies
├── package.json                  # Frontend dependencies (root level, if exists)
└── README.md
```

---

## Next Steps & Future Work

1. **Load Testing:** Implement concurrency testing (16+ participants, multi-session)
2. **Contract Enforcement:** Validate all Socket.io payloads against TypeScript interfaces at runtime
3. **Deployment Hardening:** Test Heroku WebSocket persistence, CORS/cookie security, connection pooling limits
4. **Observability:** Add structured logging (session ID, participant ID), trace WebSocket latency
5. **Feature Expansion:** Support variable participant counts, dynamic market configs, heterogeneous endowments
