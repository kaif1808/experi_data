# pnl_by_market.R
# Per-market PnL distributions by session
# PnL = final_balance - endowment_tokens (net of initial endowment per market)

library(tidyverse)

# ── Load tables ──────────────────────────────────────────────────────────────
sessions     <- read_csv("experiment_1/sessions.csv",     show_col_types = FALSE)
markets      <- read_csv("experiment_1/markets.csv",      show_col_types = FALSE)
market_roles <- read_csv("experiment_1/market_roles.csv", show_col_types = FALSE)

# ── Build per-participant, per-market PnL ────────────────────────────────────
pnl <- market_roles |>
  inner_join(
    markets |> select(id, session_id, market_number, scenario_id, stage, is_practice),
    by = c("market_id" = "id")
  ) |>
  inner_join(
    sessions |> select(id, session_label),
    by = c("session_id" = "id")
  ) |>
  filter(!is_practice, !is.na(final_balance), final_balance > 0) |>
  mutate(
    # Net of the stated per-market endowment
    pnl_tokens  = final_balance - endowment_tokens,
    # Human-readable session label with numeric suffix to distinguish parallel runs
    session_tag  = paste0("Session ", session_id),
    market_label = paste0("Mkt ", market_number, " · Sc ", scenario_id)
  )

# ── Summary table ────────────────────────────────────────────────────────────
pnl_summary <- pnl |>
  group_by(session_tag, market_label, market_number) |>
  summarise(
    n          = n(),
    mean_pnl   = mean(pnl_tokens),
    median_pnl = median(pnl_tokens),
    sd_pnl     = sd(pnl_tokens),
    min_pnl    = min(pnl_tokens),
    max_pnl    = max(pnl_tokens),
    .groups    = "drop"
  ) |>
  arrange(session_tag, market_number)

print(pnl_summary)

# ── Histograms: one column per market, one row per session ───────────────────
# Each column gets its own x-axis so that Market 3's large losses
# don't compress the other markets' distributions.
print(
ggplot(pnl, aes(x = pnl_tokens)) +
  geom_histogram(binwidth = 15, boundary = 0) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "red", linewidth = 0.5) +
  facet_grid(session_tag ~ market_label, scales = "free_x") +
  scale_x_continuous(labels = scales::label_number(style_positive = "plus")) +
  labs(
    title    = "Per-Market PnL Distributions by Session",
    subtitle = "PnL = final balance − endowment tokens  |  dashed line = break-even",
    x        = "PnL (tokens)",
    y        = "Participants"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    strip.text.y    = element_text(angle = 0, hjust = 0),
    strip.text.x    = element_text(face = "bold"),
    panel.spacing.x = unit(1, "lines"),
    panel.spacing.y = unit(0.8, "lines")
  )
)

# ── Cumulative PnL trajectories per participant ───────────────────────────────
# Anchor each participant at zero before Market 1 so trajectories share a baseline
anchors <- pnl |>
  distinct(session_tag, session_id, participant_id, role_tier) |>
  mutate(market_number = 0L, pnl_tokens = 0, market_label = "Start")

pnl_cum <- pnl |>
  select(session_tag, session_id, participant_id, role_tier,
         market_number, market_label, pnl_tokens) |>
  bind_rows(anchors) |>
  arrange(session_tag, participant_id, market_number) |>
  group_by(session_tag, participant_id) |>
  mutate(cum_pnl = cumsum(pnl_tokens)) |>
  ungroup()

mkt_labels <- tibble(market_number = 0L, market_label = "Start") |>
  bind_rows(pnl |> distinct(market_number, market_label) |> arrange(market_number))

print(
ggplot(pnl_cum, aes(x = market_number, y = cum_pnl,
                    colour = participant_id, group = participant_id)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50", linewidth = 0.4) +
  geom_line(linewidth = 0.8) +
  geom_point(aes(shape = role_tier), size = 2.5, na.rm = TRUE) +
  facet_wrap(~ session_tag, ncol = 1) +
  scale_x_continuous(
    breaks = mkt_labels$market_number,
    labels = mkt_labels$market_label
  ) +
  scale_shape_manual(values = c(informed = 17, uninformed = 16), name = "Role",
                     na.translate = FALSE) +
  labs(
    title    = "Cumulative PnL per Participant Across Markets",
    subtitle = "Each line is one participant; shape marks role at each market  |  dashed = break-even",
    x        = NULL,
    y        = "Cumulative PnL (tokens)",
    colour   = "Participant"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    strip.text      = element_text(face = "bold"),
    panel.spacing   = unit(1, "lines"),
    legend.position = "right",
    axis.text.x     = element_text(size = 9)
  )
)

# ── Cross-reference: P01 & P06 trade direction vs. outcomes ──────────────────
resolutions <- read_csv("experiment_1/market_resolutions.csv", show_col_types = FALSE)

market_ctx <- markets |>
  inner_join(resolutions |> select(market_id, outcome), by = c("id" = "market_id")) |>
  inner_join(sessions |> select(id, session_label), by = c("session_id" = "id")) |>
  filter(!is_practice) |>
  mutate(
    session_tag   = paste0("Session ", session_id),
    market_label  = paste0("Mkt ", market_number, " · Sc ", scenario_id),
    outcome_label = if_else(outcome == 1, "YES", "NO")
  )

rounds <- read_csv("experiment_1/rounds.csv", show_col_types = FALSE)
trades <- read_csv("experiment_1/trades.csv", show_col_types = FALSE)
sigs   <- read_csv("experiment_1/signals.csv", show_col_types = FALSE)

round_ctx <- rounds |>
  inner_join(market_ctx |> select(id, session_id, session_tag, market_label,
                                   market_number, scenario_id, outcome_label,
                                   true_probability, is_practice = is_practice),
             by = c("market_id" = "id"))

focus_ids <- c("P01", "P06")

# Aggregate signals to market level
sig_by_market <- sigs |>
  filter(participant_id %in% focus_ids) |>
  inner_join(round_ctx |> select(id, session_tag, market_label, is_practice),
             by = c("round_id" = "id")) |>
  filter(!is_practice) |>
  group_by(participant_id, session_tag, market_label) |>
  summarise(
    signals_delivered = sum(delivered),
    signal_summary    = paste(signal_value, collapse = ""),
    .groups = "drop"
  )

# Net trade direction and signal alignment per market
trades_by_mkt <- trades |>
  filter(participant_id %in% focus_ids) |>
  inner_join(round_ctx |> select(id, session_tag, market_label,
                                  market_number, is_practice, round_number),
             by = c("round_id" = "id")) |>
  filter(!is_practice) |>
  left_join(
    sigs |> filter(participant_id %in% focus_ids) |>
      select(round_id, participant_id, signal_value, delivered),
    by = c("round_id", "participant_id")
  ) |>
  mutate(
    signal_dir    = case_when(delivered ~ if_else(signal_value == "H", "yes", "no"),
                              TRUE ~ NA_character_),
    against_signal = !is.na(signal_dir) & direction != signal_dir
  ) |>
  group_by(participant_id, session_tag, market_label) |>
  summarise(
    net_yes_qty    = sum(if_else(direction == "yes", quantity, -quantity)),
    rounds_against = sum(against_signal),
    .groups = "drop"
  ) |>
  mutate(overall_direction = case_when(
    net_yes_qty > 0 ~ "net YES",
    net_yes_qty < 0 ~ "net NO",
    TRUE            ~ "neutral"
  ))

# Final positions and PnL per market
focus_pnl <- market_roles |>
  filter(participant_id %in% focus_ids, !is.na(final_balance)) |>
  inner_join(market_ctx |> select(id, session_tag, market_label, market_number,
                                   true_probability, outcome_label),
             by = c("market_id" = "id")) |>
  mutate(pnl_tokens = final_balance - endowment_tokens)

xref <- focus_pnl |>
  left_join(sig_by_market,  by = c("participant_id", "session_tag", "market_label")) |>
  left_join(trades_by_mkt,  by = c("participant_id", "session_tag", "market_label")) |>
  mutate(
    direction_match = case_when(
      overall_direction == "net YES" & outcome_label == "YES" ~ "correct",
      overall_direction == "net NO"  & outcome_label == "NO"  ~ "correct",
      overall_direction == "net YES" & outcome_label == "NO"  ~ "wrong",
      overall_direction == "net NO"  & outcome_label == "YES" ~ "wrong",
      TRUE ~ "neutral"
    ),
    informed = !is.na(signals_delivered) & signals_delivered > 0,
    trade_label = paste0(
      overall_direction,
      if_else(informed,
              paste0("\n(informed: ", signal_summary,
                     if_else(rounds_against > 0,
                             paste0(", ", rounds_against, " vs. signal)"),
                             ")")),
              "")
    ),
    participant_session = paste0(participant_id, "\n", session_tag)
  ) |>
  arrange(participant_id, session_tag, market_number)

print(
ggplot(xref, aes(x = market_label, y = participant_session)) +
  geom_tile(aes(fill = direction_match), colour = "white", linewidth = 1.2,
            width = 0.95, height = 0.95) +
  geom_text(aes(label = trade_label), size = 2.8, lineheight = 0.9) +
  geom_text(aes(label = sprintf("%+.0f", pnl_tokens)),
            vjust = 3.5, size = 3, fontface = "bold") +
  scale_fill_manual(
    values = c(correct = "#92c5de", wrong = "#f4a582", neutral = "#f7f7f7"),
    name   = "Direction vs. outcome"
  ) +
  facet_wrap(~ paste0("Resolved: ", outcome_label, " (p = ", true_probability, ")"),
             nrow = 1, scales = "free_x") +
  labs(
    title    = "P01 & P06: Trade Direction vs. Market Outcome",
    subtitle = "Cell colour = direction match  |  bold = PnL (tokens)  |  'informed' rows show signal sequence",
    x = NULL, y = NULL
  ) +
  theme_minimal(base_size = 11) +
  theme(
    axis.text.x     = element_text(angle = 30, hjust = 1, size = 9),
    strip.text      = element_text(face = "bold", size = 9),
    legend.position = "bottom",
    panel.grid      = element_blank(),
    panel.spacing   = unit(0.3, "lines")
  )
)

# ── PnL by role tier ──────────────────────────────────────────────────────────
role_summary <- pnl |>
  group_by(session_tag, market_label, market_number, role_tier) |>
  summarise(
    n          = n(),
    mean_pnl   = mean(pnl_tokens),
    median_pnl = median(pnl_tokens),
    sd_pnl     = sd(pnl_tokens),
    .groups    = "drop"
  ) |>
  arrange(session_tag, market_number, role_tier)

print(role_summary)

print(
ggplot(pnl, aes(x = pnl_tokens, fill = role_tier)) +
  geom_histogram(binwidth = 15, boundary = 0, alpha = 0.75, position = "identity") +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "red", linewidth = 0.5) +
  facet_grid(session_tag ~ market_label, scales = "free_x") +
  scale_fill_manual(
    values = c(informed = "#2166ac", uninformed = "#d6604d"),
    name   = "Role"
  ) +
  scale_x_continuous(labels = scales::label_number(style_positive = "plus")) +
  labs(
    title    = "Per-Market PnL Distributions by Session and Role",
    subtitle = "PnL = final balance − endowment tokens  |  dashed line = break-even",
    x        = "PnL (tokens)",
    y        = "Participants"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    strip.text.y    = element_text(angle = 0, hjust = 0),
    strip.text.x    = element_text(face = "bold"),
    panel.spacing.x = unit(1, "lines"),
    panel.spacing.y = unit(0.8, "lines"),
    legend.position = "bottom"
  )
)
