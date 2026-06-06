from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TABLE_FILENAMES: dict[str, tuple[str, ...]] = {
    "sessions": ("sessions.csv",),
    "participants": ("participants.csv",),
    "participant_sessions": ("participant_sessions.csv", "participants_sessions.csv"),
    "markets": ("markets.csv",),
    "rounds": ("rounds.csv",),
    "trades": ("trades.csv",),
    "signals": ("signals.csv",),
    "market_roles": ("market_roles.csv",),
    "market_resolutions": ("market_resolutions.csv",),
    "risk_elicitations": ("risk_elicitations.csv", "risk_elicitation.csv"),
    "quiz_attempts": ("quiz_attempts.csv",),
    "debrief_responses": ("debrief_responses.csv", "debrief.csv"),
    "tournament_rankings": ("tournament_rankings.csv",),
}


def load_tables(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load the exported CSV tables from ``data_dir``.

    The loader accepts both the current ``experiment_2`` naming scheme and a few
    historical aliases so the helper keeps working if the export folder is moved
    between pilot snapshots.
    """

    base = Path(data_dir)
    tables: dict[str, pd.DataFrame] = {}
    for table_name, filenames in TABLE_FILENAMES.items():
        path = None
        for filename in filenames:
            candidate = base / filename
            if candidate.exists():
                path = candidate
                break
        if path is None:
            raise FileNotFoundError(f"Could not find a CSV for {table_name!r} under {base}")
        tables[table_name] = _standardize_table(table_name, pd.read_csv(path))
    return tables


def build_analysis_panels(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Build the analysis panels used by the notebook.

    Panels are restricted to non-practice markets and are ordered deterministically
    so session-held-out splits stay stable.
    """

    sessions = _copy_frame(tables["sessions"])
    participants = _copy_frame(tables["participants"])
    participant_sessions = _copy_frame(tables["participant_sessions"])
    markets = _copy_frame(tables["markets"])
    rounds = _copy_frame(tables["rounds"])
    trades = _copy_frame(tables["trades"])
    signals = _copy_frame(tables["signals"])
    market_roles = _copy_frame(tables["market_roles"])
    market_resolutions = _copy_frame(tables["market_resolutions"])
    risk_elicitations = _copy_frame(tables["risk_elicitations"])
    quiz_attempts = _copy_frame(tables["quiz_attempts"])
    debrief_responses = _copy_frame(tables["debrief_responses"])
    tournament_rankings = _copy_frame(tables["tournament_rankings"])

    markets = _attach_session_columns(markets, sessions)
    markets["is_practice"] = _coerce_bool(markets.get("is_practice", False))
    official_markets = markets.loc[~markets["is_practice"]].copy()

    rounds = _attach_market_columns(rounds, official_markets)
    rounds = rounds.loc[rounds["market_id"].isin(official_markets["id"])].copy()
    official_round_ids = set(rounds["id"].dropna().tolist())

    trades = _attach_round_market_columns(trades, rounds, official_markets)
    trades = trades.loc[trades["round_id"].isin(official_round_ids)].copy()

    signals = _attach_round_market_columns(signals, rounds, official_markets)
    signals = signals.loc[signals["round_id"].isin(official_round_ids)].copy()

    market_roles = _attach_market_columns(market_roles, official_markets)
    market_roles = market_roles.loc[market_roles["market_id"].isin(official_markets["id"])].copy()

    market_resolutions = market_resolutions.loc[market_resolutions["market_id"].isin(official_markets["id"])].copy()
    risk_elicitations = _attach_session_columns(risk_elicitations, sessions)
    quiz_attempts = _attach_session_columns(quiz_attempts, sessions)
    debrief_responses = _attach_session_columns(debrief_responses, sessions)
    tournament_rankings = _attach_session_columns(tournament_rankings, sessions)

    trade_detail = _build_trade_panel(trades, rounds, official_markets, market_roles)
    round_panel = _build_round_panel(rounds, trade_detail, signals, market_roles, official_markets)
    trader_panel = _build_trader_panel(trade_detail, market_roles, official_markets)
    crra_panel = _build_crra_panel(
        trader_panel,
        market_roles,
        risk_elicitations,
        official_markets,
        participants,
        quiz_attempts,
        debrief_responses,
        tournament_rankings,
    )

    panels = {
        "trader_panel": trader_panel.reset_index(drop=True),
        "round_panel": round_panel.reset_index(drop=True),
        "crra_panel": crra_panel.reset_index(drop=True),
        "trade_panel": trade_detail.reset_index(drop=True),
    }
    return panels


def session_folds(panel: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return leave-one-session-out folds for ``panel``."""

    if panel.empty or "session_id" not in panel.columns:
        return []

    session_ids = pd.Index(panel["session_id"].dropna().unique())
    try:
        session_ids = session_ids.sort_values()
    except Exception:
        session_ids = pd.Index(sorted(session_ids.astype(str).tolist()))

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for session_id in session_ids:
        test_mask = panel["session_id"] == session_id
        test_idx = np.flatnonzero(test_mask.to_numpy())
        train_idx = np.flatnonzero((~test_mask).to_numpy())
        if len(test_idx) and len(train_idx):
            folds.append((train_idx, test_idx))
    return folds


def _standardize_table(table_name: str, frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()

    date_columns = [col for col in frame.columns if col.endswith("_at")]
    for col in date_columns:
        frame[col] = pd.to_datetime(frame[col], errors="coerce", utc=True)

    if table_name == "sessions":
        frame = _coerce_numeric_columns(frame, ["id", "rotation_id", "lmsr_b_parameter", "treated_count"])
        frame["show_tournament_payout_screen"] = _coerce_bool(frame.get("show_tournament_payout_screen", False))
    elif table_name == "participants":
        pass
    elif table_name == "participant_sessions":
        frame = _coerce_numeric_columns(frame, ["session_id"])
    elif table_name == "markets":
        frame = _coerce_numeric_columns(
            frame,
            [
                "id",
                "session_id",
                "market_number",
                "true_probability",
                "stage",
                "b_parameter",
                "q_yes",
                "q_no",
            ],
        )
        frame["is_practice"] = _coerce_bool(frame.get("is_practice", False))
    elif table_name == "rounds":
        frame = _coerce_numeric_columns(frame, ["id", "market_id", "round_number", "opening_price", "closing_price", "bayesian_benchmark"])
    elif table_name == "trades":
        frame = _coerce_numeric_columns(frame, ["id", "round_id", "quantity", "cost", "price_before", "price_after", "q_yes_after", "q_no_after"])
    elif table_name == "signals":
        frame = _coerce_numeric_columns(frame, ["id", "round_id", "theta", "posterior"])
        frame["delivered"] = _coerce_bool(frame.get("delivered", False))
    elif table_name == "market_roles":
        frame = _coerce_numeric_columns(frame, ["market_id", "endowment_tokens", "starting_balance", "final_balance", "yes_held", "no_held"])
    elif table_name == "market_resolutions":
        frame = _coerce_numeric_columns(frame, ["market_id", "outcome"])
    elif table_name == "risk_elicitations":
        frame = _coerce_numeric_columns(frame, ["session_id", "switch_point"])
    elif table_name == "quiz_attempts":
        frame = _coerce_numeric_columns(frame, ["session_id", "attempts"])
        frame["final_correct"] = _coerce_bool(frame.get("final_correct", False))
    elif table_name == "debrief_responses":
        frame = _coerce_numeric_columns(frame, ["session_id"])
    elif table_name == "tournament_rankings":
        frame = _coerce_numeric_columns(frame, ["session_id", "total_tokens", "rank", "prize_eur"])
    return frame


def _copy_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.copy(deep=True)


def _attach_session_columns(frame: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "session_id" not in frame.columns:
        return frame.copy()
    session_cols = [col for col in sessions.columns if col != "id"]
    session_meta = sessions.rename(columns={"id": "session_id"})
    merged = frame.merge(session_meta[["session_id", *session_cols]], on="session_id", how="left", suffixes=("", "_session"))
    return merged


def _attach_market_columns(frame: pd.DataFrame, markets: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "market_id" not in frame.columns:
        return frame.copy()
    market_meta = markets.rename(columns={"id": "market_id"})
    market_cols = [col for col in market_meta.columns if col != "market_id" and col not in frame.columns]
    merged = frame.merge(market_meta[["market_id", *market_cols]], on="market_id", how="left")
    return merged


def _attach_round_market_columns(rounds: pd.DataFrame, round_source: pd.DataFrame, markets: pd.DataFrame) -> pd.DataFrame:
    if rounds.empty or "round_id" not in rounds.columns:
        return rounds.copy()
    round_meta = round_source[["id", "market_id", "round_number", "opening_price", "closing_price", "bayesian_benchmark"]].rename(columns={"id": "round_id"})
    merged = rounds.merge(round_meta, on="round_id", how="left", suffixes=("", "_round"))
    merged = _attach_market_columns(merged, markets)
    return merged


def _build_trade_panel(
    trades: pd.DataFrame,
    rounds: pd.DataFrame,
    markets: pd.DataFrame,
    market_roles: pd.DataFrame,
) -> pd.DataFrame:
    if trades.empty:
        return trades.copy()

    trade_frame = trades.rename(columns={"id": "trade_id"})
    trade_frame = _attach_round_market_columns(trade_frame, rounds, markets)
    trade_frame = trade_frame.merge(
        market_roles[
            [
                "market_id",
                "participant_id",
                "role_tier",
                "endowment_tokens",
                "starting_balance",
                "final_balance",
                "yes_held",
                "no_held",
            ]
        ],
        on=["market_id", "participant_id"],
        how="left",
    )

    trade_frame["is_whale"] = np.isclose(pd.to_numeric(trade_frame["endowment_tokens"], errors="coerce"), 400.0)
    trade_frame["is_informed"] = trade_frame["role_tier"].eq("informed")
    trade_frame["is_practice"] = False

    sort_cols = [col for col in ["session_id", "market_number", "round_number", "executed_at", "trade_id"] if col in trade_frame.columns]
    trade_frame = trade_frame.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    trade_frame["cumulative_trade_seq"] = trade_frame.groupby("round_id").cumcount() + 1

    trade_frame["trade_impact"] = (trade_frame["price_after"] - trade_frame["price_before"]).abs()
    trade_frame["entry_deviation_from_benchmark"] = trade_frame["price_before"] - trade_frame["bayesian_benchmark"]

    trade_frame["quantity_zscore"] = _groupwise_zscore(trade_frame, "round_id", "quantity")
    trade_frame["impact_zscore_within_round"] = _groupwise_zscore(trade_frame, "round_id", "trade_impact")

    participant_market_counts = (
        trade_frame.groupby(["session_id", "market_id", "participant_id"], dropna=False)
        .size()
        .reset_index(name="trade_count")
    )
    trade_frame = trade_frame.merge(participant_market_counts, on=["session_id", "market_id", "participant_id"], how="left")

    trade_frame["round_trade_count"] = trade_frame.groupby("round_id")["trade_id"].transform("size")
    trade_frame["round_volume"] = trade_frame.groupby("round_id")["quantity"].transform("sum")

    trade_frame["market_round_trade_seq"] = trade_frame.groupby(["market_id", "round_id"]).cumcount() + 1
    return trade_frame


def _build_trader_panel(trade_panel: pd.DataFrame, market_roles: pd.DataFrame, markets: pd.DataFrame) -> pd.DataFrame:
    base = market_roles[
        [
            "session_id",
            "market_id",
            "participant_id",
            "role_tier",
            "endowment_tokens",
            "starting_balance",
            "final_balance",
            "yes_held",
            "no_held",
        ]
    ].copy()
    base = _attach_market_columns(base, markets)
    base["is_whale"] = np.isclose(pd.to_numeric(base["endowment_tokens"], errors="coerce"), 400.0)
    base["is_informed"] = base["role_tier"].eq("informed")
    base["is_practice"] = False

    trade_summary = _summarize_trades_by_participant_market(trade_panel)
    trader_panel = base.merge(trade_summary, on=["session_id", "market_id", "participant_id"], how="left")
    trader_panel = trader_panel.sort_values(["session_id", "market_number", "participant_id"], kind="mergesort")
    trader_panel["trade_count"] = trader_panel["trade_count"].fillna(0).astype(int)
    trader_panel["yes_ratio"] = trader_panel["yes_ratio"].fillna(np.nan)
    trader_panel["no_ratio"] = trader_panel["no_ratio"].fillna(np.nan)
    return trader_panel


def _build_round_panel(
    rounds: pd.DataFrame,
    trade_panel: pd.DataFrame,
    signals: pd.DataFrame,
    market_roles: pd.DataFrame,
    markets: pd.DataFrame,
) -> pd.DataFrame:
    round_panel = rounds.rename(columns={"id": "round_id"}).copy()
    if "round_id" not in round_panel.columns and "id" in round_panel.columns:
        round_panel = round_panel.rename(columns={"id": "round_id"})
    round_panel = _attach_market_columns(round_panel, markets)
    round_panel["is_practice"] = False

    round_trade_summary = _summarize_trades_by_round(trade_panel, market_roles)
    delivered_signal_summary = _summarize_signals_by_round(signals)

    round_panel = round_panel.merge(round_trade_summary, on=["round_id"], how="left")
    round_panel = round_panel.merge(delivered_signal_summary, on=["round_id"], how="left")

    round_panel = round_panel.sort_values(["session_id", "market_number", "round_number"], kind="mergesort").reset_index(drop=True)

    round_panel["trade_count"] = round_panel["trade_count"].fillna(0).astype(int)
    round_panel["round_volume"] = round_panel["round_volume"].fillna(0.0)
    round_panel["participant_count"] = round_panel["participant_count"].fillna(0).astype(int)
    round_panel["whale_volume_share"] = round_panel["whale_volume_share"].fillna(np.nan)
    round_panel["informed_trade_share"] = round_panel["informed_trade_share"].fillna(np.nan)
    round_panel["abs_deviation_benchmark"] = (round_panel["closing_price"] - round_panel["bayesian_benchmark"]).abs()
    round_panel["signed_deviation_benchmark"] = round_panel["closing_price"] - round_panel["bayesian_benchmark"]
    round_panel["opening_abs_deviation_benchmark"] = (round_panel["opening_price"] - round_panel["bayesian_benchmark"]).abs()
    round_panel["aggregation_gap"] = round_panel["closing_price"] - round_panel["avg_delivered_posterior"]
    round_panel["rei"] = np.where(
        round_panel["opening_abs_deviation_benchmark"] > 0,
        (round_panel["opening_abs_deviation_benchmark"] - round_panel["abs_deviation_benchmark"]) / round_panel["opening_abs_deviation_benchmark"],
        np.nan,
    )

    round_panel["prior_closing_price"] = round_panel.groupby("market_id")["closing_price"].shift(1)
    round_panel["lagged_price_change"] = round_panel["opening_price"] - round_panel["prior_closing_price"]
    round_panel["price_change"] = round_panel["closing_price"] - round_panel["opening_price"]
    return round_panel


def _build_crra_panel(
    trader_panel: pd.DataFrame,
    market_roles: pd.DataFrame,
    risk_elicitations: pd.DataFrame,
    markets: pd.DataFrame,
    participants: pd.DataFrame,
    quiz_attempts: pd.DataFrame,
    debrief_responses: pd.DataFrame,
    tournament_rankings: pd.DataFrame,
) -> pd.DataFrame:
    base = trader_panel[
        [
            "session_id",
            "market_id",
            "participant_id",
            "market_number",
            "scenario_id",
            "stage",
            "role_tier",
            "is_informed",
            "is_whale",
            "trade_count",
            "avg_quantity",
            "yes_ratio",
            "no_ratio",
            "avg_abs_price_impact",
            "avg_entry_deviation_from_benchmark",
            "directional_accuracy",
        ]
    ].copy()

    returns = market_roles[["session_id", "market_id", "participant_id", "endowment_tokens", "starting_balance", "final_balance"]].copy()
    returns["return_tokens"] = pd.to_numeric(returns["final_balance"], errors="coerce") - pd.to_numeric(returns["endowment_tokens"], errors="coerce")
    returns["return_ratio"] = np.where(
        pd.to_numeric(returns["endowment_tokens"], errors="coerce") != 0,
        returns["return_tokens"] / pd.to_numeric(returns["endowment_tokens"], errors="coerce"),
        np.nan,
    )

    risk = risk_elicitations.copy()
    if "raw_choices" in risk.columns:
        parsed = risk["raw_choices"].map(_parse_raw_choices)
        risk["risk_choice_pattern"] = parsed.map(_choice_pattern)
        risk["risk_monotone"] = parsed.map(_is_monotone_pattern)
    else:
        risk["risk_choice_pattern"] = np.nan
        risk["risk_monotone"] = np.nan
    risk = risk.rename(columns={"switch_point": "switch_point"})

    crra_panel = base.merge(returns, on=["session_id", "market_id", "participant_id"], how="left")
    crra_panel = crra_panel.merge(
        risk[["session_id", "participant_id", "switch_point", "raw_choices", "risk_choice_pattern", "risk_monotone"]],
        on=["session_id", "participant_id"],
        how="left",
    )

    crra_panel = crra_panel.merge(participants, left_on="participant_id", right_on="id", how="left", suffixes=("", "_participant"))
    crra_panel = crra_panel.merge(
        quiz_attempts[["session_id", "participant_id", "quiz_name", "attempts", "final_correct"]],
        on=["session_id", "participant_id"],
        how="left",
    )
    crra_panel = crra_panel.merge(
        debrief_responses[["session_id", "participant_id", "answers"]],
        on=["session_id", "participant_id"],
        how="left",
    )
    crra_panel = crra_panel.merge(
        tournament_rankings[["session_id", "participant_id", "total_tokens", "rank", "prize_eur"]],
        on=["session_id", "participant_id"],
        how="left",
    )

    crra_panel = crra_panel.sort_values(["session_id", "market_number", "participant_id"], kind="mergesort").reset_index(drop=True)
    crra_panel["is_practice"] = False
    return crra_panel


def _summarize_trades_by_participant_market(trade_panel: pd.DataFrame) -> pd.DataFrame:
    if trade_panel.empty:
        return pd.DataFrame(columns=["session_id", "market_id", "participant_id"])

    def _directional_accuracy(group: pd.DataFrame) -> float:
        price_gap = group["bayesian_benchmark"] - group["price_before"]
        direction = group["direction"].astype(str).str.lower()
        correct = np.where(
            price_gap > 0,
            direction.eq("yes"),
            np.where(price_gap < 0, direction.eq("no"), 0.5),
        )
        correct = pd.Series(correct, index=group.index)
        return float(correct.mean()) if len(correct) else np.nan

    summary = (
        trade_panel.groupby(["session_id", "market_id", "participant_id"], dropna=False)
        .apply(
            lambda group: pd.Series(
                {
                    "trade_count": int(len(group)),
                    "total_quantity": float(group["quantity"].sum()),
                    "avg_quantity": float(group["quantity"].mean()) if len(group) else np.nan,
                    "yes_ratio": float((group["direction"].astype(str).str.lower() == "yes").mean()) if len(group) else np.nan,
                    "no_ratio": float((group["direction"].astype(str).str.lower() == "no").mean()) if len(group) else np.nan,
                    "avg_abs_price_impact": float(group["trade_impact"].mean()) if len(group) else np.nan,
                    "avg_entry_deviation_from_benchmark": float((group["entry_deviation_from_benchmark"].abs()).mean()) if len(group) else np.nan,
                    "directional_accuracy": _directional_accuracy(group) if len(group) else np.nan,
                    "avg_cost": float(group["cost"].mean()) if len(group) else np.nan,
                    "rounds_traded": int(group["round_id"].nunique()),
                }
            )
        )
        .reset_index()
    )
    return summary


def _summarize_trades_by_round(trade_panel: pd.DataFrame, market_roles: pd.DataFrame) -> pd.DataFrame:
    if trade_panel.empty:
        return pd.DataFrame(columns=["round_id"])

    enriched = trade_panel.copy()
    if "is_whale" not in enriched.columns or "is_informed" not in enriched.columns:
        role_lookup = market_roles[["market_id", "participant_id", "role_tier", "endowment_tokens"]].copy()
        role_lookup["is_whale"] = np.isclose(pd.to_numeric(role_lookup["endowment_tokens"], errors="coerce"), 400.0)
        role_lookup["is_informed"] = role_lookup["role_tier"].eq("informed")
        enriched = enriched.merge(
            role_lookup[["market_id", "participant_id", "is_whale", "is_informed"]],
            on=["market_id", "participant_id"],
            how="left",
            suffixes=("", "_role"),
        )

    def _share(series: pd.Series, mask: pd.Series) -> float:
        total = pd.to_numeric(series, errors="coerce").sum()
        if not np.isfinite(total) or total == 0:
            return np.nan
        part = pd.to_numeric(series.where(mask, 0), errors="coerce").sum()
        return float(part / total)

    summary = (
        enriched.groupby("round_id", dropna=False)
        .apply(
            lambda group: pd.Series(
                {
                    "trade_count": int(len(group)),
                    "round_volume": float(group["quantity"].sum()),
                    "participant_count": int(group["participant_id"].nunique()),
                    "whale_volume_share": _share(group["quantity"], group["is_whale"].fillna(False)),
                    "informed_trade_share": _share(group["quantity"], group["is_informed"].fillna(False)),
                }
            )
        )
        .reset_index()
    )
    return summary


def _summarize_signals_by_round(signals: pd.DataFrame) -> pd.DataFrame:
    if signals.empty:
        return pd.DataFrame(columns=["round_id", "avg_delivered_posterior", "delivered_signal_count"])

    delivered = signals.loc[signals["delivered"]].copy()
    if delivered.empty:
        return pd.DataFrame(columns=["round_id", "avg_delivered_posterior", "delivered_signal_count"])

    summary = (
        delivered.groupby("round_id", dropna=False)["posterior"]
        .agg(avg_delivered_posterior="mean", delivered_signal_count="size")
        .reset_index()
    )
    return summary


def _groupwise_zscore(frame: pd.DataFrame, group_col: str, value_col: str) -> pd.Series:
    values = pd.to_numeric(frame[value_col], errors="coerce")
    grouped = frame.groupby(group_col, dropna=False)[value_col]
    means = grouped.transform("mean")
    stds = grouped.transform(lambda s: s.std(ddof=0))
    z = (values - means) / stds.replace(0, np.nan)
    return z.fillna(0.0)


def _coerce_numeric_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    frame = frame.copy()
    for col in columns:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def _coerce_bool(value: Any) -> Any:
    if isinstance(value, pd.Series):
        lowered = value.astype(str).str.strip().str.lower()
        mapping = {"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False}
        out = lowered.map(mapping)
        return out.fillna(value if value.dtype == bool else False).astype(bool)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "t"}:
        return True
    if text in {"false", "0", "no", "n", "f", ""}:
        return False
    return bool(value)


def _parse_raw_choices(raw_choices: Any) -> dict[str, str] | None:
    if not isinstance(raw_choices, str) or not raw_choices.strip():
        return None
    try:
        parsed = ast.literal_eval(raw_choices)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    out: dict[str, str] = {}
    for key, value in parsed.items():
        out[str(key)] = str(value)
    return out


def _choice_pattern(parsed_choices: dict[str, str] | None) -> str | None:
    if not parsed_choices:
        return None
    ordered = [parsed_choices.get(str(i)) for i in range(1, 11)]
    if any(choice is None for choice in ordered):
        return None
    return "".join(ordered)


def _is_monotone_pattern(pattern: str | None) -> bool | None:
    if pattern is None:
        return None
    seen_b = False
    for choice in pattern:
        if choice == "B":
            seen_b = True
        elif seen_b and choice == "A":
            return False
    return True
