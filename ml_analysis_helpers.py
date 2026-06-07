from __future__ import annotations

import ast
import hashlib
import json
from datetime import datetime, timezone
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
    market_panel = _build_market_panel(official_markets, round_panel, trade_detail, market_roles, market_resolutions)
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
        "market_panel": market_panel.reset_index(drop=True),
        "trader_panel": trader_panel.reset_index(drop=True),
        "round_panel": round_panel.reset_index(drop=True),
        "crra_panel": crra_panel.reset_index(drop=True),
        "trade_panel": trade_detail.reset_index(drop=True),
    }
    return panels


def participant_folds(panel: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return leave-one-participant-out folds for ``panel``."""

    if panel.empty or "participant_id" not in panel.columns:
        return []

    participant_ids = pd.Index(panel["participant_id"].dropna().unique())
    try:
        participant_ids = participant_ids.sort_values()
    except Exception:
        participant_ids = pd.Index(sorted(participant_ids.astype(str).tolist()))

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for participant_id in participant_ids:
        test_mask = panel["participant_id"] == participant_id
        test_idx = np.flatnonzero(test_mask.to_numpy())
        train_idx = np.flatnonzero((~test_mask).to_numpy())
        if len(test_idx) and len(train_idx):
            folds.append((train_idx, test_idx))
    return folds


def validate_analysis_design(tables: dict[str, pd.DataFrame], panels: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Validate the exported experiment design and canonical panels."""

    required_tables = {
        "sessions",
        "participants",
        "participant_sessions",
        "markets",
        "rounds",
        "trades",
        "signals",
        "market_roles",
        "market_resolutions",
        "risk_elicitations",
        "quiz_attempts",
        "debrief_responses",
        "tournament_rankings",
    }
    required_panels = {"market_panel", "trader_panel", "round_panel", "crra_panel", "trade_panel"}

    missing_tables = sorted(required_tables - set(tables))
    missing_panels = sorted(required_panels - set(panels))

    warnings: list[str] = []
    errors: list[str] = []
    confounds: dict[str, Any] = {}

    if missing_tables:
        errors.append(f"Missing required tables: {', '.join(missing_tables)}")
    if missing_panels:
        errors.append(f"Missing required panels: {', '.join(missing_panels)}")

    counts = {
        "sessions": int(tables.get("sessions", pd.DataFrame()).shape[0]),
        "markets": int((panels.get("market_panel", pd.DataFrame()).shape[0] if "market_panel" in panels else 0)),
        "rounds": int((panels.get("round_panel", pd.DataFrame()).shape[0] if "round_panel" in panels else 0)),
        "participant_market_rows": int((panels.get("trader_panel", pd.DataFrame()).shape[0] if "trader_panel" in panels else 0)),
        "trades": int((panels.get("trade_panel", pd.DataFrame()).shape[0] if "trade_panel" in panels else 0)),
    }

    if counts["sessions"] != 3:
        warnings.append(f"Expected 3 sessions, found {counts['sessions']}.")
    if counts["markets"] != 12:
        warnings.append(f"Expected 12 official markets, found {counts['markets']}.")
    if counts["rounds"] != 60:
        warnings.append(f"Expected 60 official rounds, found {counts['rounds']}.")
    if counts["participant_market_rows"] != 108:
        warnings.append(f"Expected 108 official participant-market rows, found {counts['participant_market_rows']}.")
    if counts["trades"] != 5626:
        warnings.append(f"Expected 5,626 official trades, found {counts['trades']}.")

    official_markets = tables.get("markets", pd.DataFrame()).copy()
    if not official_markets.empty and "is_practice" in official_markets.columns:
        official_markets["is_practice"] = _coerce_bool(official_markets["is_practice"])
        practice_count = int(official_markets["is_practice"].sum())
        if practice_count:
            warnings.append(f"Filtered {practice_count} practice markets from the canonical panels.")

        official = official_markets.loc[~official_markets["is_practice"]].copy()
        if {"stage", "scenario_id"}.issubset(official.columns):
            stage_scenario = official.groupby("stage")["scenario_id"].nunique(dropna=False)
            confounds["stage_scenario_perfect"] = bool((stage_scenario <= 1).all())
            if (stage_scenario > 1).any():
                warnings.append("Observed stage/scenario variation; the current export is not perfectly confounded on that dimension.")
            else:
                warnings.append("Observed perfect confounding between stage and scenario in the official sample.")
        if {"stage", "market_number"}.issubset(official.columns):
            stage_market = official.groupby("stage")["market_number"].nunique(dropna=False)
            confounds["stage_market_order_perfect"] = bool((stage_market <= 1).all())
            if (stage_market > 1).any():
                warnings.append("Observed stage/market-order variation; the current export is not perfectly confounded on that dimension.")
            else:
                warnings.append("Observed perfect confounding between stage and market order in the official sample.")
        if {"stage", "true_probability"}.issubset(official.columns):
            stage_prob = official.groupby("stage")["true_probability"].nunique(dropna=False)
            confounds["stage_true_probability_perfect"] = bool((stage_prob <= 1).all())
            if (stage_prob > 1).any():
                warnings.append("Observed stage/probability variation; the current export is not perfectly confounded on that dimension.")
            else:
                warnings.append("Observed perfect confounding between stage and true probability in the official sample.")

    if "trade_panel" in panels and "is_practice" in panels["trade_panel"].columns and panels["trade_panel"]["is_practice"].any():
        errors.append("Trade panel unexpectedly includes practice-market rows.")
    if "round_panel" in panels and "is_practice" in panels["round_panel"].columns and panels["round_panel"]["is_practice"].any():
        errors.append("Round panel unexpectedly includes practice-market rows.")
    if "trader_panel" in panels and "is_practice" in panels["trader_panel"].columns and panels["trader_panel"]["is_practice"].any():
        errors.append("Trader panel unexpectedly includes practice-market rows.")
    if "crra_panel" in panels and "is_practice" in panels["crra_panel"].columns and panels["crra_panel"]["is_practice"].any():
        errors.append("CRRA panel unexpectedly includes practice-market rows.")
    if "market_panel" in panels and "is_practice" in panels["market_panel"].columns and panels["market_panel"]["is_practice"].any():
        errors.append("Market panel unexpectedly includes practice-market rows.")

    key_checks = {
        "market_panel": ["market_id", "session_id", "market_number", "stage", "true_probability"],
        "round_panel": ["round_id", "market_id", "session_id", "market_number", "stage", "true_probability"],
        "trader_panel": ["market_id", "participant_id", "session_id", "market_number", "stage"],
        "crra_panel": ["market_id", "participant_id", "session_id", "market_number", "stage", "return_ratio"],
        "trade_panel": ["trade_id", "round_id", "market_id", "participant_id", "session_id", "market_number", "stage"],
    }
    for panel_name, required_cols in key_checks.items():
        panel = panels.get(panel_name)
        if panel is None or panel.empty:
            continue
        missing_cols = [col for col in required_cols if col not in panel.columns]
        if missing_cols:
            errors.append(f"{panel_name} is missing required columns: {', '.join(missing_cols)}")
            continue
        missing_rows = int(panel[required_cols].isna().any(axis=1).sum())
        if missing_rows:
            errors.append(f"{panel_name} has {missing_rows} rows with missing join keys or core design fields.")

    if "participant_sessions" in tables and not tables["participant_sessions"].empty and "session_id" in tables["participant_sessions"].columns:
        expected_participant_rows = int(tables["participant_sessions"].shape[0])
        if expected_participant_rows != 27:
            warnings.append(f"Expected 27 participant-session rows, found {expected_participant_rows}.")

    return {
        "counts": counts,
        "warnings": warnings,
        "errors": errors,
        "missing_tables": missing_tables,
        "missing_panels": missing_panels,
        "confounds": confounds,
    }


def build_analysis_manifest(tables: dict[str, pd.DataFrame], panels: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Build a reproducibility manifest for the canonical analysis panels."""

    design = validate_analysis_design(tables, panels)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": 42,
        "input_hashes": {name: _frame_hash(frame) for name, frame in sorted(tables.items())},
        "output_hashes": {name: _frame_hash(frame) for name, frame in sorted(panels.items())},
        "row_counts": {name: int(frame.shape[0]) for name, frame in sorted(panels.items())},
        "design_warnings": design["warnings"],
        "design_errors": design["errors"],
        "counts": design["counts"],
    }
    return manifest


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
    trade_frame = _add_treatment_flags(trade_frame)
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
    base = _add_treatment_flags(base)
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
    delivered_signal_summary = _summarize_signals_by_round(signals, market_roles)

    round_panel = round_panel.merge(round_trade_summary, on=["round_id"], how="left")
    round_panel = round_panel.merge(delivered_signal_summary, on=["round_id"], how="left")

    round_panel = round_panel.sort_values(["session_id", "market_number", "round_number"], kind="mergesort").reset_index(drop=True)

    round_panel["trade_count"] = round_panel["trade_count"].fillna(0).astype(int)
    round_panel["round_volume"] = round_panel["round_volume"].fillna(0.0)
    round_panel["participant_count"] = round_panel["participant_count"].fillna(0).astype(int)
    round_panel["whale_volume_share"] = round_panel["whale_volume_share"].fillna(np.nan)
    round_panel["informed_trade_share"] = round_panel["informed_trade_share"].fillna(np.nan)
    round_panel = _add_treatment_flags(round_panel)
    round_panel["posterior_consensus_equal"] = round_panel["avg_delivered_posterior"].fillna(round_panel["true_probability"])
    round_panel["posterior_consensus_endowment"] = round_panel["weighted_delivered_posterior"].fillna(round_panel["true_probability"])
    round_panel["total_error_signed"] = round_panel["closing_price"] - round_panel["true_probability"]
    round_panel["aggregation_error_signed"] = round_panel["closing_price"] - round_panel["posterior_consensus_equal"]
    round_panel["signal_error_signed"] = round_panel["posterior_consensus_equal"] - round_panel["true_probability"]
    round_panel["abs_deviation_benchmark"] = (round_panel["closing_price"] - round_panel["bayesian_benchmark"]).abs()
    round_panel["signed_deviation_benchmark"] = round_panel["closing_price"] - round_panel["bayesian_benchmark"]
    round_panel["opening_abs_deviation_benchmark"] = (round_panel["opening_price"] - round_panel["bayesian_benchmark"]).abs()
    round_panel["aggregation_gap"] = round_panel["closing_price"] - round_panel["avg_delivered_posterior"]
    round_panel["round_improvement_index"] = np.where(
        round_panel["opening_abs_deviation_benchmark"] > 0,
        (round_panel["opening_abs_deviation_benchmark"] - round_panel["abs_deviation_benchmark"]) / round_panel["opening_abs_deviation_benchmark"],
        np.nan,
    )
    round_panel["rei"] = round_panel["round_improvement_index"]

    round_panel["prior_closing_price"] = round_panel.groupby("market_id")["closing_price"].shift(1)
    round_panel["lagged_price_change"] = round_panel["opening_price"] - round_panel["prior_closing_price"]
    round_panel["price_change"] = round_panel["closing_price"] - round_panel["opening_price"]
    return round_panel


def _build_market_panel(
    markets: pd.DataFrame,
    round_panel: pd.DataFrame,
    trade_panel: pd.DataFrame,
    market_roles: pd.DataFrame,
    market_resolutions: pd.DataFrame,
) -> pd.DataFrame:
    if markets.empty:
        return markets.copy()

    market_panel = markets.rename(columns={"id": "market_id"}).copy()
    market_panel = _add_treatment_flags(market_panel)
    market_panel["is_practice"] = _coerce_bool(market_panel.get("is_practice", False))

    final_rounds = (
        round_panel.sort_values(["market_id", "round_number"], kind="mergesort")
        .groupby("market_id", as_index=False)
        .tail(1)
        .copy()
    )
    final_rounds = final_rounds[
        [
            "market_id",
            "round_id",
            "round_number",
            "opening_price",
            "closing_price",
            "bayesian_benchmark",
            "true_probability",
            "posterior_consensus_equal",
            "posterior_consensus_endowment",
            "total_error_signed",
            "aggregation_error_signed",
            "signal_error_signed",
            "round_improvement_index",
            "rei",
            "abs_deviation_benchmark",
            "signed_deviation_benchmark",
            "round_volume",
            "trade_count",
            "participant_count",
            "whale_volume_share",
            "informed_trade_share",
        ]
    ].copy()
    final_rounds = final_rounds.rename(
        columns={
            "round_id": "final_round_id",
            "round_number": "final_round_number",
            "opening_price": "final_opening_price",
            "closing_price": "final_closing_price",
            "bayesian_benchmark": "final_bayesian_benchmark",
            "true_probability": "final_true_probability",
            "posterior_consensus_equal": "posterior_consensus_equal",
            "posterior_consensus_endowment": "posterior_consensus_endowment",
            "total_error_signed": "total_error_signed",
            "aggregation_error_signed": "aggregation_error_signed",
            "signal_error_signed": "signal_error_signed",
            "round_improvement_index": "round_improvement_index",
            "rei": "rei",
            "abs_deviation_benchmark": "final_abs_deviation_benchmark",
            "signed_deviation_benchmark": "final_signed_deviation_benchmark",
            "round_volume": "round_volume",
            "trade_count": "trade_count",
            "participant_count": "participant_count",
            "whale_volume_share": "whale_volume_share",
            "informed_trade_share": "informed_trade_share",
        }
    )

    market_summary = (
        trade_panel.groupby("market_id", dropna=False)
        .agg(
            trade_count=("trade_id", "size"),
            trade_volume=("quantity", "sum"),
            avg_trade_quantity=("quantity", "mean"),
            avg_trade_impact=("trade_impact", "mean"),
            avg_entry_deviation_from_benchmark=("entry_deviation_from_benchmark", lambda s: float(np.abs(pd.to_numeric(s, errors="coerce")).mean())),
        )
        .reset_index()
    )

    market_panel = market_panel.merge(final_rounds, on="market_id", how="left")
    market_panel = market_panel.merge(market_summary, on="market_id", how="left", suffixes=("", "_trade"))
    market_panel = market_panel.merge(market_roles.groupby("market_id", dropna=False).agg(
        participant_count_roles=("participant_id", "nunique"),
        informed_count=("role_tier", lambda s: int((s == "informed").sum())),
        whale_count=("endowment_tokens", lambda s: int(np.isclose(pd.to_numeric(s, errors="coerce"), 400.0).sum())),
    ).reset_index(), on="market_id", how="left")
    market_panel = market_panel.merge(market_resolutions, on="market_id", how="left")

    market_panel["posterior_consensus_equal"] = pd.to_numeric(market_panel["posterior_consensus_equal"], errors="coerce")
    market_panel["posterior_consensus_endowment"] = pd.to_numeric(market_panel["posterior_consensus_endowment"], errors="coerce")
    market_panel["total_error_signed"] = pd.to_numeric(market_panel["total_error_signed"], errors="coerce")
    market_panel["aggregation_error_signed"] = pd.to_numeric(market_panel["aggregation_error_signed"], errors="coerce")
    market_panel["signal_error_signed"] = pd.to_numeric(market_panel["signal_error_signed"], errors="coerce")
    market_panel["round_improvement_index"] = pd.to_numeric(market_panel["round_improvement_index"], errors="coerce")
    market_panel["rei"] = pd.to_numeric(market_panel["rei"], errors="coerce")
    market_panel["opening_price"] = pd.to_numeric(market_panel["final_opening_price"], errors="coerce")
    market_panel["closing_price"] = pd.to_numeric(market_panel["final_closing_price"], errors="coerce")
    market_panel["bayesian_benchmark"] = pd.to_numeric(market_panel["final_bayesian_benchmark"], errors="coerce")
    market_panel["round_number"] = pd.to_numeric(market_panel["final_round_number"], errors="coerce")
    market_panel["is_practice"] = _coerce_bool(market_panel["is_practice"])
    market_panel = market_panel.sort_values(["session_id", "market_number"], kind="mergesort").reset_index(drop=True)
    return market_panel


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
            "has_informed",
            "has_whale",
            "has_both",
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
    crra_panel = _add_treatment_flags(crra_panel)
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


def _summarize_signals_by_round(signals: pd.DataFrame, market_roles: pd.DataFrame) -> pd.DataFrame:
    if signals.empty:
        return pd.DataFrame(columns=["round_id", "avg_delivered_posterior", "weighted_delivered_posterior", "delivered_signal_count"])

    delivered = signals.loc[signals["delivered"]].copy()
    if delivered.empty:
        return pd.DataFrame(columns=["round_id", "avg_delivered_posterior", "weighted_delivered_posterior", "delivered_signal_count"])

    if "endowment_tokens" not in delivered.columns and not market_roles.empty:
        delivered = delivered.merge(
            market_roles[["market_id", "participant_id", "endowment_tokens"]],
            on=["market_id", "participant_id"],
            how="left",
        )
    if "endowment_tokens" not in delivered.columns:
        delivered["endowment_tokens"] = np.nan
    delivered["endowment_tokens"] = pd.to_numeric(delivered["endowment_tokens"], errors="coerce")
    delivered["posterior"] = pd.to_numeric(delivered["posterior"], errors="coerce")

    summary = (
        delivered.groupby("round_id", dropna=False)["posterior"]
        .agg(avg_delivered_posterior="mean", delivered_signal_count="size")
        .reset_index()
    )
    weighted = (
        delivered.groupby("round_id", dropna=False)
        .apply(
            lambda group: pd.Series(
                {
                    "weighted_delivered_posterior": _weighted_mean(group["posterior"], group["endowment_tokens"]),
                }
            )
        )
        .reset_index()
    )
    summary = summary.merge(weighted, on="round_id", how="left")
    return summary


def _add_treatment_flags(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if "stage" not in frame.columns:
        frame["has_informed"] = False
        frame["has_whale"] = False
        frame["has_both"] = False
        return frame

    stage = pd.to_numeric(frame["stage"], errors="coerce")
    frame["has_informed"] = stage.isin([2, 4])
    frame["has_whale"] = stage.isin([3, 4])
    frame["has_both"] = stage.eq(4)
    return frame


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce")
    weights = pd.to_numeric(weights, errors="coerce")
    valid = values.notna() & weights.notna()
    if not valid.any():
        return np.nan
    valid_values = values.loc[valid]
    valid_weights = weights.loc[valid]
    total_weight = float(valid_weights.sum())
    if not np.isfinite(total_weight) or total_weight == 0:
        return float(valid_values.mean()) if valid_values.notna().any() else np.nan
    return float(np.average(valid_values, weights=valid_weights))


def _frame_hash(frame: pd.DataFrame) -> str:
    if frame.empty:
        payload = b"empty"
    else:
        normalized = frame.copy()
        normalized = normalized.sort_index(axis=1)
        csv_bytes = normalized.to_csv(index=False, lineterminator="\n").encode("utf-8")
        payload = csv_bytes
    return hashlib.sha256(payload).hexdigest()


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
