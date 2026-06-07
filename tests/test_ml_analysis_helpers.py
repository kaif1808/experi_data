from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_analysis_helpers import (
    build_analysis_panels,
    build_analysis_manifest,
    load_tables,
    participant_folds,
    session_folds,
    validate_analysis_design,
)


def test_load_tables_shapes():
    tables = load_tables("experiment_2")
    assert tables["sessions"].shape[0] == 3
    assert tables["markets"].shape[0] == 15
    assert tables["rounds"].shape[0] == 63
    assert tables["trades"].shape[0] == 5751


def test_build_analysis_panels_expected_columns():
    tables = load_tables("experiment_2")
    panels = build_analysis_panels(tables)

    assert set(panels) == {"market_panel", "trader_panel", "round_panel", "crra_panel", "trade_panel"}

    assert len(panels["market_panel"]) == 12
    assert len(panels["round_panel"]) == 60
    assert len(panels["trader_panel"]) == 108
    assert len(panels["crra_panel"]) == 108
    assert len(panels["trade_panel"]) == 5626

    market_cols = panels["market_panel"].columns
    trader_cols = panels["trader_panel"].columns
    round_cols = panels["round_panel"].columns
    crra_cols = panels["crra_panel"].columns
    trade_cols = panels["trade_panel"].columns

    assert {"has_informed", "has_whale", "has_both", "total_error_signed", "aggregation_error_signed", "signal_error_signed", "posterior_consensus_equal", "posterior_consensus_endowment"}.issubset(market_cols)
    assert {"is_informed", "is_whale", "has_informed", "has_whale", "has_both", "trade_count", "avg_abs_price_impact", "directional_accuracy", "avg_entry_deviation_from_benchmark", "yes_ratio", "avg_quantity"}.issubset(trader_cols)
    assert {"has_informed", "has_whale", "has_both", "abs_deviation_benchmark", "rei", "round_improvement_index", "whale_volume_share", "informed_trade_share", "avg_delivered_posterior", "posterior_consensus_equal", "posterior_consensus_endowment", "aggregation_gap", "round_volume", "trade_count"}.issubset(round_cols)
    assert {"is_informed", "is_whale", "has_informed", "has_whale", "has_both", "stage", "switch_point", "return_ratio", "trade_count", "avg_quantity", "risk_monotone"}.issubset(crra_cols)
    assert {"has_informed", "has_whale", "has_both", "quantity_zscore", "impact_zscore_within_round", "entry_deviation_from_benchmark", "cumulative_trade_seq", "stage", "role_tier"}.issubset(trade_cols)


def test_canonical_treatment_flags_and_error_decomposition():
    tables = load_tables("experiment_2")
    panels = build_analysis_panels(tables)

    for panel_name in ("market_panel", "round_panel", "trader_panel", "crra_panel", "trade_panel"):
        panel = panels[panel_name]
        assert panel["is_practice"].eq(False).all()
        assert panel["has_informed"].equals(panel["stage"].isin({2, 4}))
        assert panel["has_whale"].equals(panel["stage"].isin({3, 4}))
        assert panel["has_both"].equals(panel["stage"].eq(4))

    round_panel = panels["round_panel"]
    assert ((round_panel["total_error_signed"] - round_panel["aggregation_error_signed"] - round_panel["signal_error_signed"]).abs() < 1e-12).all()
    assert (round_panel.loc[round_panel["opening_abs_deviation_benchmark"].eq(0), "round_improvement_index"].isna()).all()
    assert round_panel["rei"].equals(round_panel["round_improvement_index"])


def test_market_panel_posterior_consensus_fields_are_distinct_from_benchmark():
    tables = load_tables("experiment_2")
    panels = build_analysis_panels(tables)

    market_panel = panels["market_panel"]
    assert {"posterior_consensus_equal", "posterior_consensus_endowment"}.issubset(market_panel.columns)
    assert "posterior_bayesian_benchmark" not in market_panel.columns
    assert "final_bayesian_benchmark" in market_panel.columns
    assert market_panel["posterior_consensus_equal"].notna().any()
    assert market_panel["posterior_consensus_endowment"].notna().any()


def test_participant_folds_are_leave_one_participant_out():
    tables = load_tables("experiment_2")
    panels = build_analysis_panels(tables)
    folds = list(participant_folds(panels["crra_panel"]))

    assert len(folds) == 9
    for train_idx, test_idx in folds:
        train_participants = set(panels["crra_panel"].iloc[train_idx]["participant_id"])
        test_participants = set(panels["crra_panel"].iloc[test_idx]["participant_id"])
        assert len(test_participants) == 1
        assert train_participants.isdisjoint(test_participants)


def test_validate_analysis_design_reports_confounding_and_counts():
    tables = load_tables("experiment_2")
    panels = build_analysis_panels(tables)
    design = validate_analysis_design(tables, panels)

    assert design["counts"]["sessions"] == 3
    assert design["counts"]["markets"] == 12
    assert design["counts"]["rounds"] == 60
    assert design["counts"]["participant_market_rows"] == 108
    assert design["counts"]["trades"] == 5626
    assert any("perfect confounding" in warning.lower() for warning in design["warnings"])
    assert any("practice" in warning.lower() for warning in design["warnings"])


def test_build_analysis_manifest_is_serializable():
    tables = load_tables("experiment_2")
    panels = build_analysis_panels(tables)
    manifest = build_analysis_manifest(tables, panels)

    assert "input_hashes" in manifest
    assert "output_hashes" in manifest
    assert "row_counts" in manifest
    assert manifest["row_counts"]["trade_panel"] == 5626


def test_practice_markets_excluded_from_panels():
    tables = load_tables("experiment_2")
    panels = build_analysis_panels(tables)

    for name in ("trader_panel", "round_panel", "crra_panel", "trade_panel"):
        panel = panels[name]
        assert "is_practice" in panel.columns
        assert panel["is_practice"].eq(False).all()


def test_session_folds_are_leave_one_session_out():
    tables = load_tables("experiment_2")
    panels = build_analysis_panels(tables)
    folds = list(session_folds(panels["trader_panel"]))

    assert len(folds) == 3
    for train_idx, test_idx in folds:
        train_sessions = set(panels["trader_panel"].iloc[train_idx]["session_id"])
        test_sessions = set(panels["trader_panel"].iloc[test_idx]["session_id"])
        assert len(test_sessions) == 1
        assert train_sessions.isdisjoint(test_sessions)


def test_quarto_notebook_exists():
    assert Path("valdoria_ml_analysis.qmd").exists()
