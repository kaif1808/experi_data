from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_analysis_helpers import build_analysis_panels, load_tables, session_folds


def test_load_tables_shapes():
    tables = load_tables("experiment_2")
    assert tables["sessions"].shape[0] == 3
    assert tables["markets"].shape[0] == 15
    assert tables["rounds"].shape[0] == 63
    assert tables["trades"].shape[0] == 5751


def test_build_analysis_panels_expected_columns():
    tables = load_tables("experiment_2")
    panels = build_analysis_panels(tables)

    assert set(panels) == {"trader_panel", "round_panel", "crra_panel", "trade_panel"}

    trader_cols = panels["trader_panel"].columns
    round_cols = panels["round_panel"].columns
    crra_cols = panels["crra_panel"].columns
    trade_cols = panels["trade_panel"].columns

    assert {"is_informed", "is_whale", "trade_count", "avg_abs_price_impact", "directional_accuracy", "avg_entry_deviation_from_benchmark", "yes_ratio", "avg_quantity"}.issubset(trader_cols)
    assert {"abs_deviation_benchmark", "rei", "whale_volume_share", "informed_trade_share", "avg_delivered_posterior", "aggregation_gap", "round_volume", "trade_count"}.issubset(round_cols)
    assert {"is_informed", "is_whale", "stage", "switch_point", "return_ratio", "trade_count", "avg_quantity"}.issubset(crra_cols)
    assert {"quantity_zscore", "impact_zscore_within_round", "entry_deviation_from_benchmark", "cumulative_trade_seq", "stage", "role_tier"}.issubset(trade_cols)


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
