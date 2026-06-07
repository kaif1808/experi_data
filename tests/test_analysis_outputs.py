from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import nbformat


ROOT = Path(__file__).resolve().parents[1]


def prepare_workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    notebooks_dst = workspace / "notebooks"
    results_dst = workspace / "results"
    cache_dst = results_dst / "cache" / "panels"

    results_dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "notebooks", notebooks_dst)
    shutil.copytree(ROOT / "results" / "cache" / "panels", cache_dst)
    shutil.copy2(ROOT / "results" / "analysis_manifest.json", results_dst / "analysis_manifest.json")
    return workspace


def notebook_code(notebook_path: Path) -> str:
    nb = nbformat.read(notebook_path, as_version=4)
    return "\n\n".join(cell.source for cell in nb.cells if cell.cell_type == "code")


def run_python_notebook(notebook_path: Path, cwd: Path) -> subprocess.CompletedProcess[str]:
    script_path = cwd / f"__run_{notebook_path.stem}.py"
    script_path.write_text(notebook_code(notebook_path), encoding="utf-8")
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    return subprocess.run(
        [sys.executable, str(script_path)],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
        env=env,
    )


def run_r_notebook(notebook_path: Path, cwd: Path) -> subprocess.CompletedProcess[str]:
    script_path = cwd / f"__run_{notebook_path.stem}.R"
    script_path.write_text(notebook_code(notebook_path), encoding="utf-8")
    return subprocess.run(
        ["Rscript", str(script_path)],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )


def assert_files_exist(base: Path, relative_paths: list[str]):
    missing = [rel for rel in relative_paths if not (base / rel).exists()]
    assert not missing, f"Missing expected outputs: {missing}"


def test_tier1_notebook_writes_expected_outputs(tmp_path):
    workspace = prepare_workspace(tmp_path)
    result = run_r_notebook(workspace / "notebooks" / "01_tier1_econometric_baseline.ipynb", workspace / "notebooks")
    assert result.returncode == 0, result.stderr

    assert_files_exist(
        workspace,
        [
            "results/tables/tier1/sample_audit.csv",
            "results/tables/tier1/design_confounds.csv",
            "results/tables/tier1/efficiency_by_stage.csv",
            "results/tables/tier1/convergence_by_market.csv",
            "results/tables/tier1/error_decomposition.csv",
            "results/tables/tier1/return_distributions.csv",
            "results/tables/tier1/gini_market_summary.csv",
            "results/tables/tier1/gini_nonparametric_tests.csv",
            "results/figures/tier1/sample_audit.png",
            "results/figures/tier1/design_confounds.png",
            "results/figures/tier1/efficiency_by_stage.png",
            "results/figures/tier1/convergence_by_market.png",
            "results/figures/tier1/posterior_consensus_diagnostics.png",
            "results/figures/tier1/return_distributions.png",
            "results/figures/tier1/gini_change_by_stage.png",
        ],
    )

    gini_summary = pd.read_csv(workspace / "results" / "tables" / "tier1" / "gini_market_summary.csv")
    assert {"gini_start", "gini_end", "gini_change"}.issubset(gini_summary.columns)
    assert gini_summary["gini_change"].notna().any()

    gini_tests = pd.read_csv(workspace / "results" / "tables" / "tier1" / "gini_nonparametric_tests.csv")
    assert {"wilcoxon_signed_rank", "sign_test", "kruskal_wallis"}.issubset(set(gini_tests["test"]))


def test_tier2_notebook_writes_expected_outputs(tmp_path):
    workspace = prepare_workspace(tmp_path)
    result = run_python_notebook(workspace / "notebooks" / "02_tier2_ml_mechanisms.ipynb", workspace / "notebooks")
    assert result.returncode == 0, result.stderr

    assert_files_exist(
        workspace,
        [
            "results/tables/tier2/informed_role_cv.csv",
            "results/tables/tier2/cross_stage_portability.csv",
            "results/tables/tier2/round_mispricing_cv.csv",
            "results/tables/tier2/leakage_ablation.csv",
            "results/tables/tier2/return_prediction.csv",
            "results/tables/tier2/permutation_importance.csv",
            "results/tables/tier2/shap_summary.csv",
            "results/tables/tier2/anomaly_scores.csv",
            "results/tables/tier2/strategy_consistency.csv",
            "results/figures/tier2/informed_role_cv.png",
            "results/figures/tier2/round_mispricing_models.png",
            "results/figures/tier2/return_prediction.png",
            "results/figures/tier2/permutation_importance.png",
            "results/figures/tier2/shap_summary.png",
            "results/figures/tier2/strategy_consistency.png",
        ],
    )


def test_tier3_notebook_writes_expected_outputs(tmp_path):
    workspace = prepare_workspace(tmp_path)
    result = run_python_notebook(workspace / "notebooks" / "03_tier3_heterogeneity_protocol.ipynb", workspace / "notebooks")
    assert result.returncode == 0, result.stderr

    assert_files_exist(
        workspace,
        [
            "results/tables/tier3/overlap_diagnostics.csv",
            "results/tables/tier3/risk_moderation.csv",
            "results/tables/tier3/interaction_regressions.csv",
            "results/tables/tier3/forest_diagnostic.csv",
            "results/tables/tier3/post_treatment_sensitivity.csv",
            "results/tables/tier3/session_efficiency_risk.csv",
            "results/tables/tier3/confirmatory_protocol.csv",
            "results/tables/tier3/power_specification.csv",
            "results/figures/tier3/overlap_diagnostics.png",
            "results/figures/tier3/risk_moderation.png",
            "results/figures/tier3/interaction_regressions.png",
            "results/figures/tier3/forest_diagnostic.png",
            "results/figures/tier3/post_treatment_sensitivity.png",
            "results/figures/tier3/session_efficiency_risk.png",
        ],
    )
