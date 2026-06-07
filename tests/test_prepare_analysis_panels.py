from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "prepare_analysis_panels.py"


def run_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )


def test_prepare_analysis_panels_writes_panels_and_manifest(tmp_path):
    out_dir = tmp_path / "panels"
    manifest_path = tmp_path / "analysis_manifest.json"

    result = run_cli("--data-dir", "experiment_2", "--out-dir", str(out_dir), "--manifest", str(manifest_path), cwd=ROOT)
    assert result.returncode == 0, result.stderr

    expected_files = {
        "market_panel.csv",
        "trader_panel.csv",
        "round_panel.csv",
        "crra_panel.csv",
        "trade_panel.csv",
    }
    assert {path.name for path in out_dir.glob("*.csv")} == expected_files
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text())
    assert manifest["random_seed"] == 42
    assert manifest["row_counts"]["market_panel"] == 12
    assert manifest["row_counts"]["round_panel"] == 60
    assert manifest["row_counts"]["trader_panel"] == 108
    assert manifest["row_counts"]["crra_panel"] == 108
    assert manifest["row_counts"]["trade_panel"] == 5626
    assert len(manifest["design_warnings"]) >= 3
    assert manifest["design_errors"] == []


def test_prepare_analysis_panels_is_deterministic_except_timestamp(tmp_path):
    out_dir = tmp_path / "panels"
    manifest_path = tmp_path / "analysis_manifest.json"

    first = run_cli("--data-dir", "experiment_2", "--out-dir", str(out_dir), "--manifest", str(manifest_path), cwd=ROOT)
    assert first.returncode == 0, first.stderr
    first_manifest = json.loads(manifest_path.read_text())

    second = run_cli("--data-dir", "experiment_2", "--out-dir", str(out_dir), "--manifest", str(manifest_path), cwd=ROOT)
    assert second.returncode == 0, second.stderr
    second_manifest = json.loads(manifest_path.read_text())

    assert first_manifest["output_hashes"] == second_manifest["output_hashes"]
    assert first_manifest["row_counts"] == second_manifest["row_counts"]
    assert first_manifest["generated_at"] != second_manifest["generated_at"]


def test_prepare_analysis_panels_fails_on_missing_tables(tmp_path):
    missing_dir = tmp_path / "missing"
    missing_dir.mkdir()

    result = run_cli("--data-dir", str(missing_dir), "--out-dir", str(tmp_path / "panels"), "--manifest", str(tmp_path / "manifest.json"), cwd=ROOT)
    assert result.returncode != 0
    assert "Could not find a CSV" in (result.stderr + result.stdout)
