from __future__ import annotations

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = {
    "01_tier1_econometric_baseline.ipynb": {
        "kernel": "ark",
        "headings": [
            "Tier 1 Econometric Baseline",
            "Limitations",
            "exploratory",
            "not causal",
        ],
    },
    "02_tier2_ml_mechanisms.ipynb": {
        "kernel": "python3",
        "headings": [
            "Tier 2 ML Mechanisms",
            "Limitations",
            "exploratory",
            "not causal interpretation",
        ],
    },
    "03_tier3_heterogeneity_protocol.ipynb": {
        "kernel": "python3",
        "headings": [
            "Tier 3 Heterogeneity and Protocol",
            "Limitations and Protocol",
            "heterogeneous-association diagnostic",
            "causal language is not permitted",
        ],
    },
}

PROHIBITED_PHRASES = [
    "causal treatment effect",
    "did estimate",
    "diD estimate",
]


def notebook_sources(path: Path) -> list[str]:
    nb = nbformat.read(path, as_version=4)
    return [cell.source for cell in nb.cells]


def test_notebooks_use_expected_kernels_and_headings():
    for filename, spec in NOTEBOOKS.items():
        path = ROOT / "notebooks" / filename
        nb = nbformat.read(path, as_version=4)
        assert nb.metadata.kernelspec.name == spec["kernel"]

        text = "\n".join(cell.source for cell in nb.cells if cell.cell_type == "markdown").lower()
        for heading in spec["headings"]:
            assert heading.lower() in text


def test_notebooks_do_not_use_prohibited_current_claims():
    for filename in NOTEBOOKS:
        text = "\n".join(notebook_sources(ROOT / "notebooks" / filename)).lower()
        for phrase in PROHIBITED_PHRASES:
            assert phrase.lower() not in text
