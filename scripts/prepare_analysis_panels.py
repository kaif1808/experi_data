from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_analysis_helpers import build_analysis_manifest, build_analysis_panels, load_tables, validate_analysis_design


DEFAULT_DATA_DIR = "experiment_2"
DEFAULT_OUT_DIR = "results/cache/panels"
DEFAULT_MANIFEST = "results/analysis_manifest.json"

PANEL_FILENAMES = {
    "market_panel": "market_panel.csv",
    "trader_panel": "trader_panel.csv",
    "round_panel": "round_panel.csv",
    "crra_panel": "crra_panel.csv",
    "trade_panel": "trade_panel.csv",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare canonical Valdoria analysis panels.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Input export directory (default: experiment_2)")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Directory for cached panel CSVs")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Path for the reproducibility manifest JSON")
    return parser.parse_args(argv)


def write_panels(panels: dict[str, object], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for panel_name, filename in PANEL_FILENAMES.items():
        frame = panels[panel_name]
        path = out_dir / filename
        frame.to_csv(path, index=False)


def write_manifest(manifest: dict[str, object], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    manifest_path = Path(args.manifest)

    try:
        tables = load_tables(data_dir)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    panels = build_analysis_panels(tables)
    design = validate_analysis_design(tables, panels)
    if design["errors"]:
        for error in design["errors"]:
            print(error, file=sys.stderr)
        return 1

    write_panels(panels, out_dir)
    manifest = build_analysis_manifest(tables, panels)
    manifest["design_warnings"] = design["warnings"]
    manifest["design_errors"] = design["errors"]
    manifest["confounds"] = design.get("confounds", {})
    write_manifest(manifest, manifest_path)

    print(f"Wrote panels to {out_dir}")
    print(f"Wrote manifest to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
