"""Build a self-contained static GitHub Pages bundle for SensingBee v2.

Usage:
    PYTHONPATH=src python3 scripts/build_static_site.py --out site
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

from sensingbee import ExperimentSpec, __version__, load_newcastle_demo_dataset, run_experiment

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_SRC = REPO_ROOT / "src" / "sensingbee" / "ui" / "static"


def _precompute_specs(dataset_id: str) -> list[tuple[str, ExperimentSpec]]:
    """Curated set of Newcastle runs so variable, CV, and geo-mode switches work instantaneously."""
    specs: list[tuple[str, ExperimentSpec]] = []

    # 1. All 4 variables under spatial_block + KDE (with Geo Ablation + Sparsity)
    for var in ["NO2", "PM2.5", "Temperature", "Humidity"]:
        key = f"{var}__spatial_block__kde"
        specs.append(
            (
                key,
                ExperimentSpec(
                    dataset_id=dataset_id,
                    target_variable=var,
                    models=["idw", "ordinary_kriging", "rfsi", "regression_kriging"],
                    cv_strategy="spatial_block",
                    n_splits=5,
                    geo_feature_mode="kde",
                    kde_bandwidths_m=[100.0, 300.0, 1000.0],
                    tune_bandwidth_nested=True,
                    run_geo_ablation=True,
                    n_fake_map_replicates=3,
                    run_sparsity_stress_test=True,
                    grid_resolution_m=500.0,
                    suggest_new_sensors=5,
                    random_state=42,
                ),
            )
        )

    # 2. NO2 under LOSO + KDE (with Geo Ablation + Sparsity)
    specs.append(
        (
            "NO2__loso__kde",
            ExperimentSpec(
                dataset_id=dataset_id,
                target_variable="NO2",
                models=["idw", "ordinary_kriging", "rfsi", "regression_kriging"],
                cv_strategy="loso",
                geo_feature_mode="kde",
                kde_bandwidths_m=[100.0, 300.0, 1000.0],
                tune_bandwidth_nested=True,
                run_geo_ablation=True,
                n_fake_map_replicates=3,
                run_sparsity_stress_test=True,
                grid_resolution_m=500.0,
                suggest_new_sensors=5,
                random_state=42,
            ),
        )
    )

    # 3. NO2 under spatial_block across alternative geo modes (cell_count, fake_map_control, none)
    for geo_mode in ["cell_count", "fake_map_control", "none"]:
        key = f"NO2__spatial_block__{geo_mode}"
        specs.append(
            (
                key,
                ExperimentSpec(
                    dataset_id=dataset_id,
                    target_variable="NO2",
                    models=["idw", "ordinary_kriging", "rfsi", "regression_kriging"],
                    cv_strategy="spatial_block",
                    n_splits=5,
                    include_urban_features=(geo_mode != "none"),
                    geo_feature_mode=geo_mode,  # type: ignore[arg-type]
                    kde_bandwidths_m=[100.0, 300.0, 1000.0],
                    tune_bandwidth_nested=True,
                    run_geo_ablation=True,
                    n_fake_map_replicates=3,
                    run_sparsity_stress_test=False,
                    grid_resolution_m=500.0,
                    suggest_new_sensors=5,
                    random_state=42,
                ),
            )
        )

    return specs


def build_static_site(out_dir: Path, quick: bool = False) -> Path:
    """Copy UI assets with relative paths and precompute Newcastle JSON bundle."""
    if not STATIC_SRC.exists() or not STATIC_SRC.is_dir():
        raise FileNotFoundError(f"Static UI source directory does not exist: {STATIC_SRC}")

    resolved_out = out_dir.resolve()
    if resolved_out in {Path("/"), REPO_ROOT.resolve(), STATIC_SRC.resolve()}:
        raise ValueError(f"Refusing to overwrite protected directory: {resolved_out}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy UI static files
    for src_file in STATIC_SRC.iterdir():
        if src_file.is_file():
            dst_file = out_dir / src_file.name
            if src_file.name == "index.html":
                html = src_file.read_text(encoding="utf-8")
                # Rewrite FastAPI /static/ mount paths to relative ./ paths for GitHub Pages subpaths
                html = re.sub(r"""(href|src)=(["'])/static/""", r"\1=\2./", html)
                html = re.sub(r"""url\((["']?)/static/""", r"url(\1./", html)
                dst_file.write_text(html, encoding="utf-8")
            else:
                shutil.copy2(src_file, dst_file)

    # Disable Jekyll on GitHub Pages so all static assets & JSONs are served verbatim
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    data_dir = out_dir / "static-data"
    data_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_newcastle_demo_dataset()
    summary = dataset.summarize()

    specs = _precompute_specs(dataset.dataset_id)
    if quick:
        specs = specs[:2]

    manifest_entries: list[dict[str, Any]] = []
    for key, spec in specs:
        result = run_experiment(dataset, spec)
        filename = f"{key.replace('.', '_')}.json"
        (data_dir / filename).write_text(
            json.dumps(result.model_dump(mode="json"), separators=(",", ":")),
            encoding="utf-8",
        )
        manifest_entries.append(
            {
                "key": key,
                "file": filename,
                "target_variable": spec.target_variable,
                "cv_strategy": spec.cv_strategy,
                "geo_feature_mode": spec.geo_feature_mode,
                "best_model": result.best_model,
                "selected_bandwidth_m": result.selected_bandwidth_m,
            }
        )
        print(
            f"[static-build] {filename}: best={result.best_model}, "
            f"h*={result.selected_bandwidth_m}, cells={len(result.grid_predictions)}"
        )

    manifest = {
        "version": __version__,
        "mode": "static",
        "default_key": manifest_entries[0]["key"],
        "dataset": summary.model_dump(mode="json"),
        "experiments": manifest_entries,
    }
    (data_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(f"Static GitHub Pages site built at: {out_dir} ({len(manifest_entries)} precomputed runs)")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SensingBee static GitHub Pages bundle.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "site", help="Output directory")
    parser.add_argument("--quick", action="store_true", help="Precompute only 2 runs (for fast smoke tests)")
    args = parser.parse_args()
    build_static_site(args.out, quick=args.quick)


if __name__ == "__main__":
    main()
