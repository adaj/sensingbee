#!/usr/bin/env python3
"""Reproducible Newcastle benchmark runner for RQ1 (Geo Ablation), RQ2 (Sparsity), and RQ3 (Leakage).

Usage:
    PYTHONPATH=src python3 scripts/run_newcastle_study.py --out results/newcastle_study
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from sensingbee import (
    CVStrategy,
    ExperimentSpec,
    FakeMapMethod,
    KDEKernel,
    ModelName,
    load_newcastle_demo_dataset,
    run_experiment,
)


def _format_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [
            f"{v:.4f}" if isinstance(v, float) and pd.notna(v) else ("" if pd.isna(v) else str(v))
            for v in row.tolist()
        ]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _escape_latex(text: str) -> str:
    """Escape special LaTeX characters safely."""
    for ch, rep in [
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("^", "\\textasciicircum{}"),
    ]:
        text = text.replace(ch, rep)
    return text


def _format_latex_table(df: pd.DataFrame, caption: str, label: str) -> str:
    if df.empty:
        return ""
    cols = list(df.columns)
    col_spec = "l" * min(3, len(cols)) + "r" * max(0, len(cols) - 3)
    escaped_cols = [_escape_latex(str(c)) for c in cols]
    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\hline",
        " & ".join(escaped_cols) + " \\\\",
        "\\hline",
    ]
    for _, row in df.iterrows():
        cells: list[str] = []
        for v in row.tolist():
            if pd.isna(v):
                cells.append("--")
            elif isinstance(v, float):
                cells.append(f"{v:.3f}")
            else:
                cells.append(_escape_latex(str(v)))
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def run_study(
    out_dir: Path,
    variables: list[str],
    cv_strategy: CVStrategy = "spatial_block",
    models: list[ModelName] | None = None,
    kde_kernel: KDEKernel = "gaussian",
    fake_map_method: FakeMapMethod = "rotate_shift",
    n_fake_replicates: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Run RQ1, RQ2, and RQ3 experiments across variables and write artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_newcastle_demo_dataset()
    model_list: list[ModelName] = models or [
        "idw",
        "ordinary_kriging",
        "rfsi",
        "regression_kriging",
    ]

    rq1_rows: list[dict[str, Any]] = []
    rq2_rows: list[dict[str, Any]] = []
    rq3_rows: list[dict[str, Any]] = []
    full_payload: dict[str, Any] = {
        "dataset": dataset.summarize().model_dump(),
        "cv_strategy": cv_strategy,
        "seed": seed,
        "variables": {},
    }

    for var in variables:
        spec = ExperimentSpec(
            dataset_id=dataset.dataset_id,
            target_variable=var,
            models=model_list,
            cv_strategy=cv_strategy,
            n_splits=5,
            geo_feature_mode="kde",
            kde_kernel=kde_kernel,
            kde_bandwidths_m=[100.0, 300.0, 1000.0],
            tune_bandwidth_nested=True,
            run_geo_ablation=True,
            fake_map_method=fake_map_method,
            n_fake_map_replicates=n_fake_replicates,
            run_sparsity_stress_test=True,
            sparsity_fractions=[1.0, 0.75, 0.50, 0.25],
            random_state=seed,
        )
        res = run_experiment(dataset, spec)

        full_payload["variables"][var] = {
            "experiment_id": res.experiment_id,
            "timestamp_used": res.timestamp_used,
            "best_model": res.best_model,
            "selected_bandwidth_m": res.selected_bandwidth_m,
            "geo_categories_used": res.geo_categories_used,
            "aoa_coverage_fraction": res.aoa_coverage_fraction,
            "aoa_threshold": res.aoa_threshold,
            "geo_warnings": res.geo_warnings,
            "summary_notes": res.summary_notes,
            "metrics": [m.model_dump() for m in res.metrics],
            "leakage_comparison": [m.model_dump() for m in res.leakage_comparison],
            "geo_ablation": [r.model_dump() for r in res.geo_ablation],
            "sparsity_curve": [s.model_dump() for s in res.sparsity_curve],
        }

        for row in res.geo_ablation:
            rq1_rows.append({"variable": var, **row.model_dump()})

        for sp in res.sparsity_curve:
            rq2_rows.append({"variable": var, **sp.model_dump()})

        comp_by_model = {m.model: m for m in res.leakage_comparison}
        for m in res.metrics:
            comp = comp_by_model.get(m.model)
            # Always orient spatial_rmse vs random_kfold ablation_rmse regardless of primary CV
            if m.cv_strategy == "random_kfold" and comp is not None:
                spatial_m, random_m = comp, m
            else:
                spatial_m, random_m = m, comp
            rq3_rows.append(
                {
                    "variable": var,
                    "model": m.model,
                    "spatial_cv": spatial_m.cv_strategy,
                    "spatial_rmse": spatial_m.rmse,
                    "spatial_r2": spatial_m.r2,
                    "spatial_picp": spatial_m.picp,
                    "ablation_cv": random_m.cv_strategy if random_m else None,
                    "ablation_rmse": random_m.rmse if random_m else None,
                    "ablation_r2": random_m.r2 if random_m else None,
                    "optimism_gap_rmse": (
                        round(spatial_m.rmse - random_m.rmse, 4)
                        if random_m is not None
                        else None
                    ),
                }
            )

    rq1_df = pd.DataFrame(rq1_rows)
    rq2_df = pd.DataFrame(rq2_rows)
    rq3_df = pd.DataFrame(rq3_rows)

    (out_dir / "study_results.json").write_text(
        json.dumps(full_payload, indent=2), encoding="utf-8"
    )
    rq1_df.to_csv(out_dir / "rq1_geo_ablation.csv", index=False)
    rq2_df.to_csv(out_dir / "rq2_sparsity_curve.csv", index=False)
    rq3_df.to_csv(out_dir / "rq3_leakage_ablation.csv", index=False)

    rq1_latex = (
        _format_latex_table(
            rq1_df[
                [
                    "variable",
                    "geo_mode",
                    "model",
                    "rmse",
                    "rmse_std",
                    "r2",
                    "delta_rmse_vs_none",
                    "delta_rmse_vs_fake_map",
                ]
            ],
            caption="RQ1: Geographic feature ablation vs. Spatial Placebo (Fake Map Control).",
            label="tab:rq1_geo_ablation",
        )
        if not rq1_df.empty
        else "% No RQ1 rows."
    )
    rq3_latex = (
        _format_latex_table(
            rq3_df[
                [
                    "variable",
                    "model",
                    "spatial_rmse",
                    "ablation_rmse",
                    "optimism_gap_rmse",
                    "spatial_r2",
                    "ablation_r2",
                ]
            ],
            caption="RQ3: Spatial CV vs. Random K-Fold leakage optimism gap.",
            label="tab:rq3_leakage",
        )
        if not rq3_df.empty
        else "% No RQ3 rows."
    )

    md_sections = [
        "# Newcastle Urban Observatory Benchmark Study",
        "",
        f"- CV strategy: `{cv_strategy}`",
        f"- KDE kernel: `{kde_kernel}` | Fake map method: `{fake_map_method}` ({n_fake_replicates} replicates)",
        f"- Random seed: `{seed}`",
        "",
        "## RQ1 — Geographic Representation & Spatial Placebo Ablation",
        "",
        _format_markdown_table(rq1_df),
        "",
        "```latex",
        rq1_latex,
        "```",
        "",
        "## RQ2 — Sensor Network Sparsity Stress Test",
        "",
        _format_markdown_table(rq2_df),
        "",
        "## RQ3 — Spatial CV vs. Random K-Fold Leakage Ablation",
        "",
        _format_markdown_table(rq3_df),
        "",
        "```latex",
        rq3_latex,
        "```",
        "",
    ]
    (out_dir / "summary_tables.md").write_text("\n".join(md_sections), encoding="utf-8")
    return full_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the reproducible Newcastle SensingBee benchmark (RQ1, RQ2, RQ3)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/newcastle_study"),
        help="Output directory for JSON, CSV, and Markdown/LaTeX tables.",
    )
    parser.add_argument(
        "--variables",
        nargs="+",
        default=["NO2", "PM2.5", "Temperature", "Humidity"],
        help="Target variables to benchmark.",
    )
    parser.add_argument(
        "--cv-strategy",
        choices=["loso", "spatial_block", "random_kfold"],
        default="spatial_block",
        help="Primary spatial cross-validation strategy.",
    )
    parser.add_argument(
        "--kernel",
        choices=["gaussian", "quartic"],
        default="gaussian",
        help="KDE kernel function.",
    )
    parser.add_argument(
        "--fake-method",
        choices=["rotate_shift", "toroidal_shift"],
        default="rotate_shift",
        help="Spatial Placebo transformation method.",
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=3,
        help="Number of fake-map placebo replicates.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed.",
    )
    args = parser.parse_args()

    payload = run_study(
        out_dir=args.out,
        variables=list(args.variables),
        cv_strategy=args.cv_strategy,
        kde_kernel=args.kernel,
        fake_map_method=args.fake_method,
        n_fake_replicates=args.replicates,
        seed=args.seed,
    )
    print(f"Study complete. Artifacts written to: {args.out.resolve()}")
    for var, info in payload["variables"].items():
        ab = {r["geo_mode"]: r for r in info["geo_ablation"]}
        kde_r = ab.get("kde", {})
        fake_r = ab.get("fake_map_control", {})
        none_r = ab.get("none", {})
        print(
            f"  {var:12s} | best={info['best_model']:18s} | h={info['selected_bandwidth_m']}m | "
            f"KDE={kde_r.get('rmse')} vs None={none_r.get('rmse')} vs Fake={fake_r.get('rmse')}"
        )


if __name__ == "__main__":
    main()
