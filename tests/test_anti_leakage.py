"""Strict mathematical anti-leakage verification tests for SensingBee v2."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sensingbee.dataset import load_newcastle_demo_dataset
from sensingbee.evaluation import evaluate_model_cv, iter_spatial_splits
from sensingbee.features import SpatialNeighborTransformer
from sensingbee.pipeline import run_experiment
from sensingbee.schemas import CVStrategy, ExperimentSpec, ModelName


ALL_MODELS: tuple[ModelName, ...] = (
    "idw",
    "ordinary_kriging",
    "rfsi",
    "hist_gb",
    "regression_kriging",
)


def _make_synthetic_network(
    n_sensors: int = 24,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, dict]:
    """Build a deterministic metric-CRS sensor network with urban & auxiliary features."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0.0, 8000.0, size=n_sensors)
    ys = rng.uniform(0.0, 8000.0, size=n_sensors)
    coords = np.column_stack([xs, ys])
    names = np.array([f"SENSOR_{i:02d}" for i in range(n_sensors)], dtype=str)

    urban = pd.DataFrame(
        {
            "urban_core": np.exp(-((xs - 4000.0) ** 2 + (ys - 4000.0) ** 2) / (2 * 2500.0**2)),
            "road_proxy": np.exp(-((xs - 4000.0) ** 2) / (2 * 900.0**2)),
            "green_proxy": np.clip(ys / 8000.0, 0.0, 1.0),
        }
    )

    y = (
        25.0
        + 18.0 * urban["urban_core"].to_numpy()
        + 10.0 * urban["road_proxy"].to_numpy()
        - 6.0 * urban["green_proxy"].to_numpy()
        + 2.5 * np.sin(xs / 1500.0)
        + rng.normal(0.0, 0.8, size=n_sensors)
    )
    aux_temp = 10.0 + 1.8 * urban["urban_core"].to_numpy() + rng.normal(0.0, 0.3, size=n_sensors)
    aux_data = {
        "Temperature": (coords.copy(), aux_temp.copy(), names.copy()),
    }
    return names, coords, urban, y, aux_data


@pytest.mark.parametrize("strategy", ["loso", "spatial_block"])
def test_strict_fold_isolation_single_and_repeated_sensors(strategy: CVStrategy) -> None:
    """No sensor name ever appears in both train and test sets of any spatial CV fold."""
    # Include multiple observations (e.g. 2 timestamps) per sensor to ensure group-level isolation
    base_names, base_coords, _, _, _ = _make_synthetic_network(n_sensors=20, seed=7)
    names = np.concatenate([base_names, base_names])
    coords = np.vstack([base_coords, base_coords])

    splits = list(
        iter_spatial_splits(
            sensor_names=names,
            coords_metric=coords,
            strategy=strategy,
            n_splits=5,
            random_state=42,
        )
    )
    assert len(splits) >= 5

    seen_test_rows: list[int] = []
    for train_idx, test_idx in splits:
        assert len(train_idx) > 0 and len(test_idx) > 0
        train_sensors = set(names[train_idx].tolist())
        test_sensors = set(names[test_idx].tolist())
        assert train_sensors.isdisjoint(test_sensors), (
            f"Leakage detected under {strategy}: shared sensors {train_sensors & test_sensors}"
        )
        assert set(train_idx.tolist()).isdisjoint(set(test_idx.tolist()))
        seen_test_rows.extend(test_idx.tolist())

    # Every observation is evaluated exactly once out-of-fold
    assert sorted(seen_test_rows) == list(range(len(names)))


@pytest.mark.parametrize("strategy", ["loso", "spatial_block"])
@pytest.mark.parametrize("model_name", ALL_MODELS)
def test_perturbation_proof_zero_target_leakage(
    model_name: ModelName,
    strategy: CVStrategy,
) -> None:
    """Perturbing a test sensor's target by +1e5 has ZERO effect on its fold's OOF predictions."""
    names, coords, urban, y, aux_data = _make_synthetic_network(n_sensors=24, seed=42)
    n_splits = 4
    model_kwargs = {"k_neighbors": 5, "idw_power": 2.0, "random_state": 42}

    _, oof_base, _, _ = evaluate_model_cv(
        model_name=model_name,
        coords_metric=coords,
        X_urban=urban,
        y=y,
        sensor_names=names,
        strategy=strategy,
        n_splits=n_splits,
        aux_data=aux_data,
        model_kwargs=model_kwargs,
        random_state=42,
    )

    # Identify the exact test fold containing sensor index 7
    target_idx = 7
    splits = list(
        iter_spatial_splits(
            names, coords, strategy=strategy, n_splits=n_splits, random_state=42
        )
    )
    matching_folds = [test_idx for _, test_idx in splits if target_idx in test_idx]
    assert len(matching_folds) == 1
    target_fold_test_idx = matching_folds[0]

    # Inject massive +1e5 perturbation on the held-out sensor
    y_perturbed = y.copy()
    y_perturbed[target_idx] += 1e5

    _, oof_pert, _, _ = evaluate_model_cv(
        model_name=model_name,
        coords_metric=coords,
        X_urban=urban,
        y=y_perturbed,
        sensor_names=names,
        strategy=strategy,
        n_splits=n_splits,
        aux_data=aux_data,
        model_kwargs=model_kwargs,
        random_state=42,
    )

    # Zero leakage: OOF prediction for the perturbed sensor AND every sensor in its test block
    # must be identical (bit-for-bit / exact floating-point equality)
    np.testing.assert_allclose(
        oof_base[target_fold_test_idx],
        oof_pert[target_fold_test_idx],
        rtol=0.0,
        atol=1e-12,
        err_msg=(
            f"Target leakage detected in {model_name} under {strategy}: "
            f"perturbing sensor {target_idx} changed test-fold OOF predictions!"
        ),
    )
    assert oof_base[target_idx] == oof_pert[target_idx]


@pytest.mark.parametrize("model_name", ["rfsi", "hist_gb", "regression_kriging"])
def test_perturbation_proof_zero_auxiliary_cross_sensor_leakage(
    model_name: ModelName,
) -> None:
    """Perturbing a test sensor's auxiliary variable by +1e5 has ZERO effect on its OOF prediction."""
    names, coords, urban, y, aux_data = _make_synthetic_network(n_sensors=20, seed=99)
    model_kwargs = {"k_neighbors": 5, "idw_power": 2.0, "random_state": 42}

    _, oof_base, _, _ = evaluate_model_cv(
        model_name=model_name,
        coords_metric=coords,
        X_urban=urban,
        y=y,
        sensor_names=names,
        strategy="spatial_block",
        n_splits=4,
        aux_data=aux_data,
        model_kwargs=model_kwargs,
        random_state=42,
    )

    target_idx = 3
    splits = list(
        iter_spatial_splits(names, coords, strategy="spatial_block", n_splits=4, random_state=42)
    )
    target_fold_test_idx = [test_idx for _, test_idx in splits if target_idx in test_idx][0]

    aux_coords, aux_vals, aux_names = aux_data["Temperature"]
    aux_vals_pert = aux_vals.copy()
    aux_vals_pert[target_idx] += 1e5
    aux_data_pert = {"Temperature": (aux_coords.copy(), aux_vals_pert, aux_names.copy())}

    _, oof_pert, _, _ = evaluate_model_cv(
        model_name=model_name,
        coords_metric=coords,
        X_urban=urban,
        y=y,
        sensor_names=names,
        strategy="spatial_block",
        n_splits=4,
        aux_data=aux_data_pert,
        model_kwargs=model_kwargs,
        random_state=42,
    )

    np.testing.assert_allclose(
        oof_base[target_fold_test_idx],
        oof_pert[target_fold_test_idx],
        rtol=0.0,
        atol=1e-12,
        err_msg=f"Auxiliary cross-sensor leakage detected in {model_name}!",
    )


def test_spatial_neighbor_transformer_strictly_excludes_self() -> None:
    """Perturbing training point i's target or aux value has ZERO effect on row i's features."""
    _, coords, _, y, aux_data = _make_synthetic_network(n_sensors=18, seed=17)
    aux_coords, aux_vals, _ = aux_data["Temperature"]

    tf_base = SpatialNeighborTransformer(
        k_neighbors=5,
        idw_power=2.0,
        include_target_neighbors=True,
        include_individual_neighbors=True,
    )
    tf_base.fit(
        coords,
        y_target=y,
        aux_coords_by_var={"Temperature": aux_coords},
        aux_values_by_var={"Temperature": aux_vals},
    )
    feats_base = tf_base.transform(coords, query_is_train=True)

    # Strict self-exclusion implies nearest training neighbor distance > 0 for distinct points
    assert np.all(feats_base["nearest_sensor_m"].to_numpy() > 0.0)
    assert np.all(feats_base["aux_temperature_nearest_m"].to_numpy() > 0.0)

    # Perturb point i's target and auxiliary values by +1e5 and verify row i is UNCHANGED
    for i in (0, 5, 17):
        y_pert = y.copy()
        y_pert[i] += 1e5
        aux_pert = aux_vals.copy()
        aux_pert[i] += 1e5

        tf_pert = SpatialNeighborTransformer(
            k_neighbors=5,
            idw_power=2.0,
            include_target_neighbors=True,
            include_individual_neighbors=True,
        )
        tf_pert.fit(
            coords,
            y_target=y_pert,
            aux_coords_by_var={"Temperature": aux_coords},
            aux_values_by_var={"Temperature": aux_pert},
        )
        feats_pert = tf_pert.transform(coords, query_is_train=True)

        np.testing.assert_allclose(
            feats_base.iloc[i].to_numpy(dtype=float),
            feats_pert.iloc[i].to_numpy(dtype=float),
            rtol=0.0,
            atol=0.0,
            err_msg=f"Self-leakage detected in SpatialNeighborTransformer for row {i}!",
        )


def test_run_experiment_populates_leakage_comparison() -> None:
    """Running a spatial CV experiment populates side-by-side random_kfold leakage_comparison."""
    ds = load_newcastle_demo_dataset()
    spec = ExperimentSpec(
        dataset_id=ds.dataset_id,
        target_variable="NO2",
        models=["idw", "ordinary_kriging", "rfsi"],
        cv_strategy="spatial_block",
        n_splits=4,
        grid_resolution_m=1000.0,
        suggest_new_sensors=3,
        random_state=42,
    )
    result = run_experiment(ds, spec)

    assert len(result.metrics) == 3
    assert all(m.cv_strategy == "spatial_block" for m in result.metrics)

    assert len(result.leakage_comparison) == 3
    assert all(m.cv_strategy == "random_kfold" for m in result.leakage_comparison)
    assert [m.model for m in result.leakage_comparison] == ["idw", "ordinary_kriging", "rfsi"]
    for m in result.leakage_comparison:
        assert np.isfinite(m.rmse) and m.rmse >= 0.0
        assert np.isfinite(m.mae) and m.mae >= 0.0
        assert np.isfinite(m.r2)
