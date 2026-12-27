"""In-memory store for loaded SensorDataset instances and cached ExperimentResult runs."""

from __future__ import annotations

import threading
from typing import Any

from sensingbee.schemas import DatasetSummary, ExperimentResult


DEMO_DATASET_ID = "newcastle-demo"


def summarize_dataset(dataset: Any) -> DatasetSummary:
    """Extract a validated DatasetSummary from a SensorDataset-like object."""
    for attr in ("summarize", "summary", "to_summary"):
        if hasattr(dataset, attr):
            member = getattr(dataset, attr)
            raw = member() if callable(member) else member
            if isinstance(raw, DatasetSummary):
                return raw
            return DatasetSummary.model_validate(raw)
    raise TypeError(
        f"Dataset object of type {type(dataset).__name__} does not expose summarize()/summary()."
    )


def _extract_dataset_id(dataset: Any, summary: DatasetSummary | None = None) -> str:
    """Resolve the dataset identifier from a SensorDataset instance."""
    dataset_id = getattr(dataset, "dataset_id", None)
    if isinstance(dataset_id, str) and dataset_id:
        return dataset_id
    if summary is not None and summary.dataset_id:
        return summary.dataset_id
    return summarize_dataset(dataset).dataset_id


class ExperimentStore:
    """Thread-safe in-memory registry of datasets and experiment results.

    Lazily initializes the built-in ``newcastle-demo`` dataset on first access
    via :func:`sensingbee.dataset.load_newcastle_demo_dataset`.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._datasets: dict[str, Any] = {}
        self._experiments: dict[str, ExperimentResult] = {}
        self._demo_initialized: bool = False

    def _ensure_demo_loaded(self) -> None:
        """Lazily load the built-in Newcastle Urban Observatory demo dataset once."""
        with self._lock:
            if self._demo_initialized and DEMO_DATASET_ID in self._datasets:
                return
            if not self._demo_initialized:
                from sensingbee.dataset import load_newcastle_demo_dataset

                demo_ds = load_newcastle_demo_dataset()
                summary = summarize_dataset(demo_ds)
                ds_id = _extract_dataset_id(demo_ds, summary)
                self._datasets[ds_id] = demo_ds
                if ds_id != DEMO_DATASET_ID:
                    self._datasets[DEMO_DATASET_ID] = demo_ds
                self._demo_initialized = True

    def reset_newcastle_demo(self) -> DatasetSummary:
        """Load or reset the built-in Newcastle demo dataset and return its summary."""
        with self._lock:
            from sensingbee.dataset import load_newcastle_demo_dataset

            demo_ds = load_newcastle_demo_dataset()
            summary = summarize_dataset(demo_ds)
            ds_id = _extract_dataset_id(demo_ds, summary)
            self._datasets[ds_id] = demo_ds
            if ds_id != DEMO_DATASET_ID:
                self._datasets[DEMO_DATASET_ID] = demo_ds
            self._demo_initialized = True
            return summary

    def list_datasets(self) -> list[DatasetSummary]:
        """Return summaries for all loaded datasets (ensuring demo is initialized)."""
        with self._lock:
            self._ensure_demo_loaded()
            seen_ids: set[int] = set()
            summaries: list[DatasetSummary] = []
            for dataset in self._datasets.values():
                obj_id = id(dataset)
                if obj_id in seen_ids:
                    continue
                seen_ids.add(obj_id)
                summaries.append(summarize_dataset(dataset))
            return summaries

    def get_dataset(self, dataset_id: str) -> Any | None:
        """Return a loaded SensorDataset by ID, or None if not registered."""
        with self._lock:
            if dataset_id == DEMO_DATASET_ID:
                self._ensure_demo_loaded()
            return self._datasets.get(dataset_id)

    def get_dataset_summary(self, dataset_id: str) -> DatasetSummary | None:
        """Return the DatasetSummary for a loaded dataset, or None if missing."""
        dataset = self.get_dataset(dataset_id)
        if dataset is None:
            return None
        return summarize_dataset(dataset)

    def add_dataset(self, dataset: Any) -> DatasetSummary:
        """Register a SensorDataset instance and return its DatasetSummary."""
        with self._lock:
            summary = summarize_dataset(dataset)
            ds_id = _extract_dataset_id(dataset, summary)
            self._datasets[ds_id] = dataset
            return summary

    def save_experiment(self, result: ExperimentResult) -> ExperimentResult:
        """Cache an ExperimentResult by its experiment_id."""
        with self._lock:
            self._experiments[result.experiment_id] = result
            return result

    def get_experiment(self, experiment_id: str) -> ExperimentResult | None:
        """Retrieve a cached ExperimentResult by ID, or None if missing."""
        with self._lock:
            return self._experiments.get(experiment_id)

    def list_experiments(self) -> list[ExperimentResult]:
        """Return all cached ExperimentResult objects."""
        with self._lock:
            return list(self._experiments.values())
