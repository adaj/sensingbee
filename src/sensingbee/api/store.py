"""In-memory bounded LRU store for SensorDataset instances and cached ExperimentResult runs."""

from __future__ import annotations

from collections import OrderedDict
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
    """Thread-safe bounded LRU registry of datasets, cached summaries, and experiment results.

    Lazily initializes the built-in ``newcastle-demo`` dataset on first access
    via :func:`sensingbee.dataset.load_newcastle_demo_dataset` outside the main
    data lock, and pins ``newcastle-demo`` so it is never evicted.
    """

    def __init__(self, max_datasets: int = 32, max_experiments: int = 64) -> None:
        if max_datasets < 1:
            raise ValueError("max_datasets must be >= 1.")
        if max_experiments < 1:
            raise ValueError("max_experiments must be >= 1.")
        self._lock = threading.RLock()
        self._demo_init_lock = threading.Lock()
        self._max_datasets = int(max_datasets)
        self._max_experiments = int(max_experiments)
        self._datasets: OrderedDict[str, Any] = OrderedDict()
        self._summaries: dict[str, DatasetSummary] = {}
        self._experiments: OrderedDict[str, ExperimentResult] = OrderedDict()
        self._demo_initialized: bool = False

    @staticmethod
    def _build_newcastle_demo() -> tuple[Any, DatasetSummary, str]:
        """Synthesize and summarize the Newcastle demo dataset (safe to run unlocked)."""
        from sensingbee.dataset import load_newcastle_demo_dataset

        demo_ds = load_newcastle_demo_dataset()
        summary = summarize_dataset(demo_ds)
        ds_id = _extract_dataset_id(demo_ds, summary)
        return demo_ds, summary, ds_id

    def _put_dataset_locked(
        self, ds_id: str, dataset: Any, summary: DatasetSummary
    ) -> None:
        """Insert/update a dataset and its cached summary, evicting LRU non-demo entries."""
        self._datasets[ds_id] = dataset
        self._datasets.move_to_end(ds_id)
        self._summaries[ds_id] = summary

        while len(self._datasets) > self._max_datasets:
            evict_key = next(
                (key for key in self._datasets if key != DEMO_DATASET_ID),
                None,
            )
            if evict_key is None:
                break
            self._datasets.pop(evict_key, None)
            self._summaries.pop(evict_key, None)

    def _ensure_demo_loaded(self) -> None:
        """Lazily load the built-in Newcastle Urban Observatory demo dataset once."""
        with self._lock:
            if self._demo_initialized and DEMO_DATASET_ID in self._datasets:
                return

        with self._demo_init_lock:
            with self._lock:
                if self._demo_initialized and DEMO_DATASET_ID in self._datasets:
                    return
            demo_ds, summary, ds_id = self._build_newcastle_demo()
            with self._lock:
                self._put_dataset_locked(ds_id, demo_ds, summary)
                if ds_id != DEMO_DATASET_ID:
                    self._put_dataset_locked(DEMO_DATASET_ID, demo_ds, summary)
                self._demo_initialized = True

    def reset_newcastle_demo(self) -> DatasetSummary:
        """Load or reset the built-in Newcastle demo dataset and return its summary."""
        with self._demo_init_lock:
            demo_ds, summary, ds_id = self._build_newcastle_demo()
            with self._lock:
                self._put_dataset_locked(ds_id, demo_ds, summary)
                if ds_id != DEMO_DATASET_ID:
                    self._put_dataset_locked(DEMO_DATASET_ID, demo_ds, summary)
                self._demo_initialized = True
                return summary

    def list_datasets(self) -> list[DatasetSummary]:
        """Return cached summaries for all loaded datasets (ensuring demo is initialized)."""
        self._ensure_demo_loaded()
        with self._lock:
            seen_ids: set[int] = set()
            summaries: list[DatasetSummary] = []
            for ds_id, dataset in self._datasets.items():
                obj_id = id(dataset)
                if obj_id in seen_ids:
                    continue
                seen_ids.add(obj_id)
                summary = self._summaries.get(ds_id)
                if summary is None:
                    summary = summarize_dataset(dataset)
                    self._summaries[ds_id] = summary
                summaries.append(summary)
            return summaries

    def get_dataset(self, dataset_id: str) -> Any | None:
        """Return a loaded SensorDataset by ID, or None if not registered."""
        if dataset_id == DEMO_DATASET_ID:
            self._ensure_demo_loaded()
        with self._lock:
            dataset = self._datasets.get(dataset_id)
            if dataset is not None:
                self._datasets.move_to_end(dataset_id)
            return dataset

    def get_dataset_summary(self, dataset_id: str) -> DatasetSummary | None:
        """Return the cached DatasetSummary for a loaded dataset, or None if missing."""
        if dataset_id == DEMO_DATASET_ID:
            self._ensure_demo_loaded()
        with self._lock:
            dataset = self._datasets.get(dataset_id)
            if dataset is None:
                return None
            self._datasets.move_to_end(dataset_id)
            summary = self._summaries.get(dataset_id)
            if summary is None:
                summary = summarize_dataset(dataset)
                self._summaries[dataset_id] = summary
            return summary

    def add_dataset(self, dataset: Any) -> DatasetSummary:
        """Register a SensorDataset instance, cache its summary, and return DatasetSummary."""
        summary = summarize_dataset(dataset)
        ds_id = _extract_dataset_id(dataset, summary)
        with self._lock:
            self._put_dataset_locked(ds_id, dataset, summary)
            return summary

    def save_experiment(self, result: ExperimentResult) -> ExperimentResult:
        """Cache an ExperimentResult by its experiment_id with bounded LRU eviction."""
        with self._lock:
            self._experiments[result.experiment_id] = result
            self._experiments.move_to_end(result.experiment_id)
            while len(self._experiments) > self._max_experiments:
                self._experiments.popitem(last=False)
            return result

    def get_experiment(self, experiment_id: str) -> ExperimentResult | None:
        """Retrieve a cached ExperimentResult by ID, or None if missing."""
        with self._lock:
            result = self._experiments.get(experiment_id)
            if result is not None:
                self._experiments.move_to_end(experiment_id)
            return result

    def list_experiments(self) -> list[ExperimentResult]:
        """Return all cached ExperimentResult objects."""
        with self._lock:
            return list(self._experiments.values())
