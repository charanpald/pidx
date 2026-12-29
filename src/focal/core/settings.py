"""Provide settings operations for the local photo catalog."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from focal.core.thumbnails import CACHE_MARKER, ensure_cache
from focal.database.store import Setting, Store


@dataclass(frozen=True)
class AppConfig:
    """Describe persisted monitoring, cache, similarity, worker and People preferences."""

    monitoring: bool = True
    reconcile_seconds: int = 300
    debounce_ms: int = 750
    workers: int = 4
    scan_workers: int = 1
    cache_path: str = ""
    cache_mb: int = 512
    similar_distance: int = 5
    show_ignored_groups: bool = False

    def validate(self) -> None:
        """Reject configuration values outside supported ranges and required local-file constraints."""
        limits = [
            (self.reconcile_seconds, 10, 86400),
            (self.debounce_ms, 100, 10000),
            (self.workers, 1, 8),
            (self.scan_workers, 1, 4),
            (self.cache_mb, 16, 1048576),
            (self.similar_distance, 0, 16),
        ]
        if any(type(value) is not int or not low <= value <= high for value, low, high in limits):
            raise ValueError("A setting is outside its supported range")
        if self.cache_path and not Path(self.cache_path).expanduser().is_absolute():
            raise ValueError("Choose an absolute cache directory")


def load_app_config(store: Store) -> AppConfig:
    """Read persisted application preferences or return the offline defaults."""
    with store.session() as session:
        setting = session.get(Setting, "application")
        return AppConfig(**json.loads(setting.value)) if setting else AppConfig()


def save_app_config(store: Store, config: AppConfig) -> None:
    """Validate cache ownership and persist application preferences transactionally."""
    config.validate()
    if config.cache_path:
        directory = Path(config.cache_path).expanduser().resolve()
        for folder in store.folders():
            if directory.is_relative_to(Path(folder)) and not (directory / CACHE_MARKER).is_file():
                raise ValueError("Choose a thumbnail cache outside your indexed photo folders")
        ensure_cache(directory)
    with store.session.begin() as session:
        session.merge(Setting(key="application", value=json.dumps(asdict(config))))
