"""Table-driven lakehouse source registry.

Each layer's physical Delta path(s) live in `governance/source_registry.csv`,
not hardcoded in the reader/writer. Multiple rows for a layer let several
sources be unioned on read (e.g. a live table + an archive table rolled into one
silver representation) -- the video's "source_tables array" -- while `is_primary`
marks the single path new micro-batches are appended to.
"""
import functools

import pandas as pd

from fraud_aml import config
from fraud_aml.governance import scd2


class SourceRegistry:
    _REQUIRED_COLUMNS = {"layer", "relative_path", "is_primary", "begin_date", "end_date"}

    def __init__(self, rows: list):
        self.rows = rows

    @classmethod
    def from_csv(cls, path) -> "SourceRegistry":
        df = pd.read_csv(path, keep_default_na=False)
        missing = cls._REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"source_registry {path} missing columns: {sorted(missing)}")
        return cls(df.to_dict("records"))

    def _effective(self, layer: str, as_of) -> list:
        as_of_date = scd2.coerce_date(as_of)
        rows = [
            r for r in self.rows
            if r["layer"] == layer and scd2.is_effective(r["begin_date"], r["end_date"], as_of_date)
        ]
        if not rows:
            raise ValueError(f"source_registry has no effective source for layer {layer!r} at {as_of_date}")
        return rows

    @staticmethod
    def _resolve(rel_path: str) -> str:
        return str(config.LAKEHOUSE_ROOT / rel_path)

    def sources(self, layer: str, as_of=None) -> list:
        """All physical paths for a layer (for a unioned read)."""
        return [self._resolve(r["relative_path"]) for r in self._effective(layer, as_of)]

    def primary(self, layer: str, as_of=None) -> str:
        """The single path new writes append to."""
        rows = self._effective(layer, as_of)
        primary = [r for r in rows if str(r["is_primary"]).strip().lower() in ("true", "1", "yes")]
        chosen = primary[0] if primary else rows[0]
        return self._resolve(chosen["relative_path"])


@functools.lru_cache(maxsize=1)
def load_source_registry(path=None) -> SourceRegistry:
    return SourceRegistry.from_csv(path or config.SOURCE_REGISTRY_PATH)
