"""Filesystem-driven loader for the M14 component library.

Library layout (mirrors :data:`rfnn.components.schema.ALL_CATEGORIES`):

    rfnn/components/library/
    ├── vco/
    │   ├── HMC1166.yaml
    │   └── ADF4372_internal.yaml
    ├── pll_chip/
    │   └── LMX2820.yaml
    ├── dds/
    │   └── AD9914.yaml
    ├── mixer/
    │   └── LTC5552.yaml
    ├── amplifier/
    │   └── HMC8410.yaml
    ├── filter/
    │   └── ... (none yet)
    └── divider/
        └── ... (none yet)

Each YAML file contains a single :class:`~rfnn.components.schema.ComponentSpec`
subclass (validated via the discriminator on ``category``). The loader
indexes them by ``(category, part_number)`` and exposes filtering / band
matching helpers.

This layer has **zero PyTorch dependency** — it is pure data so the
front-end / GUI can render the "Substitute part" picker without
importing torch.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from rfnn.components.schema import (
    ALL_CATEGORIES,
    ComponentSpec,
    parse_component,
)

DEFAULT_LIBRARY_ROOT: Path = Path(__file__).parent / "library"


class LibraryError(RuntimeError):
    """Raised on duplicate part numbers, parse failures, or missing files."""


# ============================================================ data class


@dataclass
class ComponentLibrary:
    """In-memory index of all loaded :class:`ComponentSpec` records."""
    root:    Path
    by_key:  dict[tuple[str, str], ComponentSpec]   # (category, part_number) -> spec

    # ---------------------------------------------------------------- queries

    def __len__(self) -> int:
        return len(self.by_key)

    def __iter__(self) -> Iterator[ComponentSpec]:
        return iter(self.by_key.values())

    def categories(self) -> list[str]:
        """All distinct categories actually present in the library."""
        return sorted({cat for cat, _ in self.by_key})

    def get(self, category: str, part_number: str) -> ComponentSpec:
        try:
            return self.by_key[(category, part_number)]
        except KeyError as exc:
            raise LibraryError(
                f"no part {part_number!r} in category {category!r}; "
                f"loaded categories: {self.categories()}"
            ) from exc

    def of_category(self, category: str) -> list[ComponentSpec]:
        """All entries in one category (sorted by part_number)."""
        if category not in ALL_CATEGORIES:
            raise LibraryError(
                f"unknown category {category!r}; expected one of {ALL_CATEGORIES}"
            )
        out = [c for (cat, _), c in self.by_key.items() if cat == category]
        return sorted(out, key=lambda c: c.part_number)

    def covering_band(
        self,
        f_min_hz: float, f_max_hz: float,
        category: str | None = None,
    ) -> list[ComponentSpec]:
        """All parts whose ``[f_min_hz, f_max_hz]`` envelope **fully covers**
        the requested band.

        Used by the search-time filter: ``open_dag`` / ``stage_hybrid`` ask
        "which real VCOs can output 14–16 GHz?" and only those are added
        to the candidate op pool.
        """
        out: list[ComponentSpec] = []
        for c in self.by_key.values():
            if category is not None and c.category != category:
                continue
            if c.f_min_hz <= f_min_hz and c.f_max_hz >= f_max_hz:
                out.append(c)
        return sorted(out, key=lambda c: (c.category, c.part_number))

    def to_summary_dicts(self) -> list[dict[str, Any]]:
        """Flat dicts (category / part / band / power / price) for GUI / logs."""
        return [
            {
                "category":     c.category,
                "part_number":  c.part_number,
                "manufacturer": c.manufacturer,
                "f_min_hz":     float(c.f_min_hz),
                "f_max_hz":     float(c.f_max_hz),
                "power_mw":     float(c.total_power_mw_typ()),
                "price_usd":    float(c.price_usd) if c.price_usd is not None else None,
                "package":      c.package,
                "size_mm":      (
                    None if (sz := c.resolved_size()) is None else {
                        "length_mm": float(sz.length_mm),
                        "width_mm":  float(sz.width_mm),
                        "height_mm": (
                            float(sz.height_mm)
                            if sz.height_mm is not None else None
                        ),
                        "source":    sz.source,
                    }
                ),
            }
            for c in sorted(self.by_key.values(),
                            key=lambda x: (x.category, x.part_number))
        ]


# ============================================================ loader


def _iter_yaml(root: Path) -> Iterable[Path]:
    """Walk ``root`` returning every YAML file under any category dir."""
    for cat in ALL_CATEGORIES:
        cat_dir = root / cat
        if not cat_dir.is_dir():
            continue
        for path in sorted(cat_dir.glob("*.yaml")):
            yield path
        for path in sorted(cat_dir.glob("*.yml")):
            yield path


def _load_one(path: Path) -> ComponentSpec:
    # Retry transient torn reads: an external process (backup / sync
    # tooling) periodically rewrites library YAMLs non-atomically, so a
    # concurrent reader can observe an empty or truncated file for a few
    # milliseconds.  The content is unchanged after the rewrite, so a
    # short retry recovers deterministically.
    data: Any = None
    last_exc: Exception | None = None
    for attempt in range(4):
        if attempt:
            time.sleep(0.05 * (2 ** (attempt - 1)))
        try:
            with open(path, encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            last_exc = exc
            continue
        except OSError as exc:
            last_exc = exc
            continue
        if isinstance(data, dict):
            break
    else:
        if last_exc is not None:
            raise LibraryError(
                f"YAML parse error in {path}: {last_exc}"
            ) from last_exc

    if not isinstance(data, dict):
        raise LibraryError(
            f"{path}: top-level YAML must be a mapping, got {type(data).__name__}"
        )

    # Sanity: filename should match part_number (catches copy-paste mistakes).
    if "part_number" in data and path.stem != data["part_number"]:
        # Allow underscores / dashes that aren't legal in filenames.
        normalised = data["part_number"].replace("/", "_").replace(" ", "_")
        if path.stem != normalised:
            raise LibraryError(
                f"{path}: filename stem {path.stem!r} doesn't match "
                f"part_number {data['part_number']!r}"
            )

    # The YAML's parent dir must equal its declared category.
    declared = data.get("category")
    on_disk = path.parent.name
    if declared != on_disk:
        raise LibraryError(
            f"{path}: declared category {declared!r} != directory {on_disk!r}"
        )

    try:
        return parse_component(data)
    except Exception as exc:                                          # noqa: BLE001
        raise LibraryError(f"{path}: schema validation failed: {exc}") from exc


def load_library(root: Path | str | None = None) -> ComponentLibrary:
    """Load every YAML datasheet under ``root`` (default = bundled library).

    Raises :class:`LibraryError` on duplicate ``(category, part_number)``,
    schema mismatches, or filename / category drift.
    """
    root_path = Path(root) if root is not None else DEFAULT_LIBRARY_ROOT
    if not root_path.exists():
        # An empty library is allowed (the directory will be created the
        # first time someone scrapes a part); just return an empty index.
        return ComponentLibrary(root=root_path, by_key={})

    by_key: dict[tuple[str, str], ComponentSpec] = {}
    for path in _iter_yaml(root_path):
        spec = _load_one(path)
        key = (spec.category, spec.part_number)
        if key in by_key:
            raise LibraryError(
                f"duplicate part {spec.part_number!r} in category "
                f"{spec.category!r}: {path} and "
                f"{by_key[key].provenance.captured_by}"
            )
        by_key[key] = spec
    return ComponentLibrary(root=root_path, by_key=by_key)
