"""Pareto-archive serialisation: JSON / CSV.

A :class:`~rfnn.search.pareto.ParetoArchive` holds free-form
``payload`` dicts; for M6 we want to dump the full content (objectives
+ payload) as either machine-readable JSON or a flat CSV that drops
straight into a procurement spreadsheet.

Both helpers are pure; they don't mutate the archive.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from io import StringIO
from pathlib import Path
from typing import Any

from rfnn.search.pareto import ParetoArchive, ParetoEntry


def _entry_to_flat_dict(entry: ParetoEntry) -> dict[str, Any]:
    """Flatten metrics + payload into a single dict (CSV-friendly)."""
    out: dict[str, Any] = {}
    for k, v in entry.metrics.items():
        out[k] = v
    for k, v in entry.payload.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[f"arch.{k}"] = v
        else:
            out[f"arch.{k}"] = json.dumps(v, ensure_ascii=False)
    return out


def pareto_to_json(
    archive: ParetoArchive,
    path: str | Path | None = None,
    *,
    sort_by: str | None = None,
) -> str:
    """Serialise the archive to JSON.

    Parameters
    ----------
    archive:
        The :class:`ParetoArchive` to dump.
    path:
        Optional file path; when provided, also writes to disk.
    sort_by:
        Optional objective name to sort entries by (ascending). Defaults
        to the first objective.
    """
    sort_key = sort_by if sort_by is not None else archive.objectives[0]
    if sort_key not in archive.objectives and sort_key not in (
        k for e in archive.entries for k in e.metrics
    ):
        raise KeyError(f"unknown sort key {sort_key!r}")
    sorted_entries = sorted(
        archive.entries,
        key=lambda e: float(e.metrics.get(sort_key, float("inf"))),
    )
    data = {
        "objectives": list(archive.objectives),
        "n_entries": len(sorted_entries),
        "sorted_by": sort_key,
        "entries": [
            {"metrics": dict(e.metrics), "payload": dict(e.payload)}
            for e in sorted_entries
        ],
    }
    text = json.dumps(data, indent=2, ensure_ascii=False)
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text


def pareto_to_csv(
    archive: ParetoArchive,
    path: str | Path | None = None,
    *,
    sort_by: str | None = None,
) -> str:
    """Serialise the archive to a flat CSV.

    Each row is one entry; columns are the union of objectives and
    payload keys (payload keys prefixed with ``arch.`` so they don't
    collide with metric names).
    """
    sort_key = sort_by if sort_by is not None else archive.objectives[0]
    sorted_entries = sorted(
        archive.entries,
        key=lambda e: float(e.metrics.get(sort_key, float("inf"))),
    )
    rows = [_entry_to_flat_dict(e) for e in sorted_entries]
    fieldnames = _ordered_fieldnames(archive.objectives, rows)

    buf = StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in fieldnames})
    text = buf.getvalue()
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text


def _ordered_fieldnames(
    objectives: list[str], rows: Iterable[dict[str, Any]]
) -> list[str]:
    """Return objectives first (in declared order), then sorted payload columns."""
    extra: set[str] = set()
    for r in rows:
        for k in r:
            if k not in objectives:
                extra.add(k)
    return list(objectives) + sorted(extra)
