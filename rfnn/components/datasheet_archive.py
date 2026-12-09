"""Archive original manufacturer datasheet PDFs alongside the component library.

Layout (under ``rfnn/components/``)::

    datasheets/<category>/<part_number>.pdf

Each library YAML may reference the local copy via
``provenance.datasheet_file`` (path relative to ``rfnn/components/``).
The canonical remote URL remains in ``provenance.datasheet_url``.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

COMPONENTS_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASHEETS_ROOT = COMPONENTS_ROOT / "datasheets"


def datasheet_relpath(category: str, part_number: str) -> str:
    """Relative path from ``rfnn/components/`` to the archived PDF."""
    return f"datasheets/{category}/{part_number}.pdf"


def datasheet_abspath(
    category: str,
    part_number: str,
    *,
    root: Path = DEFAULT_DATASHEETS_ROOT,
) -> Path:
    return root / category / f"{part_number}.pdf"


def archive_pdf(
    category: str,
    part_number: str,
    pdf_bytes: bytes,
    *,
    root: Path = DEFAULT_DATASHEETS_ROOT,
    force: bool = False,
) -> str:
    """Write ``pdf_bytes`` to the permanent archive; return ``datasheet_file`` relpath."""
    if len(pdf_bytes) < 8_000 or pdf_bytes[:4] != b"%PDF":
        raise ValueError(f"{part_number}: payload is not a valid PDF")

    dest = datasheet_abspath(category, part_number, root=root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        existing = dest.read_bytes()
        if hashlib.sha256(existing).digest() == hashlib.sha256(pdf_bytes).digest():
            return datasheet_relpath(category, part_number)

    dest.write_bytes(pdf_bytes)
    return datasheet_relpath(category, part_number)


def copy_from_cache(
    cache_path: Path,
    category: str,
    part_number: str,
    *,
    root: Path = DEFAULT_DATASHEETS_ROOT,
) -> str | None:
    """Promote a cached download into the permanent archive if it is a PDF."""
    if not cache_path.exists():
        return None
    data = cache_path.read_bytes()
    try:
        return archive_pdf(category, part_number, data, root=root)
    except ValueError:
        return None


def attach_datasheet_file(spec_dict: dict, rel_path: str) -> dict:
    """Return a copy of ``spec_dict`` with ``provenance.datasheet_file`` set."""
    out = dict(spec_dict)
    prov = dict(out.get("provenance") or {})
    prov["datasheet_file"] = rel_path
    out["provenance"] = prov
    return out
