"""M14.4: bulk component catalog staging and registry.

The bundled :mod:`rfnn.components.catalog.bulk_registry` holds
machine-readable entries for common RF parts.  Run
``python scripts/pull_components.py`` to validate and install them into
``rfnn/components/library/``.
"""

from rfnn.components.catalog.bulk_registry import BULK_PARTS, bulk_part_count

__all__ = ["BULK_PARTS", "bulk_part_count"]
