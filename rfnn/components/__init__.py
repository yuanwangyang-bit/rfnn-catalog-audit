"""M14: real-component datasheet library.

A registry of real RF parts (VCO, PLL, DDS, mixer, amplifier, filter,
divider) with the canonical numbers their manufacturers publish:

* operating frequency window (``f_min_hz`` / ``f_max_hz``);
* phase-noise / SFDR / IIP3 / NF / gain curves at the offsets / bands
  the datasheet documents (sparse tables, interpolated at evaluation
  time);
* DC supply, package, indicative unit price -- so the search can score
  candidates not just on jitter / spur but on Bill-of-Materials cost
  and total power.

The schema is **vendor-neutral**: all entries inherit the same
:class:`ComponentSpec` base and add a category-specific block
(:class:`VcoSpec`, :class:`PllChipSpec`, ...). Files live under
``rfnn/components/library/<category>/<part_number>.yaml`` and are
discovered by :func:`load_library`.

This module deliberately exposes **only the data layer** (schema + I/O).
The mapping from a datasheet entry to a runtime :class:`RFNode` (with
fitted Leeson params, band-clipped DDS targets, etc.) lands in
:mod:`rfnn.components.factory` (M14.2) so that an out-of-band part can
fail loudly before any forward pass.
"""

from __future__ import annotations

from rfnn.components.schema import (
    ALL_CATEGORIES,
    AmplifierSpec,
    ComponentSpec,
    DdsSpec,
    DividerSpec,
    FilterSpec,
    MixerSpec,
    MultiplierSpec,
    PhaseDetectorSpec,
    PackageSize,
    PhaseNoisePoint,
    PllChipSpec,
    Provenance,
    infer_package_size,
    SfdrPoint,
    Supply,
    VcoSpec,
)
from rfnn.components.library_loader import (
    ComponentLibrary,
    LibraryError,
    load_library,
)

_LAZY_FACTORY_EXPORTS = frozenset({
    "ComponentOutOfBandError",
    "ConstrainedNode",
    "from_datasheet",
})


def __getattr__(name: str):
    if name in _LAZY_FACTORY_EXPORTS:
        from rfnn.components.factory import (
            ComponentOutOfBandError,
            ConstrainedNode,
            from_datasheet,
        )
        return {
            "ComponentOutOfBandError": ComponentOutOfBandError,
            "ConstrainedNode": ConstrainedNode,
            "from_datasheet": from_datasheet,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ALL_CATEGORIES",
    "AmplifierSpec",
    "ComponentLibrary",
    "ComponentOutOfBandError",
    "ComponentSpec",
    "ConstrainedNode",
    "DdsSpec",
    "DividerSpec",
    "FilterSpec",
    "LibraryError",
    "MixerSpec",
    "MultiplierSpec",
    "PackageSize",
    "PhaseDetectorSpec",
    "PhaseNoisePoint",
    "PllChipSpec",
    "Provenance",
    "SfdrPoint",
    "Supply",
    "VcoSpec",
    "from_datasheet",
    "infer_package_size",
    "load_library",
]
