"""Manufacturability: E96 / E24 quantisation (STE), BOM utilities, PCB parasitics.

See ``RF-NN_Architect_Development_Guide_v2.md`` §7.3 (STE quantisation) and §6.4
(BOM cost). Populated starting from milestone M6.
"""

from rfnn.manufacturing.e96 import (
    E24_MANTISSAS,
    E96_MANTISSAS,
    E24Quant,
    E96Quant,
    format_value,
    quantize_e24,
    quantize_e96,
    snap_to_e24,
    snap_to_e96,
)

__all__ = [
    "E24Quant",
    "E24_MANTISSAS",
    "E96Quant",
    "E96_MANTISSAS",
    "format_value",
    "quantize_e24",
    "quantize_e96",
    "snap_to_e24",
    "snap_to_e96",
]
