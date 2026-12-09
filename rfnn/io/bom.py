"""Bill-of-Materials extraction.

Walks a :class:`~rfnn.io.flow_graph.FlowGraph` (or directly a node), picks
out every component-valued :class:`~rfnn.io.schema.ParamSpec` (resistance
in Ohm, capacitance in F), snaps it to the E96 / E24 preferred series
and looks up a representative manufacturer part (Yageo / Murata) with
its order-of-magnitude unit price.

The price tables here are illustrative — they are the kind of numbers a
purchasing team would replace with their own ERP feed. Their *relative*
magnitudes are realistic enough to drive Pareto trade-offs in M6.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any

import torch

from rfnn.io.flow_graph import FlowGraph, NodeInstance
from rfnn.manufacturing.e96 import format_value, snap_to_e96

# ----------------------------------------------------------- vendor catalogue

# Order-of-magnitude unit pricing for 0402 SMD passives (small qty street
# price in USD). Tighter tolerance / NP0 dielectric / kV ratings push the
# numbers up but the *shape* of the curve is what we want for Pareto.
_R_PRICE_TABLE: tuple[tuple[float, float, str], ...] = (
    # (max_value_Ohm, unit_price_USD, vendor_series)
    (1.0e2,  0.005, "Yageo RC0402FR-07_R_L"),
    (1.0e4,  0.005, "Yageo RC0402FR-07_R_L"),
    (1.0e6,  0.010, "Yageo RC0402FR-07_R_L"),
    (1.0e9,  0.080, "Yageo RC0402FR-07_R_HV"),
)

_C_PRICE_TABLE: tuple[tuple[float, float, str], ...] = (
    # (max_value_F, unit_price_USD, vendor_series)
    (1.0e-10, 0.020, "Murata GRM033 NP0 0201"),     # <100 pF: NP0 ceramic
    (1.0e-8,  0.020, "Murata GRM155 X7R 0402"),     # 100 pF .. 10 nF: X7R ceramic
    (1.0e-6,  0.040, "Murata GRM219 X7R 0805"),     # 10 nF .. 1 uF
    (1.0e-4,  0.150, "Murata GRM31C X5R 1206"),     # 1 uF .. 100 uF
    (1.0e-2,  1.500, "Panasonic EEH-ZA tantalum"),  # >100 uF tantalum
)


def _lookup(table: tuple[tuple[float, float, str], ...], value: float) -> tuple[float, str]:
    for max_val, price, vendor in table:
        if value <= max_val:
            return price, vendor
    last_price, last_vendor = table[-1][1:]
    return last_price, last_vendor


# ------------------------------------------------------------- BomItem table


@dataclass
class BomItem:
    """One line in the manufactured-design BOM."""

    designator: str             # e.g. "R", "C1", "LF.R3"
    type: str                   # "resistor" | "capacitor"
    value: float                # snapped E96 value (Ohm or F)
    raw_value: float            # pre-snap optimised value
    unit: str                   # "Ohm" or "F"
    pretty: str                 # "5.62 kOhm"
    qty: int = 1
    vendor: str = ""
    unit_price_usd: float = 0.0
    rel_quant_error: float = 0.0  # |value - raw|/raw

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def line_total_usd(self) -> float:
        return self.qty * self.unit_price_usd


@dataclass
class BomTable:
    """Complete BOM for one design."""

    items: list[BomItem] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def total_usd(self) -> float:
        return sum(i.line_total_usd for i in self.items)

    @property
    def num_components(self) -> int:
        return sum(i.qty for i in self.items)

    def to_dict(self) -> dict[str, Any]:
        return {
            "meta": self.meta,
            "total_usd": self.total_usd,
            "num_components": self.num_components,
            "items": [i.to_dict() for i in self.items],
        }

    def to_json(self, path: str | Path | None = None) -> str:
        text = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_csv(self, path: str | Path | None = None) -> str:
        buf = StringIO()
        fieldnames = [
            "designator", "type", "pretty", "value", "raw_value", "unit",
            "qty", "unit_price_usd", "line_total_usd",
            "vendor", "rel_quant_error",
        ]
        w = csv.DictWriter(buf, fieldnames=fieldnames)
        w.writeheader()
        for it in self.items:
            row = it.to_dict()
            row["line_total_usd"] = it.line_total_usd
            w.writerow({k: row.get(k, "") for k in fieldnames})
        text = buf.getvalue()
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text, encoding="utf-8")
        return text


# ---------------------------------------------------------- BOM extraction


_PASSIVE_PARAMS: dict[str, tuple[str, str]] = {
    # param-name -> (designator-suffix, "resistor"/"capacitor")
    "R":  ("R",  "resistor"),
    "R3": ("R3", "resistor"),
    "R4": ("R4", "resistor"),
    "C1": ("C1", "capacitor"),
    "C2": ("C2", "capacitor"),
    "C3": ("C3", "capacitor"),
    "C4": ("C4", "capacitor"),
}


def _bom_item_from_param(
    designator: str, type_: str, raw_value: float
) -> BomItem:
    snapped = float(snap_to_e96(torch.tensor(raw_value)).item())
    if type_ == "resistor":
        unit = "Ohm"
        price, vendor = _lookup(_R_PRICE_TABLE, snapped)
    else:
        unit = "F"
        price, vendor = _lookup(_C_PRICE_TABLE, snapped)
    rel = abs(snapped - raw_value) / max(raw_value, 1.0e-30)
    return BomItem(
        designator=designator,
        type=type_,
        value=snapped,
        raw_value=raw_value,
        unit=unit,
        pretty=format_value(snapped, unit),
        qty=1,
        vendor=vendor,
        unit_price_usd=price,
        rel_quant_error=rel,
    )


def build_bom(graph: FlowGraph) -> BomTable:
    """Walk a flow graph and return the manufactured-design BOM.

    Passive R/C parameters are extracted from node params (E96 snap).
    Real RF ICs tagged with ``_part_number`` (M14.2+) are appended as
    separate line items with datasheet pricing (M14.5d).
    """
    items: list[BomItem] = []
    for node in graph.nodes:
        for pname, value in node.params.items():
            if pname in _PASSIVE_PARAMS:
                short, type_ = _PASSIVE_PARAMS[pname]
                designator = f"{node.id.upper()}.{short}"
                items.append(_bom_item_from_param(designator, type_, float(value)))

        params = node.params or {}
        pn = params.get("_part_number")
        if not pn:
            continue
        part_list = params.get("_part_numbers")
        if isinstance(part_list, list) and part_list:
            for i, chip_pn in enumerate(part_list):
                price = params.get("_price_usd")
                unit = float(price) / len(part_list) if isinstance(price, (int, float)) else 0.0
                items.append(BomItem(
                    designator=f"{node.id.upper()}.U{i + 1}",
                    type="ic",
                    value=0.0,
                    raw_value=0.0,
                    unit="ea",
                    pretty=str(chip_pn),
                    qty=1,
                    vendor=str(params.get("_manufacturer") or ""),
                    unit_price_usd=unit,
                    rel_quant_error=0.0,
                ))
        else:
            price = params.get("_price_usd")
            items.append(BomItem(
                designator=f"{node.id.upper()}.U1",
                type="ic",
                value=0.0,
                raw_value=0.0,
                unit="ea",
                pretty=str(pn),
                qty=1,
                vendor=str(params.get("_manufacturer") or ""),
                unit_price_usd=float(price) if isinstance(price, (int, float)) else 0.0,
                rel_quant_error=0.0,
            ))
        fb = params.get("_feedback_divider")
        fb_price = params.get("_feedback_divider_price_usd")
        if fb:
            items.append(BomItem(
                designator=f"{node.id.upper()}.Ufb",
                type="ic",
                value=0.0,
                raw_value=0.0,
                unit="ea",
                pretty=str(fb),
                qty=1,
                vendor="",
                unit_price_usd=float(fb_price) if isinstance(fb_price, (int, float)) else 0.0,
                rel_quant_error=0.0,
            ))

    # Best-guess IC selection for abstract nodes without real-part tags.
    ic_choices: dict[str, str] = {}
    for node in graph.nodes:
        if node.type in {"PfdChargePump", "SigmaDeltaModulator", "IntegerDivider"}:
            ic_choices.setdefault("PLL/Frac-N IC", "ADI ADF4351 / TI LMX2594 family")
        if node.type == "LeesonVCO":
            ic_choices.setdefault("VCO module", "Z-Comm CRO / Crystek CVCO55CL")
        if node.type == "ReferenceOscillator":
            ic_choices.setdefault("Reference XO/TCXO", "SiTime SiT5008 / Crystek CCHD-957")

    meta: dict[str, Any] = {
        "passive_count": sum(1 for i in items if i.type in ("resistor", "capacitor")),
        "ic_count": sum(1 for i in items if i.type == "ic"),
        "passive_total_usd": sum(i.line_total_usd for i in items if i.type in ("resistor", "capacitor")),
        "ic_total_usd": sum(i.line_total_usd for i in items if i.type == "ic"),
        "ic_choices": ic_choices,
    }
    if "arch" in graph.meta:
        meta["arch"] = graph.meta["arch"]

    return BomTable(items=items, meta=meta)


def build_bom_from_node(node: NodeInstance) -> BomTable:
    """Convenience: wrap a single :class:`NodeInstance` and run :func:`build_bom`."""
    g = FlowGraph(nodes=[node])
    return build_bom(g)
