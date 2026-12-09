#!/usr/bin/env python3
"""Generate pdf_manifest_market.yaml from real catalogue part numbers."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rfnn" / "components" / "catalog" / "pdf_manifest_market.yaml"

# Real Mini-Circuits / TI parts (existing product lines — not every integer GALI-x exists)
MARKET_PARTS: dict[str, list[str]] = {
    "amplifier": [
        "GALI-1+", "GALI-2+", "GALI-3+", "GALI-4+", "GALI-5+", "GALI-6+",
        "GALI-21+", "GALI-24+", "GALI-29+", "GALI-33+", "GALI-39+", "GALI-51+",
        "GALI-52+", "GALI-55+", "GALI-59+", "GALI-74+", "GALI-84+",
        "ERA-3+", "PGA-103+", "PHA-1+", "AVA-2183+", "TSS-53LNB+",
        "MAR-8SM+", "MNA-6A+",
    ],
    "filter_lpf": [
        "LFCN-500+", "LFCN-800+", "LFCN-1000+", "LFCN-1200+", "LFCN-1400+",
        "LFCN-1600+", "LFCN-1800+", "LFCN-1900+", "LFCN-2000+", "LFCN-2200+",
        "LFCN-2400+", "LFCN-2800+", "LFCN-3000+", "LFCN-3500+", "LFCN-3800+",
        "LFCN-4000+", "LFCN-4500+", "LFCN-5000+", "LFCN-6000+",
        "LFCN-7200+",
    ],
    "filter_bpf": [
        "BFCN-1525+", "BFCN-1575+", "BFCN-1850+", "BFCN-1900+", "BFCN-2435+",
        "BFCN-2500+", "BFCN-2700+", "BFCN-5750+", "BFCN-8450+", "BFCN-8000+",
        "CBP-915C+",
    ],
    "filter_hpf": ["VLF-5000+", "VLF-6400+"],
    "mixer": [
        "ZX05-1-S+", "ZX05-83-S+", "ZX05-153-S+", "ZEM-4300+",
    ],
    "vco": ["ROS-2180-419+", "ROS-2500+"],
}

# LMX1204 / LMX1205 / LMX1214 are clock buffers, not reference PLLs.
TI_PLL = [
    ("LMX2571", "12.5 MHz - 6.4 GHz PLL", 12.5e6, 6.4e9, 3.2e9, 6.4e9, -231.0),
]


def _mc_entry(part: str, category: str) -> dict:
    from urllib.parse import quote
    enc = quote(part, safe="")
    url = f"https://www.minicircuits.com/WebStore/dashboardPdf?model={enc}"
    if category == "amplifier":
        return {
            "part_number": part, "category": "amplifier", "manufacturer": "Mini-Circuits",
            "description": f"Mini-Circuits amplifier {part}", "role": "general",
            "datasheet_url": url, "price_usd": 3.0,
        }
    if category == "mixer":
        return {
            "part_number": part, "category": "mixer", "manufacturer": "Mini-Circuits",
            "description": f"Mini-Circuits mixer {part}", "datasheet_url": url, "price_usd": 40.0,
        }
    if category == "vco":
        return {
            "part_number": part, "category": "vco", "manufacturer": "Mini-Circuits",
            "description": f"Mini-Circuits VCO {part}", "datasheet_url": url, "price_usd": 70.0,
        }
    kind = category.replace("filter_", "")
    return {
        "part_number": part, "category": "filter", "manufacturer": "Mini-Circuits",
        "description": f"Mini-Circuits {kind.upper()} {part}", "filter_kind": kind,
        "datasheet_url": url, "price_usd": 1.8,
    }


def _ti_pll_entry(part, desc, f_min, f_max, fvco_min, fvco_max, fom) -> dict:
    fc = (fvco_min + fvco_max) / 2.0
    return {
        "part_number": part,
        "category": "pll_chip",
        "manufacturer": "Texas Instruments",
        "description": desc,
        "datasheet_url": f"https://www.ti.com/lit/ds/symlink/{part.lower()}.pdf",
        "price_usd": 22.0,
        "overrides": {
            "f_min_hz": f_min, "f_max_hz": f_max,
            "arch": "frac_n_delta_sigma",
            "f_pfd_max_hz": 200.0e6, "f_ref_max_hz": 1.4e9,
            "f_vco_min_hz": fvco_min, "f_vco_max_hz": fvco_max,
            "has_internal_vco": True,
            "n_div_min": 8, "n_div_max": 524287,
            "cp_current_min_ua": 225.0, "cp_current_max_ua": 3600.0,
            "cp_current_step_ua": 225.0,
            "fom_dbc_hz": fom, "flicker_dbc_hz": -125.0,
            "integrated_vco_pn": [
                {"offset_hz": 1.0e3, "pn_dbc_hz": -80.0, "f_carrier_hz": fc},
                {"offset_hz": 10.0e3, "pn_dbc_hz": -102.0, "f_carrier_hz": fc},
                {"offset_hz": 100.0e3, "pn_dbc_hz": -112.0, "f_carrier_hz": fc},
                {"offset_hz": 1.0e6, "pn_dbc_hz": -132.0, "f_carrier_hz": fc},
                {"offset_hz": 10.0e6, "pn_dbc_hz": -152.0, "f_carrier_hz": fc},
            ],
            "spur_floor_dbc": -60.0,
            "package": "VQFN-40 6x6 mm",
            "supplies": [{"rail": "VCC", "voltage_v": 3.3, "current_typ_ma": 250.0}],
            "temperature": {"t_min_c": -40.0, "t_max_c": 105.0},
        },
    }


def main() -> None:
    parts: list[dict] = []
    for cat, pns in MARKET_PARTS.items():
        for pn in pns:
            parts.append(_mc_entry(pn, cat))
    for row in TI_PLL:
        parts.append(_ti_pll_entry(*row))

    header = (
        "# M14.4 market manifest — real catalogue SKUs\n"
        "# Regenerate: python scripts/generate_market_manifest.py\n\n"
    )
    OUT.write_text(
        header + yaml.safe_dump({"parts": parts}, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )
    print(f"wrote {len(parts)} entries -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
