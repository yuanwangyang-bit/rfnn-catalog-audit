"""Datasheet compliance audit for a FlowGraph (M14.19).

Walks every node that carries a real ``_part_number`` (or a macro
``_part_numbers`` list), looks the part up in the M14 component
library, and compares the *operating point the design actually uses*
(carrier frequency, multiplication order, drive level, PFD rate, DDS
clock ...) against the *datasheet limits* stored in the YAML specs.

Each comparison becomes one row::

    {node_id, part_number, manufacturer, category, check,
     design_value, datasheet_limit, unit, status, note, datasheet_url}

``status`` is one of:

* ``pass``    -- inside the datasheet envelope,
* ``warn``    -- soft violation (e.g. drive level slightly off, or a
                 quantity the model assumed but the datasheet doesn't
                 guarantee),
* ``fail``    -- hard out-of-band (frequency / order / Nyquist),
* ``info``    -- context row (no limit to check against).

The GUI renders these as a table so a reviewer can audit "is this
netlist buildable from the actual catalogue parts?" without opening
the PDFs one by one.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from rfnn.components import load_library
from rfnn.components.schema import (
    AmplifierSpec,
    DdsSpec,
    DividerSpec,
    MixerSpec,
    MultiplierSpec,
    PhaseDetectorSpec,
    PllChipSpec,
    VcoSpec,
)
from rfnn.search.scoring import _topo_carriers

_LIB = None


def _lib() -> Any:
    global _LIB
    if _LIB is None:
        _LIB = load_library()
    return _LIB


# --------------------------------------------------- local datasheet PDFs

_LOCAL_PDF_CACHE: dict[str, str] = {}
_MANIFEST_URLS: dict[str, list[str]] | None = None


def _manifest_urls() -> dict[str, list[str]]:
    """part_number -> extra candidate datasheet URLs from the scraper
    manifests (these are the URLs the cache was actually filled from,
    so they often hit when the resolver's synthesized patterns miss)."""
    global _MANIFEST_URLS
    if _MANIFEST_URLS is not None:
        return _MANIFEST_URLS
    out: dict[str, list[str]] = {}
    try:
        import yaml
        from rfnn.components.catalog.pdf_scraper import CATALOG_ROOT
        for name in ("pdf_manifest.yaml", "pdf_manifest_market.yaml"):
            p = CATALOG_ROOT / name
            if not p.exists():
                continue
            items = yaml.safe_load(p.read_text(encoding="utf-8")) or []
            for it in items:
                pn = str(it.get("part_number", ""))
                url = str(it.get("datasheet_url", "") or "")
                if pn and url:
                    out.setdefault(pn, []).append(url)
    except Exception:  # noqa: BLE001
        pass
    _MANIFEST_URLS = out
    return out


def local_datasheet_pdf_path(spec: Any) -> Path | None:
    """Return the on-disk PDF for ``spec`` from the library's own store.

    Two tiers:

    1. the *permanent archive* ``rfnn/components/datasheets/<cat>/<pn>.pdf``
       (written by ``scripts/archive_datasheets.py``) -- authoritative;
    2. the scraper download cache ``components/catalog/.pdf_cache``
       keyed by ``{host}_{sha256(url)[:16]}.pdf`` -- we regenerate every
       candidate URL for the part and probe the cache.

    Either way the GUI opens the library's own PDF instead of sending
    the user to the vendor website.
    """
    try:
        from rfnn.components.datasheet_archive import datasheet_abspath
        p = datasheet_abspath(str(spec.category), str(spec.part_number))
        if p.exists() and p.stat().st_size > 8_000:
            return p
    except Exception:  # noqa: BLE001
        pass
    try:
        from rfnn.components.catalog.pdf_scraper import CACHE_ROOT
        from rfnn.components.catalog.url_resolver import resolve_pdf_urls
    except Exception:  # noqa: BLE001
        return None
    primary = None
    try:
        primary = str(spec.provenance.datasheet_url or "") or None
    except Exception:  # noqa: BLE001
        pass
    try:
        urls = resolve_pdf_urls(
            str(spec.manufacturer), str(spec.part_number), primary=primary,
        )
    except Exception:  # noqa: BLE001
        urls = [primary] if primary else []
    urls = list(urls) + _manifest_urls().get(str(spec.part_number), [])
    for url in urls:
        if not url:
            continue
        key = hashlib.sha256(url.encode()).hexdigest()[:16]
        host = urlparse(url).netloc.replace(".", "_")
        p = CACHE_ROOT / f"{host}_{key}.pdf"
        if p.exists() and p.stat().st_size > 1024:
            return p
    return None


def local_datasheet_pdf_url(spec: Any) -> str:
    """``/api/datasheet_pdf/<pn>`` if a cached PDF exists, else ``""``."""
    pn = str(spec.part_number)
    if pn not in _LOCAL_PDF_CACHE:
        _LOCAL_PDF_CACHE[pn] = (
            f"/api/datasheet_pdf/{pn}"
            if local_datasheet_pdf_path(spec) is not None else ""
        )
    return _LOCAL_PDF_CACHE[pn]


def _fmt_hz(v: float) -> str:
    av = abs(v)
    if av >= 1e9:
        return f"{v / 1e9:.4g} GHz"
    if av >= 1e6:
        return f"{v / 1e6:.4g} MHz"
    if av >= 1e3:
        return f"{v / 1e3:.4g} kHz"
    return f"{v:.4g} Hz"


def _row(
    node_id: str,
    spec: Any,
    check: str,
    design: str,
    limit: str,
    status: str,
    note: str = "",
) -> dict[str, Any]:
    url = ""
    try:
        url = str(spec.provenance.datasheet_url or "")
    except Exception:  # noqa: BLE001
        pass
    return {
        "node_id": node_id,
        "part_number": str(spec.part_number),
        "manufacturer": str(spec.manufacturer),
        "category": str(spec.category),
        "check": check,
        "design_value": design,
        "datasheet_limit": limit,
        "status": status,
        "note": note,
        "datasheet_url": url,
        # Prefer the library's own cached PDF over a web link.
        "datasheet_local": local_datasheet_pdf_url(spec),
    }


def _band_status(f: float, lo: float, hi: float) -> str:
    return "pass" if lo <= f <= hi else "fail"


# --------------------------------------------------------- per-category


def _check_multiplier(
    nid: str, spec: MultiplierSpec, params: dict, f_out: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = float(params.get("multiplication_factor", spec.multiplication_factor))
    f_in = f_out / max(n, 1e-12) if f_out > 0 else 0.0
    if f_in > 0:
        rows.append(_row(
            nid, spec, "input frequency", _fmt_hz(f_in),
            f"{_fmt_hz(spec.f_min_hz)} .. {_fmt_hz(spec.f_max_hz)}",
            _band_status(f_in, spec.f_min_hz, spec.f_max_hz),
        ))
    if str(spec.topology) == "harmonic_generator":
        max_n = int(spec.harmonic_order_max or spec.multiplication_factor)
        rows.append(_row(
            nid, spec, "harmonic order", f"x{int(n)}", f"<= x{max_n}",
            "pass" if 2 <= n <= max_n else "fail",
            "comb line selected by the following band-pass filter",
        ))
        f_cap = float(spec.f_out_max_hz or spec.f_max_hz * max_n)
        if f_out > 0:
            rows.append(_row(
                nid, spec, "output frequency", _fmt_hz(f_out),
                f"<= {_fmt_hz(f_cap)}",
                "pass" if f_out <= f_cap else "fail",
            ))
    else:
        n_ds = float(spec.multiplication_factor)
        rows.append(_row(
            nid, spec, "multiplication factor", f"x{int(n)}", f"x{int(n_ds)}",
            "pass" if abs(n - n_ds) < 0.5 else "fail",
        ))
    p_in = params.get("_p_in_dbm")
    if p_in is not None and spec.input_power_dbm_min is not None:
        p_lo = float(spec.input_power_dbm_min)
        p_hi = float(spec.input_power_dbm_max
                     if spec.input_power_dbm_max is not None else p_lo + 6.0)
        ok = p_lo - 0.5 <= float(p_in) <= p_hi + 0.5
        rows.append(_row(
            nid, spec, "input drive", f"{float(p_in):+.1f} dBm",
            f"{p_lo:+.0f} .. {p_hi:+.0f} dBm",
            "pass" if ok else "warn",
            "" if ok else "add / retune the driver amplifier",
        ))
    floor = params.get("additive_floor_dbc_hz")
    if floor is not None:
        rows.append(_row(
            nid, spec, "additive PN floor", f"{float(floor):.0f} dBc/Hz",
            f"{float(spec.additive_pn_floor_dbc_hz):.0f} dBc/Hz (datasheet)",
            "pass" if float(floor) >= float(spec.additive_pn_floor_dbc_hz) - 0.5
            else "warn",
            "model must not be more optimistic than the datasheet",
        ))
    return rows


def _check_amplifier(
    nid: str, spec: AmplifierSpec, params: dict, f: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if f > 0:
        rows.append(_row(
            nid, spec, "operating frequency", _fmt_hz(f),
            f"{_fmt_hz(spec.f_min_hz)} .. {_fmt_hz(spec.f_max_hz)}",
            _band_status(f, spec.f_min_hz, spec.f_max_hz),
        ))
    gain = params.get("gain_db")
    if gain is not None and spec.gain:
        gp = min(spec.gain, key=lambda g: abs(g.f_hz - max(f, 1.0)))
        if gp.gain_db is not None:
            ok = float(gain) <= float(gp.gain_db) + 1.0
            rows.append(_row(
                nid, spec, "gain", f"{float(gain):.1f} dB",
                f"{float(gp.gain_db):.1f} dB @ {_fmt_hz(gp.f_hz)}",
                "pass" if ok else "warn",
                "" if ok else "design assumes more gain than datasheet typ",
            ))
    p_in = params.get("p_sig_in_dbm")
    p1 = spec.output_p1db_dbm_typ
    if p_in is not None and gain is not None and p1 is not None:
        p_out = float(p_in) + float(gain)
        ok = p_out <= float(p1)
        rows.append(_row(
            nid, spec, "output power", f"{p_out:+.1f} dBm",
            f"P1dB {float(p1):+.1f} dBm",
            "pass" if ok else "warn",
            "" if ok else "output within compression -- back off drive",
        ))
    return rows


def _check_mixer_bands(
    nid: str, spec: MixerSpec, f_rf: float, f_lo: float, f_if: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if f_rf > 0:
        rows.append(_row(
            nid, spec, "RF band", _fmt_hz(f_rf),
            f"{_fmt_hz(spec.rf_min_hz)} .. {_fmt_hz(spec.rf_max_hz)}",
            _band_status(f_rf, spec.rf_min_hz, spec.rf_max_hz),
        ))
    if f_lo > 0:
        rows.append(_row(
            nid, spec, "LO band", _fmt_hz(f_lo),
            f"{_fmt_hz(spec.lo_min_hz)} .. {_fmt_hz(spec.lo_max_hz)}",
            _band_status(f_lo, spec.lo_min_hz, spec.lo_max_hz),
        ))
    if f_if > 0:
        rows.append(_row(
            nid, spec, "IF band", _fmt_hz(f_if),
            f"{_fmt_hz(spec.if_min_hz)} .. {_fmt_hz(spec.if_max_hz)}",
            _band_status(f_if, spec.if_min_hz, spec.if_max_hz),
        ))
    return rows


def _check_dds(
    nid: str, spec: DdsSpec, params: dict, clk_actual: float | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    f_clk = float(params.get("f_clk_hz", 0.0))
    f_out = float(params.get("f_out_hz", 0.0))
    if f_clk > 0:
        rows.append(_row(
            nid, spec, "clock rate", _fmt_hz(f_clk),
            f"<= {_fmt_hz(spec.f_clk_max_hz)}",
            "pass" if f_clk <= float(spec.f_clk_max_hz) else "fail",
        ))
    if clk_actual and f_clk > 0:
        ratio = max(clk_actual / f_clk, f_clk / clk_actual)
        rows.append(_row(
            nid, spec, "clock wiring", _fmt_hz(clk_actual),
            f"param {_fmt_hz(f_clk)}",
            "pass" if ratio < 1.01 else "fail",
            "" if ratio < 1.01 else "wired clock differs from configured f_clk",
        ))
    if f_out > 0 and f_clk > 0:
        f_prac = float(spec.nyquist_safety_factor) * f_clk
        rows.append(_row(
            nid, spec, "output vs Nyquist", _fmt_hz(f_out),
            f"<= {_fmt_hz(f_prac)} ({spec.nyquist_safety_factor:.2f} x f_clk)",
            "pass" if f_out <= f_prac else "fail",
        ))
    return rows


def _check_pll_chip(
    nid: str, spec: PllChipSpec, params: dict, f_hint: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Prefer explicit VCO-core + on-chip path knobs when present so a
    # doubled RFout (e.g. LMX2820 @ 15 GHz, VCO @ 7.5 GHz, M=2) is
    # audited against both the VCO band and the RFout band.
    m = max(int(float(params.get("output_mult", 1.0) or 1.0)), 1)
    d = max(int(float(params.get("channel_div", 1.0) or 1.0)), 1)
    f_vco = float(params.get("vco_carrier_hz", 0.0) or 0.0)
    f_rfout = float(params.get("_carrier_hz", 0.0) or 0.0)
    if f_vco <= 0 and f_hint > 0:
        # Legacy graphs: hint may be RFout; de-embed M/D when declared.
        if m > 1 or d > 1:
            f_rfout = f_hint
            f_vco = f_hint * float(d) / float(m)
        else:
            f_vco = f_hint
            f_rfout = f_hint
    if f_rfout <= 0 and f_vco > 0:
        f_rfout = f_vco * float(m) / float(d)
    if f_vco > 0:
        in_vco = spec.f_vco_min_hz <= f_vco <= spec.f_vco_max_hz
        rows.append(_row(
            nid, spec, "VCO frequency", _fmt_hz(f_vco),
            f"{_fmt_hz(spec.f_vco_min_hz)} .. {_fmt_hz(spec.f_vco_max_hz)}",
            "pass" if in_vco else "fail",
            (f"on-chip path ×{m}÷{d}" if (m > 1 or d > 1) else ""),
        ))
    if f_rfout > 0:
        in_rf = spec.f_min_hz <= f_rfout <= spec.f_max_hz
        rows.append(_row(
            nid, spec, "RF output frequency", _fmt_hz(f_rfout),
            f"{_fmt_hz(spec.f_min_hz)} .. {_fmt_hz(spec.f_max_hz)}",
            "pass" if in_rf else "fail",
            (f"VCO {_fmt_hz(f_vco)} ×{m}÷{d}" if f_vco > 0 else ""),
        ))
    f_pfd = float(params.get("f_pfd_hz", 0.0) or 0.0)
    if f_pfd > 0:
        rows.append(_row(
            nid, spec, "PFD rate", _fmt_hz(f_pfd),
            f"<= {_fmt_hz(spec.f_pfd_max_hz)}",
            "pass" if f_pfd <= float(spec.f_pfd_max_hz) else "fail",
        ))
    n_div = params.get("n_div")
    if n_div is not None:
        n = float(n_div)
        rows.append(_row(
            nid, spec, "divide ratio", f"N={n:g}",
            f"{spec.n_div_min} .. {spec.n_div_max}",
            "pass" if spec.n_div_min <= n <= spec.n_div_max else "fail",
        ))
    return rows


def _check_vco(
    nid: str, spec: VcoSpec, f: float,
) -> list[dict[str, Any]]:
    if f <= 0:
        return []
    return [_row(
        nid, spec, "tuning range", _fmt_hz(f),
        f"{_fmt_hz(spec.f_tune_min_hz)} .. {_fmt_hz(spec.f_tune_max_hz)}",
        _band_status(f, spec.f_tune_min_hz, spec.f_tune_max_hz),
    )]


def _check_generic_band(
    nid: str, spec: Any, f: float, label: str = "operating frequency",
) -> list[dict[str, Any]]:
    if f <= 0:
        return []
    return [_row(
        nid, spec, label, _fmt_hz(f),
        f"{_fmt_hz(spec.f_min_hz)} .. {_fmt_hz(spec.f_max_hz)}",
        _band_status(f, spec.f_min_hz, spec.f_max_hz),
    )]


# --------------------------------------------------------- entry point


def datasheet_check(graph_dict: dict[str, Any]) -> dict[str, Any]:
    """Audit every real part in ``graph_dict`` against its datasheet."""
    lib = _lib()
    by_part: dict[str, Any] = {}
    for spec in lib:
        by_part.setdefault(str(spec.part_number), spec)

    nodes = graph_dict.get("nodes") or []
    edges = graph_dict.get("edges") or []
    out_carrier, _primary, clock_in = _topo_carriers(graph_dict)

    # Per-node incoming carriers by destination port (for LoopMotif LO).
    in_by_port: dict[tuple[str, str], float] = {}
    for e in edges:
        src = out_carrier.get(e.get("src_id"))
        if src and src > 0:
            in_by_port[(e.get("dst_id"), e.get("dst_port", ""))] = float(src)

    rows: list[dict[str, Any]] = []
    n_parts = 0

    for node in nodes:
        nid = str(node.get("id"))
        ntype = str(node.get("type", ""))
        params = node.get("params") or {}
        f_out = float(out_carrier.get(nid, 0.0) or 0.0)

        pn = params.get("_part_number")
        if not pn:
            continue

        if ntype == "LoopMotif":
            # Macro: audit each constituent real part.
            ways = params.get("_array_ways")
            if ways:
                ways = int(ways)
                rows.append({
                    "node_id": nid, "part_number": f"x{ways} coherent array",
                    "manufacturer": "-", "category": "architecture",
                    "check": "coherent combining",
                    "design_value": f"{ways} branches",
                    "datasheet_limit":
                        f"-{10.0 * math.log10(ways):.1f} dB "
                        "on uncorrelated loop noise",
                    "status": "info",
                    "note": (
                        "K identical loops share one reference/LO; "
                        "branch self-noise adds incoherently, carrier "
                        "adds coherently (Wilkinson combiner tree)"
                    ),
                    "datasheet_url": "", "datasheet_local": "",
                })
            f_vco = float(params.get("vco_carrier_hz", f_out) or f_out)
            f_pfd = float(params.get("f_pfd_hz", 0.0) or 0.0)
            f_lo = in_by_port.get((nid, "aux_in_1"), 0.0)
            mixer_pn = params.get("_mixer_part_number")
            if mixer_pn and mixer_pn in by_part \
                    and isinstance(by_part[mixer_pn], MixerSpec):
                n_parts += 1
                rows.extend(_check_mixer_bands(
                    nid, by_part[mixer_pn], f_vco, f_lo,
                    f_vco - f_lo if f_lo > 0 else f_pfd,
                ))
            pfd_pn = params.get("_pfd_part_number")
            if pfd_pn and pfd_pn in by_part \
                    and isinstance(by_part[pfd_pn], PhaseDetectorSpec):
                n_parts += 1
                sp = by_part[pfd_pn]
                if f_pfd > 0:
                    rows.append(_row(
                        nid, sp, "PFD comparison rate", _fmt_hz(f_pfd),
                        f"<= {_fmt_hz(sp.f_pfd_max_hz)}",
                        "pass" if f_pfd <= float(sp.f_pfd_max_hz) else "fail",
                    ))
            vco_pn = params.get("_vco_part_number")
            if vco_pn and vco_pn in by_part \
                    and isinstance(by_part[vco_pn], VcoSpec):
                n_parts += 1
                rows.extend(_check_vco(nid, by_part[vco_pn], f_vco))
            pll_pn = params.get("_pll_part_number")
            if pll_pn and pll_pn in by_part \
                    and isinstance(by_part[pll_pn], PllChipSpec):
                n_parts += 1
                rows.extend(_check_pll_chip(
                    nid, by_part[pll_pn], params, f_vco))
            continue

        spec = by_part.get(str(pn))
        if spec is None:
            rows.append({
                "node_id": nid, "part_number": str(pn),
                "manufacturer": str(params.get("_manufacturer", "?")),
                "category": "?", "check": "library lookup",
                "design_value": "-", "datasheet_limit": "-",
                "status": "warn",
                "note": "part not found in component library",
                "datasheet_url": "",
                "datasheet_local": "",
            })
            continue
        n_parts += 1

        if isinstance(spec, MultiplierSpec):
            rows.extend(_check_multiplier(nid, spec, params, f_out))
        elif isinstance(spec, AmplifierSpec):
            rows.extend(_check_amplifier(nid, spec, params, f_out))
        elif isinstance(spec, MixerSpec):
            f_lo = in_by_port.get((nid, "lo_in"), 0.0)
            f_rf = in_by_port.get((nid, "rf_in"), 0.0)
            rows.extend(_check_mixer_bands(nid, spec, f_rf, f_lo, f_out))
        elif isinstance(spec, DdsSpec):
            rows.extend(_check_dds(nid, spec, params, clock_in.get(nid)))
        elif isinstance(spec, PllChipSpec):
            rows.extend(_check_pll_chip(nid, spec, params, f_out))
        elif isinstance(spec, VcoSpec):
            rows.extend(_check_vco(nid, spec, f_out))
        elif isinstance(spec, (DividerSpec, PhaseDetectorSpec)):
            rows.extend(_check_generic_band(nid, spec, f_out))
        else:
            rows.extend(_check_generic_band(nid, spec, f_out))

    counts = {"pass": 0, "warn": 0, "fail": 0, "info": 0}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {
        "rows": rows,
        "summary": {
            "n_parts_checked": n_parts,
            "n_checks": len(rows),
            **counts,
        },
    }
