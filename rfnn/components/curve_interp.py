"""M14.5c: datasheet curve interpolation helpers."""
from __future__ import annotations
import math
import torch
from rfnn.components.schema import GainPoint, PhaseNoisePoint, SfdrPoint

def interp_pn_at(points, offset_hz, fallback_dbc_hz):
    if not points:
        return fallback_dbc_hz
    pts = sorted(points, key=lambda p: p.offset_hz)
    if offset_hz <= pts[0].offset_hz:
        return float(pts[0].pn_dbc_hz)
    if offset_hz >= pts[-1].offset_hz:
        return float(pts[-1].pn_dbc_hz)
    for lo, hi in zip(pts[:-1], pts[1:]):
        if lo.offset_hz <= offset_hz <= hi.offset_hz:
            x_lo, x_hi, x = math.log10(lo.offset_hz), math.log10(hi.offset_hz), math.log10(offset_hz)
            t = (x - x_lo) / max(x_hi - x_lo, 1e-12)
            return float(lo.pn_dbc_hz * (1.0 - t) + hi.pn_dbc_hz * t)
    return float(pts[-1].pn_dbc_hz)

def interp_gain_at(points, f_hz):
    if not points:
        return GainPoint(f_hz=f_hz, gain_db=15.0, nf_db=3.0, iip3_dbm=20.0, p1db_dbm=10.0)
    pts = sorted(points, key=lambda p: p.f_hz)
    if f_hz <= pts[0].f_hz:
        return pts[0]
    if f_hz >= pts[-1].f_hz:
        return pts[-1]
    for lo, hi in zip(pts[:-1], pts[1:]):
        if lo.f_hz <= f_hz <= hi.f_hz:
            x_lo, x_hi, x = (math.log10(v) for v in (lo.f_hz, hi.f_hz, f_hz))
            t = (x - x_lo) / max(x_hi - x_lo, 1e-12)
            def _mix(a, b):
                if a is None or b is None:
                    return a if a is not None else b
                return a * (1.0 - t) + b * t
            return GainPoint(f_hz=f_hz, gain_db=_mix(lo.gain_db, hi.gain_db), nf_db=_mix(lo.nf_db, hi.nf_db),
                iip3_dbm=_mix(lo.iip3_dbm, hi.iip3_dbm), p1db_dbm=_mix(lo.p1db_dbm, hi.p1db_dbm),
                output_power_dbm=_mix(lo.output_power_dbm, hi.output_power_dbm))
    return pts[-1]

def interp_sfdr_at(points, f_hz, fallback_dbc):
    if not points:
        return fallback_dbc
    pts = sorted(points, key=lambda p: p.f_out_hz)
    if f_hz <= pts[0].f_out_hz:
        return float(pts[0].sfdr_dbc)
    if f_hz >= pts[-1].f_out_hz:
        return float(pts[-1].sfdr_dbc)
    for lo, hi in zip(pts[:-1], pts[1:]):
        if lo.f_out_hz <= f_hz <= hi.f_out_hz:
            x_lo, x_hi, x = (math.log10(v) for v in (lo.f_out_hz, hi.f_out_hz, f_hz))
            t = (x - x_lo) / max(x_hi - x_lo, 1e-12)
            return float(lo.sfdr_dbc * (1.0 - t) + hi.sfdr_dbc * t)
    return float(pts[-1].sfdr_dbc)

def select_pn_points_for_carrier(points, f_carrier_hz, rel_tol=0.08):
    if not points:
        return []
    near = [p for p in points if abs(p.f_carrier_hz - f_carrier_hz) / max(f_carrier_hz, 1.0) <= rel_tol]
    return near if len(near) >= 2 else list(points)

def fit_leeson_corner_from_pn(points):
    if len(points) < 2:
        return 50.0e3
    pts = sorted(points, key=lambda p: p.offset_hz)
    best = 50.0e3
    for lo, hi in zip(pts[:-1], pts[1:]):
        if lo.offset_hz <= 0 or hi.offset_hz <= lo.offset_hz:
            continue
        decades = math.log10(hi.offset_hz / lo.offset_hz)
        if decades <= 0:
            continue
        slope = (hi.pn_dbc_hz - lo.pn_dbc_hz) / decades
        if slope > -10.0:
            best = float(lo.offset_hz)
            break
    return min(max(best, 1.0e3), 1.0e7)

def pn_table_psd_lin(offsets, table_offsets_hz, table_dbc_hz, batch):
    device, dtype = offsets.device, offsets.dtype
    t_off = table_offsets_hz.to(device=device, dtype=dtype)
    t_dbc = table_dbc_hz.to(device=device, dtype=dtype)
    if t_off.numel() < 2:
        floor = 10.0 ** (float(t_dbc[0]) / 10.0) if t_dbc.numel() else 1.0e-12
        return torch.full((batch, offsets.numel()), floor, device=device, dtype=dtype)
    log_off = torch.log10(offsets.clamp(min=1.0))
    log_tab = torch.log10(t_off.clamp(min=1.0))
    dbc = torch.empty_like(log_off)
    for i, x in enumerate(log_off):
        if x <= log_tab[0]:
            dbc[i] = t_dbc[0]
        elif x >= log_tab[-1]:
            dbc[i] = t_dbc[-1]
        else:
            j = int(torch.searchsorted(log_tab, x, right=True).clamp(min=1, max=log_tab.numel() - 1))
            x_lo, x_hi = log_tab[j - 1], log_tab[j]
            t = (x - x_lo) / (x_hi - x_lo).clamp(min=1e-12)
            dbc[i] = t_dbc[j - 1] * (1.0 - t) + t_dbc[j] * t
    lin = torch.pow(torch.tensor(10.0, device=device, dtype=dtype), dbc / 10.0)
    return lin.unsqueeze(0).expand(batch, -1)

def nf_db_from_gain_curve(f_hz, curve_f_hz, curve_nf_db):
    if curve_f_hz.numel() < 2:
        return curve_nf_db[0].expand_as(f_hz) if curve_nf_db.numel() else torch.full_like(f_hz, 3.0)
    log_f = torch.log10(f_hz.clamp(min=1.0))
    log_tab = torch.log10(curve_f_hz.clamp(min=1.0))
    out = torch.empty_like(f_hz)
    for b in range(f_hz.shape[0]):
        x = log_f[b]
        if x <= log_tab[0]:
            out[b] = curve_nf_db[0]
        elif x >= log_tab[-1]:
            out[b] = curve_nf_db[-1]
        else:
            j = int(torch.searchsorted(log_tab, x, right=True).clamp(min=1, max=log_tab.numel() - 1))
            x_lo, x_hi = log_tab[j - 1], log_tab[j]
            t = (x - x_lo) / (x_hi - x_lo).clamp(min=1e-12)
            out[b] = curve_nf_db[j - 1] * (1.0 - t) + curve_nf_db[j] * t
    return out
