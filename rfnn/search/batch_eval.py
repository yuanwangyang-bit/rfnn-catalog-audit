"""Batched hard evaluation for isomorphic simple PLL / LoopMotif chains.

Accelerates stage_hybrid scoring when many candidates share the same
``XO -> ClosedLoopPLL|LoopMotif(div:N) -> Amp*`` skeleton and only differ
in continuous parameters (LF / kphi / XO floors / ...).  The expensive
closed-loop PN forward runs once at ``batch=B`` (CUDA when available);
datasheet / BOM / composite scoring stay per-candidate so rankings
match the serial path.
"""

from __future__ import annotations

import re
from typing import Any

import torch

from rfnn.core.spectrum import SpectrumObject
from rfnn.losses.jitter import integrated_jitter_seconds
from rfnn.nodes.amplifier import RFAmplifier
from rfnn.nodes.closed_loop_pll import ClosedLoopPLL
from rfnn.nodes.loop_motif import LoopMotif
from rfnn.nodes.reference import ReferenceOscillator

_DIV_RECIPE_RE = re.compile(r"^div:(\d+(?:\.\d+)?)$")
_PASS_TYPES = frozenset({
    "ReferenceOscillator", "ReferenceDistribution",
    "ClosedLoopPLL", "LoopMotif",
    "RFAmplifier", "RFFilter",
})
_CORE_TYPES = frozenset({"ClosedLoopPLL", "LoopMotif"})


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def simple_pll_batch_key(graph_dict: dict[str, Any]) -> str | None:
    """Return a batch bucket key, or ``None`` if the graph is ineligible.

    Eligible graphs contain exactly one ``ClosedLoopPLL`` or
    ``LoopMotif(div:N)`` core, a single ``ReferenceOscillator``, and only
    optional ``RFAmplifier`` / ``RFFilter`` / ``ReferenceDistribution``
    nodes.  The key pins discrete structure (recipe / N / M / D / part /
    post-chain types) so only continuous-parameter siblings share a batch.
    """
    nodes = list(graph_dict.get("nodes") or [])
    if not nodes:
        return None
    for n in nodes:
        if str(n.get("type")) not in _PASS_TYPES:
            return None

    cores = [n for n in nodes if str(n.get("type")) in _CORE_TYPES]
    xos = [n for n in nodes if str(n.get("type")) == "ReferenceOscillator"]
    if len(cores) != 1 or len(xos) != 1:
        return None

    core = cores[0]
    ctype = str(core.get("type"))
    params = dict(core.get("params") or {})
    if ctype == "LoopMotif":
        recipe = str(params.get("recipe") or "")
        if not _DIV_RECIPE_RE.match(recipe):
            return None
        if "mix:" in recipe or "ddsdiv:" in recipe:
            return None
        n_div = recipe.split(":", 1)[1]
        m_out, d_out = "1", "1"
    else:
        try:
            n_div = str(int(round(float(params.get("n_div", 1)))))
        except (TypeError, ValueError):
            return None
        try:
            m_out = str(int(round(float(params.get("output_mult", 1) or 1))))
            d_out = str(int(round(float(params.get("channel_div", 1) or 1))))
        except (TypeError, ValueError):
            return None
        recipe = f"div:{n_div}"

    part = str(params.get("_part_number") or "")
    post = tuple(
        str(n.get("type"))
        for n in nodes
        if str(n.get("type")) in ("RFAmplifier", "RFFilter")
    )
    # Filters can change carrier-dependent response; exclude for now.
    if any(t == "RFFilter" for t in post):
        return None
    return f"{ctype}|{recipe}|M{m_out}|D{d_out}|{part}|post={','.join(post)}"


def _copy_batch_slot(dst: torch.nn.Module, src: torch.nn.Module, index: int) -> None:
    """Copy ``src`` (batch=1) tensors into ``dst`` (batch=B) at ``index``."""
    dsd = dst.state_dict()
    ssd = src.state_dict()
    for key, sv in ssd.items():
        if key not in dsd:
            continue
        dv = dsd[key]
        if not isinstance(dv, torch.Tensor) or not isinstance(sv, torch.Tensor):
            continue
        if dv.shape == sv.shape:
            continue
        if (dv.ndim >= 1 and dv.shape[0] > 1 and sv.shape[0] == 1
                and dv.shape[1:] == sv.shape[1:]):
            dv[index].copy_(sv[0].to(device=dv.device, dtype=dv.dtype))


def _core_from_dict(node: dict[str, Any], *, batch: int) -> torch.nn.Module:
    ctype = str(node.get("type"))
    raw = dict(node.get("params") or {})
    clean = {k: v for k, v in raw.items() if not str(k).startswith("_")}
    for k in ("vco_pn_offsets_hz", "vco_pn_dbc_hz"):
        if k in raw and k not in clean:
            clean[k] = raw[k]
    data = {"type": ctype, "params": clean}
    if ctype == "ClosedLoopPLL":
        return ClosedLoopPLL.from_dict(data, batch=batch)
    return LoopMotif.from_dict(data, batch=batch)


def _xo_from_dict(node: dict[str, Any], *, batch: int) -> ReferenceOscillator:
    params = {
        k: v for k, v in (node.get("params") or {}).items()
        if not str(k).startswith("_")
    }
    return ReferenceOscillator.from_dict(
        {"type": "ReferenceOscillator", "params": params}, batch=batch,
    )


def _amp_from_dict(node: dict[str, Any], *, batch: int) -> RFAmplifier:
    params = {
        k: v for k, v in (node.get("params") or {}).items()
        if not str(k).startswith("_")
    }
    return RFAmplifier.from_dict(
        {"type": "RFAmplifier", "params": params}, batch=batch,
    )


def _find_nodes(graph_dict: dict[str, Any]) -> tuple[dict, dict, list[dict]]:
    xo = next(n for n in graph_dict["nodes"]
              if n.get("type") == "ReferenceOscillator")
    core = next(n for n in graph_dict["nodes"]
                if n.get("type") in _CORE_TYPES)
    amps = [n for n in graph_dict["nodes"] if n.get("type") == "RFAmplifier"]
    return xo, core, amps


def evaluate_simple_pll_chains_batch(
    graph_dicts: list[dict[str, Any]],
    *,
    resolution: int = 256,
    jitter_band: tuple[float, float] = (12.0e3, 20.0e6),
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Evaluate isomorphic simple PLL chains in one batched forward.

    Returns dicts shaped like :func:`rfnn.server.evaluate.evaluate_flow_graph`.
    """
    if not graph_dicts:
        return []
    from rfnn.server.evaluate import evaluate_flow_graph

    if len(graph_dicts) == 1:
        return [evaluate_flow_graph(
            graph_dicts[0], resolution=resolution, jitter_band=jitter_band,
        )]

    key0 = simple_pll_batch_key(graph_dicts[0])
    if key0 is None or any(simple_pll_batch_key(g) != key0 for g in graph_dicts):
        return [
            evaluate_flow_graph(g, resolution=resolution, jitter_band=jitter_band)
            for g in graph_dicts
        ]

    dev = torch.device(device) if device is not None else _device()
    B = len(graph_dicts)
    parsed = [_find_nodes(g) for g in graph_dicts]

    xo_shell = _xo_from_dict(parsed[0][0], batch=B).to(dev)
    core_shell = _core_from_dict(parsed[0][1], batch=B).to(dev)
    amp_shells: list[RFAmplifier] = []
    n_amps = len(parsed[0][2])
    for a_idx in range(n_amps):
        amp_shells.append(_amp_from_dict(parsed[0][2][a_idx], batch=B).to(dev))

    with torch.no_grad():
        for i, (xo_n, core_n, amp_ns) in enumerate(parsed):
            xo_i = _xo_from_dict(xo_n, batch=1).to(dev)
            core_i = _core_from_dict(core_n, batch=1).to(dev)
            _copy_batch_slot(xo_shell, xo_i, i)
            _copy_batch_slot(core_shell, core_i, i)
            for a_idx, amp_n in enumerate(amp_ns):
                amp_i = _amp_from_dict(amp_n, batch=1).to(dev)
                _copy_batch_slot(amp_shells[a_idx], amp_i, i)

        f_ref = xo_shell.f_carrier_hz.detach()
        empty = SpectrumObject.empty(
            batch=B, f_center=f_ref, resolution=int(resolution),
            f_min=10.0, f_max=1.0e8, device=dev,
        )
        L_ref = xo_shell.noise_psd_lin(empty.offsets)
        ref = SpectrumObject(
            f_center=f_ref,
            offsets=empty.offsets,
            L_lin=L_ref,
            spurs=torch.zeros_like(L_ref),
        )
        out = core_shell(ref)
        for amp in amp_shells:
            out = amp(out)

        L_dbc = out.to_dBcHz().detach().cpu()
        offsets = out.offsets.detach().cpu()
        jitter = integrated_jitter_seconds(
            out, f_low_hz=jitter_band[0], f_high_hz=jitter_band[1],
        ).detach().cpu()
        f_c = out.f_center.detach().cpu()
        spurs_db = out.spurs_dBc().detach().cpu()

    from rfnn.io.flow_graph import FlowGraph
    from rfnn.server.evaluate import _merge_spur_metric

    results: list[dict[str, Any]] = []
    for i, gdict in enumerate(graph_dicts):
        row = spurs_db[i]
        finite = row[torch.isfinite(row)]
        spur_db = float(finite.max().item()) if finite.numel() > 0 else float("nan")
        graph = FlowGraph.from_dict(gdict)
        spur_db, spur_estimated = _merge_spur_metric(graph, spur_db)
        metrics: dict[str, Any] = {
            "f_carrier_hz":   float(f_c[i].item()),
            "jitter_seconds": float(jitter[i].item()),
            "max_spur_dbc":   spur_db,
            "max_spur_estimated": bool(spur_estimated),
            "sink_node_id":   "batched_pll",
            "template":       graph.meta.get("template", "batched_simple_pll"),
            "batched":        True,
        }
        if spur_estimated:
            metrics["spur_model"] = "heuristic_real_part_spur_v1"
        results.append({
            "offsets_hz": offsets.tolist(),
            "L_dbc_hz":   L_dbc[i].tolist(),
            "metrics":    metrics,
        })
    return results
