"""Lightweight config loaders.

We deliberately stay on plain PyYAML (rather than Hydra) for the M2/M3 single-
target regression scripts: they don't need composition or sweeps yet, and a
single dependency keeps the smoke-test surface minimal.

When the project graduates to multi-target sweeps in M5+, this module will be
extended (or replaced by Hydra entry points).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TargetSpec:
    """Parsed contents of a `configs/targets/*.yaml` baseline file."""

    chip: str
    topology: str
    notes: str
    f_carrier_hz: float
    f_pfd_hz: float
    n_div: float
    anchors_hz: list[float]
    anchors_dbc_hz: list[float]
    fit: dict[str, Any]
    acceptance: dict[str, Any]
    raw: dict[str, Any]

    @property
    def num_anchors(self) -> int:
        return len(self.anchors_hz)


def load_target(path: str | Path) -> TargetSpec:
    """Load a baseline target YAML and return a typed :class:`TargetSpec`.

    Raises
    ------
    FileNotFoundError, KeyError
        On missing file or required keys.
    """
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    topo = cfg["topology_frozen"]
    anchors_dict = cfg["pn_anchors_dbc_hz"]

    # Sort by frequency so plots / loss vectors are monotonic.
    sorted_anchors = sorted((float(k), float(v)) for k, v in anchors_dict.items())
    anchors_hz = [a[0] for a in sorted_anchors]
    anchors_dbc_hz = [a[1] for a in sorted_anchors]

    # Equivalent N: Int-N gives n_div directly; Frac-N derives N = n_int + k/M.
    if "n_div" in topo:
        n_div = float(topo["n_div"])
    elif "n_int" in topo:
        k = float(topo.get("k_frac", 0))
        m = float(topo.get("m_frac", 1))
        n_div = float(topo["n_int"]) + k / max(m, 1.0)
    else:
        raise KeyError("topology_frozen needs either 'n_div' or 'n_int'")

    return TargetSpec(
        chip=str(cfg["chip"]),
        topology=str(cfg["topology"]),
        notes=str(cfg.get("notes", "")),
        f_carrier_hz=float(topo["f_carrier_hz"]),
        f_pfd_hz=float(topo["f_pfd_hz"]),
        n_div=n_div,
        anchors_hz=anchors_hz,
        anchors_dbc_hz=anchors_dbc_hz,
        fit=dict(cfg.get("fit", {})),
        acceptance=dict(cfg.get("acceptance", {})),
        raw=cfg,
    )
