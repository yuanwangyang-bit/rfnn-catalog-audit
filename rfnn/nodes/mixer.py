"""Two-input mixer with intermodulation spur table.

Given a local-oscillator tone ``f_LO`` and an RF input ``f_RF`` (both in Hz),
a mixer ideally produces ``|f_LO - f_RF|`` and ``f_LO + f_RF``. In practice
all combinations ``|m * f_LO + n * f_RF|`` for ``|m|, |n| <= M`` appear, with
    power that drops with intermodulation order ``|m| + |n| - 2``. The
attenuation per extra order (``ip_db_per_order``) is a learnable parameter
that can be calibrated against ADIsimRF / measured spur tables.

This node is the canonical "spur source" for downstream up/down-conversion
chains. It does NOT touch ``L_lin``; it emits a spur table that callers
write onto the spectrum via :meth:`SpectrumObject.add_spurs_kernel`.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject
from rfnn.utils.units import db_to_linear


def _enumerate_orders(m_max: int, n_max: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (m, n) integer pairs covering ``[-M..M] x [-N..N]`` minus (0,0)."""
    if m_max < 1 or n_max < 1:
        raise ValueError(f"order limits must be >= 1, got m_max={m_max}, n_max={n_max}")
    ms = torch.arange(-m_max, m_max + 1)
    ns = torch.arange(-n_max, n_max + 1)
    M, N = torch.meshgrid(ms, ns, indexing="ij")
    M = M.reshape(-1)
    N = N.reshape(-1)
    keep = ~((M == 0) & (N == 0))                              # drop DC entry
    return M[keep], N[keep]


class Mixer(RFNode):
    """Up/down-conversion mixer that exposes its (m, n) spur table.

    Parameters
    ----------
    batch:
        Number of parallel candidate designs.
    m_max, n_max:
        Order truncation. With ``m_max = n_max = 3`` we enumerate 48 (m,n)
        combinations, which is plenty for design exploration.
    base_loss_db:
        Conversion loss of the fundamental ``(m, n) = (1, -1)`` product (the
        wanted IF). Default 6 dB (typical passive mixer).
    ip_db_per_order:
        Initial value (in dB) of the suppression per extra intermod order,
        i.e. spurs at order ``|m| + |n|`` are at ``-(order - 2) *
        ip_db_per_order`` dB below the wanted product. Real mixers see
        15-25 dB / order; we make it learnable in ``[5, 40]`` dB.  The
        wanted difference product itself is *not* written as a spur; first
        order LO/RF feedthrough is handled by a conservative fixed
        isolation term until per-part isolation curves are plumbed into
        the node.
    """

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="Mixer",
        category="mixer",
        description="Two-input mixer with (m,n) intermod spur table.",
        ports=[
            PortSpec("lo",     "spectrum", "in",
                     "LO spectrum (carrier f_LO + LO phase noise)"),
            PortSpec("rf",     "spectrum", "in",
                     "RF spectrum (carrier f_RF + RF phase noise)"),
            PortSpec("if_out", "spectrum", "out",
                     "IF spectrum at |f_LO - f_RF| (LO+RF noise + thermal floor)"),
            PortSpec("spurs",  "spurs",    "out",
                     "(m, n) intermodulation spur table"),
        ],
        params=[
            ParamSpec("m_max", "1", 1.0, 8.0, 3.0, integer=True),
            ParamSpec("n_max", "1", 1.0, 8.0, 3.0, integer=True),
            ParamSpec("base_loss_db", "dB", 0.0, 30.0, 6.0,
                      description="conversion loss of wanted IF"),
            ParamSpec("ip_db_per_order", "dB", 5.0, 40.0, 18.0,
                      description="suppression per extra intermod order"),
        ],
    )

    def __init__(
        self,
        batch: int = 1,
        m_max: int = 3,
        n_max: int = 3,
        base_loss_db: float = 6.0,
        ip_db_per_order: float = 18.0,
    ) -> None:
        super().__init__()
        self.m_max = int(m_max)
        self.n_max = int(n_max)

        ms, ns = _enumerate_orders(self.m_max, self.n_max)
        self.register_buffer("m_idx", ms.to(torch.float32))
        self.register_buffer("n_idx", ns.to(torch.float32))

        self.register_buffer(
            "base_loss_db",
            torch.tensor(float(base_loss_db), dtype=torch.float32),
        )
        self.raw_ip = nn.Parameter(self._init_ip(batch, ip_db_per_order))

    @staticmethod
    def _init_ip(batch: int, ip_db: float) -> torch.Tensor:
        lo, hi = 5.0, 40.0
        frac = (ip_db - lo) / (hi - lo)
        frac = max(min(frac, 0.999), 0.001)
        p = torch.logit(torch.tensor(frac))
        return p.expand(batch).clone()

    @property
    def ip_db_per_order(self) -> torch.Tensor:
        sig = torch.sigmoid(self.raw_ip)
        return 5.0 + sig * 35.0                                 # [B], dB

    @property
    def num_spurs(self) -> int:
        return int(self.m_idx.numel())

    def get_param_value(self, name: str) -> float:
        if name == "m_max":
            return float(self.m_max)
        if name == "n_max":
            return float(self.n_max)
        if name == "base_loss_db":
            return float(self.base_loss_db.item())
        if name == "ip_db_per_order":
            return float(self.ip_db_per_order.detach().mean().item())
        return super().get_param_value(name)

    # --------------------------------------------------------------- compute

    def spur_table(
        self,
        f_lo_hz: torch.Tensor,
        f_rf_hz: torch.Tensor,
        wanted_mn: tuple[int, int] = (1, -1),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (freqs_hz [B, K], powers_lin [B, K]) of all (m, n) products.

        ``f_lo_hz`` and ``f_rf_hz`` are ``[B]`` tensors (Hz). The wanted
        product ``wanted_mn = (1, -1)`` corresponds to the IF tone
        ``f_LO - f_RF`` and is deliberately set to zero power in this spur
        table: it is the desired carrier, not a spur.  The mirrored
        ``(-1, 1)`` term is also suppressed because we work with absolute
        frequencies.  First-order LO/RF feedthrough receives a fixed
        isolation penalty; higher-order products drop by
        ``(order - 2) * ip_db_per_order``.
        """
        if f_lo_hz.shape != f_rf_hz.shape:
            raise ValueError(
                f"f_lo and f_rf must share shape, got {tuple(f_lo_hz.shape)} vs "
                f"{tuple(f_rf_hz.shape)}"
            )
        m = self.m_idx.to(f_lo_hz.device).to(f_lo_hz.dtype)     # [K]
        n = self.n_idx.to(f_lo_hz.device).to(f_lo_hz.dtype)     # [K]

        f_lo = f_lo_hz.unsqueeze(-1)                            # [B, 1]
        f_rf = f_rf_hz.unsqueeze(-1)                            # [B, 1]
        freqs = (m * f_lo + n * f_rf).abs()                     # [B, K]

        order = m.abs() + n.abs()                               # [K]
        wanted_order = float(abs(wanted_mn[0]) + abs(wanted_mn[1]))
        # Suppression in dB relative to the wanted product.  Order-1 terms
        # are LO/RF feedthrough, not intermodulation products; use a
        # conservative isolation prior instead of letting them sit at the
        # conversion-loss level.
        ip = self.ip_db_per_order.unsqueeze(-1)                 # [B, 1]
        attenuation_db = (order - wanted_order).clamp_min(0.0) * ip
        feedthrough = order < wanted_order
        if feedthrough.any():
            attenuation_db = torch.where(
                feedthrough.unsqueeze(0),
                torch.full_like(attenuation_db, 45.0),
                attenuation_db,
            )
        spur_db = -self.base_loss_db - attenuation_db           # [B, K]
        powers_lin = db_to_linear(spur_db)
        wanted = (
            ((m == float(wanted_mn[0])) & (n == float(wanted_mn[1])))
            | ((m == float(-wanted_mn[0])) & (n == float(-wanted_mn[1])))
        )
        if wanted.any():
            powers_lin = torch.where(
                wanted.unsqueeze(0),
                torch.zeros_like(powers_lin),
                powers_lin,
            )
        return freqs, powers_lin

    # ----------------------------------------------------------- noise prop
    # M9.2 extension: noise propagation through the mixer.
    #
    # For an ideal mixer driven by independent LO and RF tones, the output
    # phase noise is the *power-additive* combination of the two inputs
    # at the wanted IF, plus a thermal floor set by the conversion loss
    # and the RF level (treating loss as an effective noise figure):
    #
    #     L_IF(f) = L_LO(f) + L_RF(f)        (linear addition, both 1/Hz)
    #              + kT * 10^(IL/10) / P_RF  (thermal contribution)
    #
    # The (m,n) intermod spurs computed by :meth:`spur_table` / :meth:`add_to`
    # are unchanged - they correspond to deterministic tone products, while
    # the noise-propagation path here handles the broadband PN floor.

    def propagate_noise(
        self,
        lo_spec: SpectrumObject,
        rf_spec: SpectrumObject,
        rf_level_dbm: torch.Tensor | float = -10.0,
    ) -> SpectrumObject:
        """Combine LO and RF phase noise into the IF spectrum.

        Both ``lo_spec`` and ``rf_spec`` must share the same ``offsets``
        and batch size. The output spectrum:

        * inherits ``rf_spec.offsets`` (or ``lo_spec.offsets``);
        * has ``f_center`` = ``|lo_spec.f_center - rf_spec.f_center|``
          (the wanted IF for ``wanted_mn = (1, -1)``);
        * ``L_lin = lo_spec.L_lin + rf_spec.L_lin + thermal_floor`` where
          ``thermal_floor = kT * 10^(IL/10) / P_RF``;
        * ``spurs = lo_spec.spurs + rf_spec.spurs`` (forwarded - the
          (m, n) spur table from :meth:`add_to` should be added separately
          if desired).
        """
        if lo_spec.offsets.shape != rf_spec.offsets.shape:
            raise ValueError(
                f"LO and RF specs must share offsets shape, got "
                f"{tuple(lo_spec.offsets.shape)} vs {tuple(rf_spec.offsets.shape)}"
            )
        if lo_spec.batch != rf_spec.batch:
            raise ValueError(
                f"LO and RF specs must share batch, got {lo_spec.batch} vs {rf_spec.batch}"
            )

        # Thermal floor: kT * NF / P_sig in linear, where NF = IL for a passive mixer.
        kT_dbm_per_hz = -174.0
        if isinstance(rf_level_dbm, torch.Tensor):
            p_rf = rf_level_dbm.to(self.base_loss_db.device).to(self.base_loss_db.dtype)
        else:
            p_rf = torch.full_like(self.base_loss_db, float(rf_level_dbm))
        thermal_db = kT_dbm_per_hz + self.base_loss_db - p_rf            # [B] or scalar
        if thermal_db.ndim == 0:
            thermal_db = thermal_db.expand(lo_spec.batch).contiguous()
        thermal_lin = torch.pow(torch.tensor(10.0, device=thermal_db.device,
                                             dtype=thermal_db.dtype),
                                thermal_db / 10.0).unsqueeze(-1)         # [B, 1]

        L_if = lo_spec.L_lin + rf_spec.L_lin + thermal_lin
        spurs_if = lo_spec.spurs + rf_spec.spurs

        # IF carrier: |f_LO - f_RF| (wanted = (1, -1) product).
        f_if = (lo_spec.f_center - rf_spec.f_center).abs()

        from dataclasses import replace
        return replace(rf_spec, L_lin=L_if, spurs=spurs_if, f_center=f_if)

    def add_to(
        self,
        spec: SpectrumObject,
        f_lo_hz: torch.Tensor,
        f_rf_hz: torch.Tensor,
        kernel_sigma_hz: float | torch.Tensor = 1.0e3,
        wanted_mn: tuple[int, int] = (1, -1),
        as_offsets_from: torch.Tensor | None = None,
    ) -> SpectrumObject:
        """Compute the spur table and write it onto the SpectrumObject.

        ``as_offsets_from`` (Hz, ``[B]``) lets the caller specify a center
        frequency from which spur positions become offsets (so they line up
        with the ``spec.offsets`` axis). If ``None`` we use ``spec.f_center``.
        """
        if as_offsets_from is None:
            as_offsets_from = spec.f_center
        freqs_abs, powers = self.spur_table(f_lo_hz, f_rf_hz, wanted_mn=wanted_mn)
        offsets_from_carrier = (freqs_abs - as_offsets_from.unsqueeze(-1)).abs()
        return spec.add_spurs_kernel(offsets_from_carrier, powers, sigma=kernel_sigma_hz)

    # --------------------------------------------------------------- forward

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        """Smoke test only: emit the wanted IF as a single-tone spur at offset 0.

        Real use should call :meth:`add_to` with an explicit (f_LO, f_RF).
        """
        zero = torch.zeros_like(spec.f_center)
        return self.add_to(spec, f_lo_hz=spec.f_center, f_rf_hz=zero)

    def physical_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.raw_ip.device, dtype=self.raw_ip.dtype)
