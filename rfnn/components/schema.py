"""Pydantic v2 schema for the RF component datasheet library (M14.1).

Design principles
-----------------

1.  **One YAML file per part.** Each file is a flat mapping with a
    ``category`` discriminator that selects which subclass of
    :class:`ComponentSpec` it parses into. This keeps version-control
    diffs minimal and makes it trivial to crowdsource new parts.

2.  **Canonical engineering units only** (Hz, dBm, dBc/Hz, A, V, °C, $).
    Everything is stored in linear / log units exactly as the datasheet
    prints them; the runtime converts to the supernet's internal scale
    when a node is instantiated.

3.  **Curves are sparse tables, not closed-form fits.** Manufacturers
    publish phase-noise PSD at a handful of offsets (1 kHz / 10 kHz /
    100 kHz / 1 MHz / 10 MHz) and SFDR / IIP3 / gain at a handful of
    frequencies; we store exactly those points and interpolate at load
    time. This avoids "what curve fit did the manufacturer use?"
    debates and keeps every entry one ``vim`` away from the printed PDF.

4.  **Provenance is mandatory.** Every entry must cite the datasheet
    revision and source URL so a reviewer can audit it. Auto-scraped
    entries also carry the scraper version + timestamp so we can
    re-pull when a manufacturer publishes errata.

5.  **No PyTorch in this layer.** The schema is pure data so the GUI
    front-end (which doesn't depend on torch) can render the
    "Substitute part" picker by importing this module alone.

The categories below cover ~95 % of frequency-synthesizer designs:

    vco          standalone VCO (e.g. HMC1166)
    pll_chip     PLL synthesizer IC (e.g. LMX2820, ADF4372)
    dds          direct-digital synthesizer (e.g. AD9914)
    mixer        active or passive RF mixer (e.g. LTC5552)
    amplifier    LNA / driver / PA (e.g. HMC8410)
    filter       LPF / BPF / cavity / SAW / cer (e.g. TFS5000A)
    divider          prescaler / static divider (e.g. HMC365)
    multiplier       frequency doubler / tripler / harmonic generator (e.g. HMC561)
    phase_detector   standalone PFD + charge pump (e.g. HMC439, ADF4001)
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)

# ----------------------------------------------------------------- categories

ALL_CATEGORIES: tuple[str, ...] = (
    "vco", "pll_chip", "dds", "mixer", "amplifier", "filter", "divider",
    "multiplier", "phase_detector", "reference",
)


# ----------------------------------------------------------------- shared blocks


class Provenance(BaseModel):
    """Where this datasheet entry came from.

    Mandatory on every part so a reviewer can audit values against the
    printed PDF.
    """
    model_config = ConfigDict(extra="forbid")

    datasheet_url:    str = Field(description="canonical PDF / vendor product page URL")
    datasheet_rev:    str = Field(description="datasheet revision string (e.g. 'Rev. C')")
    datasheet_file:   str | None = Field(
        default=None,
        description="optional path to archived PDF relative to rfnn/components/ "
                    "(e.g. 'datasheets/amplifier/GALI-6+.pdf')",
    )
    captured_by:      str = Field(description="agent: 'manual:<author>' or 'scraper:<ver>'")
    captured_at:      str = Field(description="ISO-8601 UTC timestamp of capture")
    notes:            str = Field(default="", description="free-form caveats / errata")


class PackageSize(BaseModel):
    """Body outline in millimetres (L × W × H).

    ``source='datasheet'`` when the numbers were transcribed from the
    mechanical drawing; ``source='inferred'`` when
    :func:`infer_package_size` parsed the free-form ``package`` string.
    """
    model_config = ConfigDict(extra="forbid")

    length_mm:  PositiveFloat
    width_mm:   PositiveFloat
    height_mm:  PositiveFloat | None = None
    source:     Literal["datasheet", "inferred"] = "datasheet"


_INCH_MM = 25.4

# JEDEC / EIA chip and common RF outlines when the package string has no
# numeric L×W.  Heights are typical body (not including leads / connectors).
_NAMED_OUTLINES_MM: dict[str, tuple[float, float, float | None]] = {
    "0201":   (0.60, 0.30, 0.30),
    "0402":   (1.00, 0.50, 0.35),
    "0603":   (1.60, 0.80, 0.45),
    "0805":   (2.00, 1.25, 0.50),
    "1206":   (3.20, 1.60, 0.60),
    "1210":   (3.20, 2.50, 0.60),
    "sot-23": (2.90, 1.30, 1.00),
    "sot-26": (2.90, 1.60, 1.15),
    "sot-89": (4.50, 2.50, 1.50),
    "sot-363": (2.10, 2.00, 0.90),
    "tssop-16": (5.00, 4.40, 1.20),
    "tssop-8":  (3.00, 4.40, 1.20),
    "to-8":   (13.7, 13.7, 7.0),
    "sma":    (12.7, 12.7, 10.0),
}


def infer_package_size(package: str | None) -> PackageSize | None:
    """Best-effort L×W×H from a free-form ``package`` string.

    Understands ``5x5 mm``, ``4 mm × 4 mm × 0.75 mm``, ``1.25 in cube``,
    ``1.25 x 1.25 x 0.75 in``, and named outlines (``0805``, ``SOT-89``,
    ``TO-8``).  Returns ``None`` when nothing numeric or named matches.
    """
    if not package or package.strip().lower() in {"unspecified", "die", ""}:
        return None
    text = package.strip()
    low = text.lower()

    # Inch brick: "1.75 x 2.94 x 1 in" / "1.25 × 1.25 × 0.75 in"
    m = re.search(
        r"(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*[x×]\s*"
        r"(\d+(?:\.\d+)?)\s*in\b",
        low,
    )
    if m:
        return PackageSize(
            length_mm=float(m.group(1)) * _INCH_MM,
            width_mm=float(m.group(2)) * _INCH_MM,
            height_mm=float(m.group(3)) * _INCH_MM,
            source="inferred",
        )

    # "1.25 in cube"
    m = re.search(r"(\d+(?:\.\d+)?)\s*in(?:ch(?:es)?)?\s+cube\b", low)
    if m:
        side = float(m.group(1)) * _INCH_MM
        return PackageSize(
            length_mm=side, width_mm=side, height_mm=side, source="inferred",
        )

    # "0.5x0.5 in" / "0.5 × 0.5 in"
    m = re.search(
        r"(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*in\b", low,
    )
    if m:
        return PackageSize(
            length_mm=float(m.group(1)) * _INCH_MM,
            width_mm=float(m.group(2)) * _INCH_MM,
            source="inferred",
        )

    # Metric: "5x5x0.9 mm" or "4 mm × 4 mm × 0.75 mm" or "9x14 mm"
    m = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:mm)?\s*[x×]\s*"
        r"(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:[x×]\s*(\d+(?:\.\d+)?)\s*)?mm\b",
        low,
    )
    if m:
        return PackageSize(
            length_mm=float(m.group(1)),
            width_mm=float(m.group(2)),
            height_mm=float(m.group(3)) if m.group(3) else None,
            source="inferred",
        )

    for name, (length, width, height) in _NAMED_OUTLINES_MM.items():
        if re.search(rf"(?<![\w.]){re.escape(name)}(?![\w.])", low):
            return PackageSize(
                length_mm=length, width_mm=width, height_mm=height,
                source="inferred",
            )
    return None


class Supply(BaseModel):
    """DC bias requirements (one entry per supply rail)."""
    model_config = ConfigDict(extra="forbid")

    rail:             str = Field(description="rail label, e.g. 'VCC', 'VPOS', 'VTUNE'")
    voltage_v:        PositiveFloat
    current_typ_ma:   PositiveFloat
    current_max_ma:   PositiveFloat | None = None

    @model_validator(mode="after")
    def _check_max_ge_typ(self) -> "Supply":
        if self.current_max_ma is not None and self.current_max_ma < self.current_typ_ma:
            raise ValueError(
                f"current_max_ma ({self.current_max_ma}) < current_typ_ma "
                f"({self.current_typ_ma}) on rail {self.rail!r}"
            )
        return self


class TemperatureRange(BaseModel):
    """Operating temperature window."""
    model_config = ConfigDict(extra="forbid")

    t_min_c:          float = Field(description="min operating temperature, °C")
    t_max_c:          float = Field(description="max operating temperature, °C")

    @model_validator(mode="after")
    def _check_order(self) -> "TemperatureRange":
        if self.t_max_c <= self.t_min_c:
            raise ValueError(f"t_max_c ({self.t_max_c}) <= t_min_c ({self.t_min_c})")
        return self


class PhaseNoisePoint(BaseModel):
    """One (offset, dBc/Hz) datapoint from a PN curve.

    The datasheet may also condition this on the RF carrier frequency
    (VCO PN typically rises with f_carrier); store that condition with
    each point so we can interpolate in 2-D.
    """
    model_config = ConfigDict(extra="forbid")

    offset_hz:        PositiveFloat
    pn_dbc_hz:        float
    f_carrier_hz:     PositiveFloat | None = Field(
        default=None,
        description="optional carrier condition; required for VCO/PLL "
                    "where PN scales with f_carrier",
    )


class SfdrPoint(BaseModel):
    """One (output frequency, SFDR / spur dBc) datapoint.

    Used by DDS, frequency multipliers, and any stage whose worst-case
    spur level depends on the output band.
    """
    model_config = ConfigDict(extra="forbid")

    f_out_hz:         PositiveFloat
    sfdr_dbc:         float = Field(
        description="worst spur level relative to carrier (dBc, "
                    "negative); -60 means worst spur is 60 dB below carrier",
    )
    f_clk_hz:         PositiveFloat | None = Field(
        default=None,
        description="optional clock condition (DDS only)",
    )


class GainPoint(BaseModel):
    """One (frequency, gain dB, NF dB, IIP3 dBm, P1dB dBm) datapoint."""
    model_config = ConfigDict(extra="forbid")

    f_hz:             PositiveFloat
    gain_db:          float | None = None
    nf_db:            NonNegativeFloat | None = None
    iip3_dbm:         float | None = None
    p1db_dbm:         float | None = None
    output_power_dbm: float | None = None


class IsolationPoint(BaseModel):
    """One (frequency, port-pair-isolation dB) entry for mixers."""
    model_config = ConfigDict(extra="forbid")

    f_hz:             PositiveFloat
    lo_to_rf_db:      NonNegativeFloat | None = None
    lo_to_if_db:      NonNegativeFloat | None = None
    rf_to_if_db:      NonNegativeFloat | None = None


# ----------------------------------------------------------------- shared base


class ComponentSpec(BaseModel):
    """Common header for every part in the library.

    Subclasses add a category-specific block; the discriminator field is
    ``category``, which also names the directory the file lives in.
    """
    model_config = ConfigDict(extra="forbid")

    # ----- identity
    part_number:      str = Field(description="manufacturer's order code (case-sensitive)")
    manufacturer:     str = Field(description="e.g. 'Analog Devices', 'Texas Instruments'")
    description:      str = Field(description="one-line human summary")
    category:         Literal["vco", "pll_chip", "dds", "mixer",
                              "amplifier", "filter", "divider",
                              "multiplier", "phase_detector", "reference"]

    # ----- operating envelope
    f_min_hz:         PositiveFloat = Field(description="lower bound of usable RF band")
    f_max_hz:         PositiveFloat = Field(description="upper bound of usable RF band")

    # ----- physical / commercial
    package:          str = Field(default="unspecified",
                                  description="e.g. 'QFN-32 5x5', 'SOT-23', 'cavity-HMC'")
    size:             PackageSize | None = Field(
        default=None,
        description="body outline L×W×H in mm; omit to infer from package",
    )
    supplies:         list[Supply] = Field(default_factory=list)
    temperature:      TemperatureRange | None = None
    price_usd:        NonNegativeFloat | None = Field(
        default=None,
        description="indicative unit price at qty=1 (USD); leave null if unknown",
    )
    rohs:             bool = True

    # ----- audit trail
    provenance:       Provenance

    @model_validator(mode="after")
    def _check_band_order(self) -> "ComponentSpec":
        if self.f_max_hz <= self.f_min_hz:
            raise ValueError(
                f"{self.part_number}: f_max_hz ({self.f_max_hz}) "
                f"must be > f_min_hz ({self.f_min_hz})"
            )
        return self

    def total_power_mw_typ(self) -> float:
        """Sum-of-rails typical DC power, milliwatts (0 if no supplies given)."""
        return sum(s.voltage_v * s.current_typ_ma for s in self.supplies)

    def resolved_size(self) -> PackageSize | None:
        """Datasheet outline if present, otherwise inferred from ``package``."""
        if self.size is not None:
            return self.size
        return infer_package_size(self.package)


# ----------------------------------------------------------------- category specs


class VcoSpec(ComponentSpec):
    """Standalone VCO (e.g. HMC1166, CVCO55BE)."""
    category:                Literal["vco"]

    f_tune_min_hz:           PositiveFloat
    f_tune_max_hz:           PositiveFloat
    k_vco_hz_per_v_typ:      PositiveFloat = Field(description="VCO tuning sensitivity")
    output_power_dbm_typ:    float
    pushing_hz_per_v:        NonNegativeFloat | None = None
    pulling_hz_pp:           NonNegativeFloat | None = Field(
        default=None,
        description="frequency pulling under VSWR=2:1 load, peak-peak Hz",
    )
    harmonic_2f_dbc:         float | None = None
    harmonic_3f_dbc:         float | None = None
    phase_noise:             list[PhaseNoisePoint] = Field(
        default_factory=list,
        description="datasheet PN curve at typical f_carrier",
    )

    @model_validator(mode="after")
    def _check_tune_within_band(self) -> "VcoSpec":
        if self.f_tune_min_hz < self.f_min_hz - 1.0:
            raise ValueError(f"{self.part_number}: f_tune_min < f_min")
        if self.f_tune_max_hz > self.f_max_hz + 1.0:
            raise ValueError(f"{self.part_number}: f_tune_max > f_max")
        if self.f_tune_max_hz <= self.f_tune_min_hz:
            raise ValueError(f"{self.part_number}: tune band has zero / negative width")
        return self


class PllChipSpec(ComponentSpec):
    """PLL synthesizer IC (PFD + CP + optional integrated VCO + dividers).

    For chips with an *integrated* VCO (LMX2820, ADF4372), the
    integrated VCO's PN curve is stored here; the surrounding loop
    filter is *external* and chosen by the optimiser.
    """
    category:                Literal["pll_chip"]

    arch:                    Literal["integer_n", "frac_n_mash", "frac_n_delta_sigma"]
    f_pfd_max_hz:            PositiveFloat
    f_ref_max_hz:            PositiveFloat
    f_vco_min_hz:            PositiveFloat
    f_vco_max_hz:            PositiveFloat
    has_internal_vco:        bool = True
    n_div_min:               PositiveInt
    n_div_max:               PositiveInt
    cp_current_min_ua:       PositiveFloat
    cp_current_max_ua:       PositiveFloat
    cp_current_step_ua:      PositiveFloat | None = None
    fom_dbc_hz:              float = Field(
        description="PLL figure-of-merit (in-band PN normalisation, dBc/Hz "
                    "@ 1 Hz; -227 typical for modern parts)",
    )
    flicker_dbc_hz:          float = Field(
        description="1/f corner amplitude, dBc/Hz",
    )
    integrated_vco_pn:       list[PhaseNoisePoint] = Field(default_factory=list)
    spur_floor_dbc:          float | None = Field(
        default=None,
        description="typical worst integer-boundary spur (dBc)",
    )
    # --- RF path topology (VCO core ↔ RFout) -----------------------------
    # Many wideband chips reach above the VCO octave via an on-chip
    # output doubler (LMX2820, ADF437x, ADF5355, LMX2595) and below it
    # via a channel / output divider (ADF4351, ADF5610).  Without these
    # fields the factory used to set vco_carrier_hz = f_out, which
    # doubles N and mis-scales in-band PN for every doubled-output plan.
    output_mult_max:         PositiveInt = Field(
        default=1,
        description="max on-chip post-VCO multiplier (1 = none, 2 = doubler)",
    )
    channel_div_max:         PositiveInt = Field(
        default=1,
        description="max on-chip post-VCO channel/output divider "
                    "(1 = none; 64 / 256 typical)",
    )
    output_mult_floor_dbc_hz: float | None = Field(
        default=None,
        description="additive PN floor of the on-chip output multiplier "
                    "(dBc/Hz); None → pure +20·log10(M) with no extra floor",
    )
    # LMX2820-class: direct PFDIN pin for external-mixer offset PLLs that
    # bypass the N-divider (N_eff ≈ 1).  Not an on-die mixer — the mixer
    # is external; the chip exposes a PFD input in the feedback path.
    has_pfdin_offset_mix:    bool = Field(
        default=False,
        description="True if the chip has a PFDIN / offset-mix PFD input "
                    "that bypasses the N-divider for external-mixer loops",
    )
    # Fractional-N MASH parameters (used when arch is frac_* and N is
    # non-integer).  integer_n chips ignore these; None → default order 3.
    mash_order:              PositiveInt | None = Field(
        default=None,
        description="MASH ΣΔ order for fractional-N operation "
                    "(None → 3 for frac_* arch, unused for integer_n)",
    )
    mash_impl_loss_db:       float = Field(
        default=0.0,
        description="ΣΔ excess-noise multiplier in dB (0 = ideal MASH)",
    )

    @field_validator("fom_dbc_hz")
    @classmethod
    def _check_fom(cls, v: float) -> float:
        if v > -180.0 or v < -250.0:
            raise ValueError(
                f"fom_dbc_hz {v} outside plausible PLL FOM range (-250..-180)"
            )
        return v


class DdsSpec(ComponentSpec):
    """Direct-digital synthesizer (e.g. AD9914, AD9959)."""
    category:                Literal["dds"]

    f_clk_max_hz:            PositiveFloat
    accumulator_bits:        PositiveInt
    dac_bits:                PositiveInt
    output_power_dbm_typ:    float | None = None
    nyquist_safety_factor:   float = Field(
        default=0.40,
        description="practical f_out_max / f_clk ratio (DAC images limit "
                    "real-world tuning; 0.40 is typical for AD99xx series)",
    )
    sfdr:                    list[SfdrPoint] = Field(default_factory=list)
    output_jitter_fs_rms:    NonNegativeFloat | None = None

    def f_out_max_hz_practical(self) -> float:
        """Largest output frequency at which the part is usable
        (Nyquist limit times the manufacturer-recommended safety factor)."""
        return float(self.f_clk_max_hz * self.nyquist_safety_factor)


class MixerSpec(ComponentSpec):
    """Active or passive RF mixer (e.g. LTC5552, HMC1056)."""
    category:                Literal["mixer"]

    rf_min_hz:               PositiveFloat
    rf_max_hz:               PositiveFloat
    lo_min_hz:               PositiveFloat
    lo_max_hz:               PositiveFloat
    if_min_hz:               PositiveFloat
    if_max_hz:               PositiveFloat
    conversion_loss_db_typ:  float = Field(
        description="positive number for passive mixers (loss); negative "
                    "for active mixers (gain)",
    )
    iip3_dbm_typ:            float
    p1db_input_dbm_typ:      float
    nf_ssb_db_typ:           NonNegativeFloat | None = None
    lo_drive_dbm_typ:        float | None = None
    isolation:               list[IsolationPoint] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_band_orders(self) -> "MixerSpec":
        for lo, hi, label in (
            (self.rf_min_hz, self.rf_max_hz, "RF"),
            (self.lo_min_hz, self.lo_max_hz, "LO"),
            (self.if_min_hz, self.if_max_hz, "IF"),
        ):
            if hi <= lo:
                raise ValueError(
                    f"{self.part_number}: {label} band has zero / negative width"
                )
        return self


class AmplifierSpec(ComponentSpec):
    """LNA / driver / PA (e.g. HMC8410, ADL5566)."""
    category:                Literal["amplifier"]

    role:                    Literal["lna", "driver", "pa", "buffer", "general"]
    gain:                    list[GainPoint] = Field(
        default_factory=list,
        description="gain / NF / IIP3 / P1dB sampled across the band",
    )
    output_p1db_dbm_typ:     float | None = None
    output_psat_dbm_typ:     float | None = None
    s11_db_typ:              float | None = None
    s22_db_typ:              float | None = None
    stable:                  bool = True


class FilterSpec(ComponentSpec):
    """LPF / HPF / BPF / BSF — fixed-tuning ceramic / SAW / LC / cavity."""
    category:                Literal["filter"]

    filter_kind:             Literal["lpf", "hpf", "bpf", "bsf"]
    technology:              Literal["lc", "ceramic", "saw", "baw", "cavity",
                                     "waveguide", "microstrip", "stripline"]
    f_passband_low_hz:       PositiveFloat
    f_passband_high_hz:      PositiveFloat
    insertion_loss_db_typ:   NonNegativeFloat
    ripple_db_typ:           NonNegativeFloat = 0.0
    order_implied:           PositiveInt | None = None
    stopband_attenuation_db: NonNegativeFloat | None = None
    stopband_offset_hz:      PositiveFloat | None = None
    group_delay_ns_typ:      NonNegativeFloat | None = None

    @model_validator(mode="after")
    def _check_passband(self) -> "FilterSpec":
        if self.filter_kind in ("bpf", "bsf"):
            if self.f_passband_high_hz <= self.f_passband_low_hz:
                raise ValueError(
                    f"{self.part_number}: BPF/BSF needs high > low"
                )
        return self


class DividerSpec(ComponentSpec):
    """Standalone prescaler / static divider (e.g. HMC365, HMC494).

    Additive PN is referred to the **output**.  When only
    ``additive_pn_floor_dbc_hz`` is set the node is pure white floor
    (historical behaviour).  Optional ``additive_pn_flicker_dbc_hz`` +
    ``additive_pn_corner_hz`` enable the floor+1/f template; optional
    ``phase_noise`` stores digitised datasheet points for provenance /
    fitting.  On-chip PLL N-dividers do **not** use these fields --
    their noise is covered by the chip FOM.
    """
    category:                Literal["divider"]

    divide_ratios:           list[PositiveInt] = Field(
        description="legal divide ratios (e.g. [2, 4, 8] for a "
                    "static-fixed prescaler with mode pin)",
    )
    f_in_max_hz:             PositiveFloat
    additive_pn_floor_dbc_hz: float = Field(
        description="divider's noise floor *referred to the OUTPUT* (dBc/Hz)",
    )
    additive_pn_flicker_dbc_hz: float | None = Field(
        default=None,
        description="1/f amplitude (dBc/Hz); None → flicker disabled",
    )
    additive_pn_corner_hz:   PositiveFloat | None = Field(
        default=None,
        description="1/f bend frequency (Hz); None / absent → flicker off",
    )
    phase_noise:             list[PhaseNoisePoint] = Field(
        default_factory=list,
        description="optional digitised additive-PN curve (output-referred)",
    )
    input_power_dbm_min:     float | None = None
    input_power_dbm_max:     float | None = None

    @field_validator("divide_ratios")
    @classmethod
    def _check_ratios(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("divider must declare at least one divide ratio")
        if any(r < 2 for r in v):
            raise ValueError(f"divide ratios must be >= 2, got {v}")
        return sorted(set(v))


class MultiplierSpec(ComponentSpec):
    """Frequency multiplier / harmonic generator (e.g. HMC561 x2, HMC1105 x4)."""
    category:                Literal["multiplier"]

    multiplication_factor:   PositiveInt = Field(
        ge=2, le=32,
        description="integer multiplication ratio N (output at N * f_in)",
    )
    topology:                Literal["active", "passive", "harmonic_generator"] = (
        "active"
    )
    # harmonic_generator (SRD / NLTL comb) extras: a comb produces *many*
    # harmonics of f_in simultaneously; a band-pass filter selects the
    # wanted line.  ``multiplication_factor`` is then only the nominal /
    # minimum order -- the usable range is bounded by these two fields.
    harmonic_order_max:      PositiveInt | None = Field(
        default=None,
        description="highest usable harmonic order (comb generators only)",
    )
    f_out_max_hz:            PositiveFloat | None = Field(
        default=None,
        description="highest usable output frequency (comb generators only)",
    )
    additive_pn_floor_dbc_hz: float = Field(
        default=-150.0,
        description="multiplier additive PN floor referred to output (dBc/Hz)",
    )
    harmonic_suppression_db: NonNegativeFloat | None = Field(
        default=None,
        description="suppression of dominant unwanted harmonic below output",
    )
    conversion_gain_db_typ:  float | None = Field(
        default=None,
        description="conversion gain (+) or loss (-) from input to output",
    )
    input_power_dbm_min:     float | None = None
    input_power_dbm_max:     float | None = None
    output_power_dbm_typ:    float | None = None


class PhaseDetectorSpec(ComponentSpec):
    """Standalone phase-frequency detector + charge pump (e.g. HMC439)."""
    category:                Literal["phase_detector"]

    f_pfd_max_hz:            PositiveFloat
    cp_current_min_ua:       NonNegativeFloat
    cp_current_max_ua:       NonNegativeFloat
    cp_current_step_ua:      NonNegativeFloat | None = None
    fom_dbc_hz:              float | None = None
    flicker_dbc_hz:          float | None = None


class ReferenceSpec(ComponentSpec):
    """Fixed-frequency reference oscillator (XO / TCXO / OCXO).

    The part outputs one rated frequency (``f_out_hz``); the datasheet
    phase-noise table is the whole story for synthesis purposes -- the
    entire chain's correlated noise floor scales with it.
    """
    category:                Literal["reference"]

    f_out_hz:                PositiveFloat = Field(
        description="rated output frequency (fixed)",
    )
    output_power_dbm_typ:    float | None = None
    osc_type:                Literal["xo", "tcxo", "ocxo"] = "ocxo"
    allan_dev_1s:            PositiveFloat | None = Field(
        default=None,
        description="short-term stability (Allan deviation @ 1 s)",
    )
    phase_noise:             list[PhaseNoisePoint] = Field(
        default_factory=list,
        description="datasheet PN curve at f_out",
    )


# ----------------------------------------------------------------- discriminated union

AnyComponentSpec = Annotated[
    Union[
        VcoSpec,
        PllChipSpec,
        DdsSpec,
        MixerSpec,
        AmplifierSpec,
        FilterSpec,
        DividerSpec,
        MultiplierSpec,
        PhaseDetectorSpec,
        ReferenceSpec,
    ],
    Field(discriminator="category"),
]
"""The union type used by the loader to dispatch on the ``category`` field."""


def parse_component(data: dict[str, Any]) -> ComponentSpec:
    """Validate one raw datasheet dict against the discriminated union.

    The dict's ``category`` field selects the right subclass; all other
    fields are validated by Pydantic against that subclass.
    """
    from pydantic import TypeAdapter

    adapter: TypeAdapter[ComponentSpec] = TypeAdapter(AnyComponentSpec)
    return adapter.validate_python(data)
