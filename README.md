# Datasheet-constrained RF frequency-synthesis search

https://github.com/yuanwangyang-bit/rfnn-catalog-audit

Public snapshot of the part library, the catalog-audit script, and the
LMX2820 board measurements. Manufacturer PDF datasheets are not included.
Each YAML entry keeps the datasheet URL it was transcribed from.

## Library

`rfnn/components/library/` contains **1081** YAML parts:

| category | parts |
|---|---:|
| amplifier | 519 |
| mixer | 149 |
| filter | 129 |
| vco | 107 |
| divider | 70 |
| pll_chip | 45 |
| multiplier | 37 |
| phase_detector | 15 |
| dds | 6 |
| reference | 4 |

Six entries were removed after the datasheets were checked. HMC985 is a
10–40 GHz absorptive attenuator, HMC986 is a 0.1–50 GHz SPDT switch, and
HMC987 is a DC–8 GHz fanout buffer. LMX1204, LMX1205, and LMX1214 are
clock buffers, not reference PLLs. They are not in `pll_chip` or `vco`.

A one-node PLL is offered only when `has_internal_vco` is true.
External-VCO chips stay in the library and are not candidates: ADF4106,
ADF41513, and the SIPL219 and SIPL365 families. LMX8410L is a mixer with
an integrated LO, so it is not offered as a synthesizer output.

Two VCO envelopes were corrected against the datasheets. LMX2592's core
is 3.55–7.1 GHz; 7.1–9.8 GHz is the output doubler (SNAS646G). LMX2581's
output and VCO both stop at 3.76 GHz (SNAS601G). An earlier scrape had
listed both cores near 9.8 GHz. LMX2581's phase-noise rows are still that
scrape's 6 GHz template.

**738** of these entries have no numeric `price_usd`. That field is left
empty on purpose. Do not fill it with a guessed distributor price.

`bom_price_incomplete` is true when a node carries `_part_number` but
`_price_usd` is not a number, or when it carries `_feedback_divider`
without a numeric `_feedback_divider_price_usd`. The dollar column is
still only the sum of the prices that exist. A row marked incomplete is
not a complete bill of materials.

## Audit

From this directory:

```powershell
python scripts/run_mwtl_catalog_audit.py --out benchmark_mwcl/catalog_audit --steps 120
```

`--cases C1,C2,Ku10,Ku14` and `--seeds 42,43,44,45,46` select a subset.
The default searches a 2.4 GHz case (seeds 42–46), a templated 15 GHz
ranking (seed 42, one step), and 10 GHz and 14 GHz cases (seeds 42–46).
One hundred twenty steps takes on the order of an hour. The reference is
the single 100 MHz source named in the spec.

## LMX2820 measurements

Carrier phase noise of the custom LMX2820 board, 100 MHz reference.
Columns are `offset_hz,pn_dbc_hz`.

| file | carrier | grid |
|---|---|---|
| `data/lmx2820/lmx2820_evb_pn_14ghz_100mhz.csv` | 14 GHz | 1 kHz, 10 kHz, 100 kHz, 1 MHz, 10 MHz |
| `data/lmx2820/lmx2820_evb_pn_10ghz_100mhz.csv` | 10 GHz | same five offsets |
| `data/lmx2820/lmx2820_evb_pn_14ghz_100mhz_holdout.csv` | 14 GHz | 3 kHz, 30 kHz, 300 kHz |
| `data/lmx2820/lmx2820_evb_pn_10ghz_100mhz_holdout.csv` | 10 GHz | 3 kHz, 30 kHz, 300 kHz |

The 10 MHz points are −135.86 dBc/Hz at 14 GHz and −142.07 dBc/Hz at 10 GHz.
