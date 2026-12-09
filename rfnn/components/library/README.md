# Component Library (M14.1 + M14 coverage pack)

This directory is the **single source of truth** for every real RF part
RF-NN knows about. Each part is one YAML file under
`<category>/<part_number>.yaml` that validates against the Pydantic
schema in `rfnn/components/schema.py`.

Contributing one part is intentionally easy: copy the closest existing
file in your category, replace the values from the printed datasheet,
and run `pytest tests/test_components_library.py` -- the tests will
flag any field that's out of plausible range, mis-typed, or contradicts
its category's invariants.

## Categories

| Directory     | Schema class      | What lives here                         |
| ------------- | ----------------- | --------------------------------------- |
| `vco/`        | `VcoSpec`         | standalone VCOs (HMC1166, HMC1144, HMC733, Micro Lambda YIG MLXB/MLPW/MLTO, Crystek CVCO55) |
| `pll_chip/`   | `PllChipSpec`     | PLL ICs ± integrated VCO (LMX2820, ADF4351, ADF5610) |
| `dds/`        | `DdsSpec`         | direct-digital synthesizers (AD9914, AD9959) |
| `mixer/`      | `MixerSpec`       | active or passive RF mixers (LTC5552, HMC1113, HMC260A, HMC553, ZX05-*) |
| `amplifier/`  | `AmplifierSpec`   | LNA / driver / PA (HMC8410, HMC451LP3, MGA-87563) |
| `filter/`     | `FilterSpec`      | LPF / HPF / BPF / BSF (TFS5000A, LFCN-1000+, LFCN-3800+, BFCN-2435+) |
| `divider/`    | `DividerSpec`     | standalone prescalers (HMC365G8 /2, HMC494LP3 /8) |

### Frequency coverage at a glance

After the M14 coverage pack the library spans every common synth band.
Run ``python -c "from rfnn.components import load_library; print(len(load_library()))"``
for the live part count (currently **100+**).

## Mandatory fields (every entry)

* `part_number`, `manufacturer`, `description`, `category`
* `f_min_hz`, `f_max_hz` -- usable RF band
* `package` -- free-form outline name (``QFN-32 5x5 mm``, ``1.25 in cube``)
* `size` (optional) -- `{length_mm, width_mm, height_mm, source}` body
  outline. When omitted, ``ComponentSpec.resolved_size()`` infers L×W×H
  from ``package`` (``5x5 mm``, inch bricks, ``0805`` / ``SOT-89``, …).
* `provenance` -- `datasheet_url`, `datasheet_rev`, `captured_by`,
  `captured_at`. Optional `datasheet_file` points to the archived PDF under
  ``rfnn/components/datasheets/<category>/<part>.pdf``. **Do not skip
  provenance** -- a reviewer must be able to audit every number against the
  printed PDF.

## Archived datasheets (M14.4)

Original manufacturer PDFs live in ``rfnn/components/datasheets/`` (mirrors
this library layout). Populate or refresh:

```bash
python scripts/scrape_datasheets.py       # download + archive while scraping
python scripts/archive_datasheets.py      # backfill PDFs for existing YAMLs
```

Each YAML's ``provenance.datasheet_file`` is a path relative to
``rfnn/components/`` (e.g. ``datasheets/amplifier/GALI-6+.pdf``). The remote
URL remains in ``provenance.datasheet_url``.

## Per-category cheatsheet

### `vco/`
* `f_tune_min_hz` / `f_tune_max_hz` -- electrical tuning band
* `k_vco_hz_per_v_typ` -- VCO sensitivity
* `phase_noise[]` -- list of `{offset_hz, pn_dbc_hz, f_carrier_hz}`
  points read off the datasheet's PN curve (typically 1 kHz / 10 kHz /
  100 kHz / 1 MHz / 10 MHz).

### `pll_chip/`
* `arch` -- `integer_n` / `frac_n_mash` / `frac_n_delta_sigma`
* `f_pfd_max_hz`, `f_ref_max_hz` -- input limits
* `f_vco_min_hz` / `f_vco_max_hz`, `n_div_min/max` -- output limits
* `cp_current_min_ua` / `_max_ua` / `_step_ua` -- programmable charge pump
* `fom_dbc_hz` -- FOM (typical -227 to -240 for modern parts)
* `flicker_dbc_hz` -- 1/f corner amplitude
* `integrated_vco_pn[]` -- only for chips with on-chip VCO

### `dds/`
* `f_clk_max_hz` -- maximum DAC sample rate
* `nyquist_safety_factor` -- practical f_out_max / f_clk (default 0.40)
* `accumulator_bits`, `dac_bits`
* `sfdr[]` -- list of `{f_out_hz, sfdr_dbc, f_clk_hz}` points

### `mixer/`
* `rf_*`, `lo_*`, `if_*` bands
* `conversion_loss_db_typ` (positive for passive, negative for active)
* `iip3_dbm_typ`, `p1db_input_dbm_typ`, `nf_ssb_db_typ`, `lo_drive_dbm_typ`
* `isolation[]` -- `{f_hz, lo_to_rf_db, lo_to_if_db, rf_to_if_db}`

### `amplifier/`
* `role` -- `lna` / `driver` / `pa` / `buffer` / `general`
* `gain[]` -- list of `{f_hz, gain_db, nf_db, iip3_dbm, p1db_dbm}`
  sampled across the band

### `filter/`
* `filter_kind` -- `lpf` / `hpf` / `bpf` / `bsf`
* `technology` -- `lc` / `ceramic` / `saw` / `baw` / `cavity` / …
* `f_passband_low_hz` / `_high_hz`, `insertion_loss_db_typ`,
  `ripple_db_typ`
* optional: `stopband_attenuation_db` + `stopband_offset_hz`,
  `group_delay_ns_typ`

### `divider/`
* `divide_ratios` -- list of legal divide ratios (`>=2`)
* `f_in_max_hz`, `additive_pn_floor_dbc_hz`
* `input_power_dbm_min/max`

## Adding a part by hand

```bash
# 1. Find the right directory
$ ls rfnn/components/library/vco/
HMC1166.yaml

# 2. Copy & edit
$ cp rfnn/components/library/vco/HMC1166.yaml rfnn/components/library/vco/MyVCO.yaml
$ vim rfnn/components/library/vco/MyVCO.yaml

# 3. Validate
$ pytest tests/test_components_library.py -k MyVCO
```

The file's stem **must** equal `part_number`, and the directory
**must** equal `category` -- the loader rejects anything else.

## Adding a part by scraping (M14.4)

Run the bulk pull tool to install curated parts from
`rfnn/components/catalog/bulk_registry.py`:

```bash
python scripts/pull_components.py --list      # registry vs installed
python scripts/pull_components.py --dry-run   # validate only
python scripts/pull_components.py             # write new YAMLs
python scripts/scrape_datasheets.py           # PDF scrape -> staging
python scripts/archive_datasheets.py          # archive PDFs for library parts
```

Optional hand-staged YAMLs live under `rfnn/components/catalog/staging/`.
Scraped entries use `provenance.captured_by = "scraper:<version>"` and
`provenance.datasheet_file` when the PDF was archived. Reviewers can diff
scraped entries against manual gold-standard entries to validate the scraper
before bulk-import.

### Sicore Semiconductor (仕芯)

Import product-table pages from https://www.sicoresemi.com/News_List.php?tag=Product
(PLL / VCO / divider / mixer / multiplier / amp / filter / PFD):

```bash
python scripts/import_sicore_library.py              # fetch + write
python scripts/import_sicore_library.py --dry-run    # validate only
python scripts/import_sicore_library.py --force      # overwrite
```

Entries use `manufacturer: Sicore Semiconductor` and
`provenance.captured_by = scraper:sicore-web-table-0.1`. Numbers come from
the public HTML tables (not full PDF digitisation); VCO PN curves are
extrapolated from the single @100 kHz point, and some CP / N limits are
conservative defaults — replace with datasheet captures when available.

Archive datasheet PDFs (News_Show → `/ueditor/php/upload/file/*.pdf`):

```bash
python scripts/archive_cn_vendor_datasheets.py --vendor sicore
```

### HiGaAs (中科海高)

Import product list pages from http://www.higaas.com/product.aspx?t=<id>
(Gain Block / LNA / PA / mixer / IQ mixer / divider / VCO / multiplier / filter;
die + packaged variants where listed):

```bash
python scripts/import_higaas_library.py              # fetch + write
python scripts/import_higaas_library.py --dry-run    # validate only
python scripts/import_higaas_library.py --force      # overwrite
```

Entries use `manufacturer: HiGaAs` and
`provenance.captured_by = scraper:higaas-web-list-0.1`. Rows come from the
`add-pro-tab` HTML lists (with pagination); VCO PN is extrapolated from the
@100 kHz column. Prefer datasheet digitisation for critical PN / Kv / CP fields.

Archive datasheet PDFs (`linkA` → `Uploadfiles/Files/*.pdf`; die parts may
fall back to packaged-sibling PDFs when the die listing has no public file):

```bash
python scripts/archive_cn_vendor_datasheets.py --vendor higaas
python scripts/archive_cn_vendor_datasheets.py           # both vendors
```

### Bonray (博瑞集信)

Import wpDataTables product catalogs from https://www.bonray.com.cn/product_list
(and bare-die counterparts): integrated VCO-PLL, VCO, divider, mixer, LNA /
gain-block / driver / low-PN / PA, filters:

```bash
python scripts/import_bonray_library.py              # fetch + write
python scripts/import_bonray_library.py --dry-run
python scripts/import_bonray_library.py --force
```

Entries use `manufacturer: Bonray` and
`provenance.captured_by = scraper:bonray-wdt-0.1`. Full tables are pulled via
authenticated-session `get_wdtable` AJAX after visiting each category page.

Datasheet PDFs: ``www.bonray.com.cn`` is often unreachable from overseas /
proxied egress (HTTP 428). Archive from the public English mirror
``https://www.bonray.net`` instead (product tables + WordPress media
library direct ``/wp-content/uploads/.../*.pdf`` links, no login):

```bash
python scripts/archive_bonray_datasheets.py
python scripts/archive_bonray_datasheets.py --only BR9177FL,BR9069FLJ
python scripts/archive_bonray_datasheets.py --from-cache   # reuse PN→PDF map
```

Bare-die / alternate-package SKUs may reuse a packaged-sibling PDF when the
mirror has no distinct file. Some catalog rows (filters, a few PLLs) still
lack a public PDF on ``bonray.net``.

The bundled library currently holds **1000+ parts** (seed + coverage + bulk
+ scrape + Sicore + HiGaAs + Bonray + high-Q / offset pack).

High-Q / offset pack (manual, 2026-09): Micro Lambda YIG VCOs
(``MLXB-0618/0818``, ``MLPW-0812/1014/1418/1822``, ``MLTO-50409``),
``HMC732`` / ``HMC733`` wideband MMIC VCOs, ``HMC260A`` / ``HMC553``
DC-IF Ku mixers, Wenzel ``501-27521-11`` 10 MHz ULN OCXO,
Crystek ``CCHD-957-100``, and ``ADF41513`` (external-VCO PLL to lock
the YIGs). Gold parts carry an
explicit ``size`` block; the rest of the library gets L×W×H from the
``package`` string at load time.
