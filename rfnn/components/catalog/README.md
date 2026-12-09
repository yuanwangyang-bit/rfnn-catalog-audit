# M14.4 Component Catalog (bulk pull staging)

This directory holds **machine-readable catalog data** that feeds the
bundled component library.  It is not loaded at runtime directly —
``scripts/pull_components.py`` validates entries and writes them into
``rfnn/components/library/``.

## Layout

| Path | Purpose |
| ---- | ------- |
| `bulk_registry.py` | Curated list of ~30+ common RF parts (PLL, mixer, VCO, …) |
| `staging/<category>/*.yaml` | Optional hand-staged YAML awaiting pull |

## Quick start

```bash
pip install 'rfnn[catalog]'   # pypdf + httpx for PDF scraping

# 1) Scrape datasheet PDFs listed in pdf_manifest.yaml -> staging/
python scripts/scrape_datasheets.py

# 2) Install staging + bulk registry into library/
python scripts/pull_components.py

# List registry vs installed library
python scripts/pull_components.py --list
```

## Adding more parts

1. **Bulk registry (preferred for many parts)** — append a dict to
   ``BULK_PARTS`` in ``bulk_registry.py`` (copy the closest category
   block, fill values from the printed datasheet, run ``--dry-run``).

2. **Staging YAML (preferred for one-offs)** — drop a validated YAML
   under ``staging/<category>/<part_number>.yaml``, then run pull.

3. **Future: vendor scraper** — M14.4 will add automated PDF / parametric
   pulls; scraped entries use ``provenance.captured_by = scraper:<ver>``.

Every entry must cite ``provenance.datasheet_url`` so a reviewer can
audit numbers against the manufacturer PDF.

## Current scale

After the first bulk pull the bundled library holds **50+ parts** across
all seven categories (PLL, mixer, VCO, DDS, amplifier, filter, divider).

To grow further: extend ``bulk_registry.py`` or add staging YAMLs, then
re-run pull.  Target for a useful Auto-Design pool is **100–200 parts**
with good band coverage (sub-GHz through Ka).  The bundled library is
already at **100+** after the first market scrape pass.

### Scaling to more vendor parts

Mini-Circuits datasheets live at **two** URL patterns — the scraper tries both:

* ``https://www.minicircuits.com/pdfs/{part}.pdf``
* ``https://www.minicircuits.com/WebStore/dashboardPdf?model={part}``

Many earlier "404" failures were **wrong SKU names** (e.g. ``GALI-12+`` does not
exist) or **missing the dashboardPdf fallback**, not missing datasheets.

1. Add **real** part numbers to ``scripts/generate_market_manifest.py``.
2. ``python scripts/generate_market_manifest.py``
3. ``python scripts/scrape_datasheets.py`` → ``python scripts/pull_components.py --staging-only``
4. Spot-check ``staging/`` before pull.
