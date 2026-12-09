"""Resolve manufacturer datasheet PDF URLs (multiple fallbacks per vendor)."""

from __future__ import annotations

import re
from urllib.parse import quote


def minicircuits_urls(part_number: str) -> list[str]:
    """Mini-Circuits serves PDFs from ``/pdfs/`` *and* ``/WebStore/dashboardPdf``."""
    enc = quote(part_number, safe="")
    dashboard = f"https://www.minicircuits.com/WebStore/dashboardPdf?model={enc}"
    return [
        dashboard,
        f"https://www.minicircuits.com/pdfs/{part_number}.pdf",
        f"https://www.minicircuits.com/pdfs/{enc}.pdf",
    ]


def analog_urls(part_number: str) -> list[str]:
    base = "https://www.analog.com/media/en/technical-documentation/data-sheets"
    pn = part_number.strip()
    variants = {pn, pn.upper(), pn.lower()}
    m = re.match(r"^(LT|LTC)(\d+)", pn, re.I)
    if m:
        digits = m.group(2)
        variants.add(f"{digits}f")
        variants.add(f"{digits}fa")
        variants.add(f"{digits}fb")
    return [f"{base}/{v}.pdf" for v in sorted(variants)]


def ti_urls(part_number: str) -> list[str]:
    pn = part_number.strip().lower()
    return [
        f"https://www.ti.com/lit/ds/symlink/{pn}.pdf",
        f"https://www.ti.com/lit/pdf/{pn}",
    ]


def qorvo_urls(part_number: str) -> list[str]:
    """Qorvo PDFs use opaque ``/products/d/<doc_id>`` URLs; product page is fallback."""
    pn = part_number.strip().upper()
    return [
        f"https://www.qorvo.com/products/p/{pn}",
        f"https://www.qorvo.com/resources/d/{pn}",
    ]


def resolve_pdf_urls(manufacturer: str, part_number: str, *, primary: str | None = None) -> list[str]:
    """Return de-duplicated candidate PDF URLs, most likely first."""
    mfr = manufacturer.strip().lower()
    out: list[str] = []
    if primary:
        out.append(primary)
    if "mini-circuits" in mfr or part_number.endswith("+"):
        out.extend(minicircuits_urls(part_number))
    elif "broadcom" in mfr or "avago" in mfr:
        if primary:
            out.append(primary)
        else:
            slug = part_number.strip().upper()
            out.append(f"https://docs.broadcom.com/doc/{slug}-DS")
    elif "macom" in mfr:
        if primary:
            out.append(primary)
        else:
            out.append(f"https://www.macom.com/products/detail/{part_number}")
    elif "crystek" in mfr:
        if primary:
            out.append(primary)
        pn = part_number.strip()
        out.append(f"https://www.crystek.com/Specification/{pn}")
    elif "analog" in mfr or mfr in ("adi", "linear technology"):
        out.extend(analog_urls(part_number))
    elif "texas instruments" in mfr or mfr == "ti":
        out.extend(ti_urls(part_number))
    elif "qorvo" in mfr:
        out.extend(qorvo_urls(part_number))
    elif "macom" in mfr:
        if primary:
            out.append(primary)
        else:
            out.append(f"https://cdn.macom.com/datasheets/{part_number.strip()}.pdf")
    else:
        out.extend(minicircuits_urls(part_number))
        out.extend(analog_urls(part_number))
        out.extend(ti_urls(part_number))

    seen: set[str] = set()
    deduped: list[str] = []
    for url in out:
        if url not in seen:
            seen.add(url)
            deduped.append(url)
    return deduped
