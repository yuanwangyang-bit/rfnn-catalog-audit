"""M14.4: extract component specs from manufacturer datasheet PDFs.

What PDF text extraction reliably yields
----------------------------------------
* **Frequency bands** -- ``DC to 7 GHz``, ``3400 to 15000 MHz``, etc.
* **Mini-Circuits tables** -- gain / NF / IIP3 / P1dB (amplifiers),
  insertion loss / passband (filters), conversion loss / isolation (mixers).
* **PLL electrical specs** -- FOM, PFD max, sometimes VCO band (ADI/TI).

What still needs manual review or curve OCR
-------------------------------------------
* Phase-noise curves (VCO / PLL integrated VCO) -- we synthesise a
  conservative 5-point template from FOM or typical offsets when absent.
* SFDR vs f_out (DDS) -- template unless the PDF text lists spur tables.
* Exact charge-pump ranges -- manifest ``overrides`` fill gaps.

The scraper writes validated YAML into ``catalog/staging/``; run
``python scripts/pull_components.py`` afterwards to install.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import yaml

from rfnn.components.catalog.url_resolver import resolve_pdf_urls
from rfnn.components.schema import parse_component

SCRAPER_VERSION = "m14.4-pdf-0.2"
CATALOG_ROOT = Path(__file__).resolve().parent
STAGING_ROOT = CATALOG_ROOT / "staging"
CACHE_ROOT = CATALOG_ROOT / ".pdf_cache"
MANIFEST_PATH = CATALOG_ROOT / "pdf_manifest.yaml"

_PN_TEMPLATE = (
    (1.0e3,  -78.0),
    (10.0e3, -100.0),
    (100.0e3, -110.0),
    (1.0e6,  -130.0),
    (10.0e6, -150.0),
)


class PdfScraperError(RuntimeError):
    pass


def _require_pypdf():
    try:
        from pypdf import PdfReader  # noqa: F401
    except ImportError as exc:
        raise PdfScraperError(
            "pypdf is required for PDF scraping. Install with: "
            "pip install 'rfnn[catalog]'  or  pip install pypdf httpx"
        ) from exc


def _require_httpx():
    try:
        import httpx  # noqa: F401
    except ImportError as exc:
        raise PdfScraperError(
            "httpx is required for PDF download. Install with: "
            "pip install httpx"
        ) from exc


def _to_hz(value: float, unit: str) -> float:
    u = unit.strip().lower()
    if u == "ghz":
        return float(value) * 1e9
    if u == "mhz":
        return float(value) * 1e6
    if u == "khz":
        return float(value) * 1e3
    return float(value)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def extract_pdf_text(data: bytes, *, max_pages: int | None = 8) -> str:
    _require_pypdf()
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = reader.pages if max_pages is None else reader.pages[:max_pages]
    return "\n".join(page.extract_text() or "" for page in pages)


_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,application/octet-stream,*/*",
    "Accept-Language": "en-US,en;q=0.9",
}


def resolve_http_proxy(explicit: str | None = None, *, use_system: bool = False) -> str | None:
    """Pick an HTTP(S) proxy: explicit flag, env vars, or Windows IE settings."""
    import os

    if explicit:
        return explicit
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    if not use_system:
        return None
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
        ) as key:
            enable, _ = winreg.QueryValueEx(key, "ProxyEnable")
            server, _ = winreg.QueryValueEx(key, "ProxyServer")
        if int(enable) and server:
            if "://" in server:
                return server
            return f"http://{server}"
    except OSError:
        pass
    return None


def _request_headers(url: str) -> dict[str, str]:
    headers = dict(_HTTP_HEADERS)
    host = urlparse(url).netloc.lower()
    if "analog.com" in host:
        stem = Path(urlparse(url).path).stem.lower()
        headers["Referer"] = f"https://www.analog.com/en/products/{stem}.html"
    return headers


def _is_clash_fake_ip(ip: str) -> bool:
    """Clash fake-ip pool (198.18.0.0/15) — browser OK, raw sockets often hang."""
    parts = ip.split(".")
    if len(parts) != 4:
        return False
    try:
        a, b = int(parts[0]), int(parts[1])
    except ValueError:
        return False
    return a == 198 and 18 <= b <= 19


def _hostname_resolves_to_fake_ip(hostname: str) -> bool:
    import socket

    try:
        return _is_clash_fake_ip(socket.gethostbyname(hostname))
    except OSError:
        return False


def _resolve_hostname_via_doh(hostname: str, *, timeout: float = 15.0) -> str | None:
    """Bypass local fake-ip DNS using Google DNS-over-HTTPS."""
    _require_httpx()
    import httpx

    try:
        resp = httpx.get(
            "https://dns.google/resolve",
            params={"name": hostname, "type": "A"},
            headers={"Accept": "application/dns-json"},
            timeout=timeout,
        )
        resp.raise_for_status()
        for answer in resp.json().get("Answer", []):
            if answer.get("type") == 1:
                ip = str(answer.get("data", ""))
                if ip and not _is_clash_fake_ip(ip):
                    return ip
    except Exception:
        return None
    return None


@contextlib.contextmanager
def _force_dns(hostname: str, ip: str):
    """Make ``hostname`` resolve to ``ip`` for the duration (TLS SNI unchanged)."""
    import socket

    orig = socket.getaddrinfo

    def patched(host: str, port, *args, **kwargs):
        if host == hostname:
            return orig(ip, port, *args, **kwargs)
        return orig(host, port, *args, **kwargs)

    socket.getaddrinfo = patched  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.getaddrinfo = orig  # type: ignore[assignment]


def _is_pdf_payload(data: bytes) -> bool:
    return len(data) > 8_000 and data[:4] == b"%PDF"


def _fetch_pdf_bytes(
    url: str,
    *,
    timeout: float,
    headers: dict[str, str],
    proxy_url: str | None,
) -> bytes:
    """GET ``url``; bypass Clash fake-ip DNS when detected."""
    _require_httpx()
    import httpx

    parsed = urlparse(url)
    hostname = parsed.hostname or ""

    def _get() -> bytes:
        with httpx.Client(
            follow_redirects=True,
            timeout=timeout,
            headers=headers,
            proxy=proxy_url,
            trust_env=True,
        ) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.content

    if hostname and _hostname_resolves_to_fake_ip(hostname):
        real_ip = _resolve_hostname_via_doh(hostname, timeout=min(timeout, 15.0))
        if real_ip:
            with _force_dns(hostname, real_ip):
                return _get()
    return _get()


def download_pdf(
    url: str,
    *,
    cache_dir: Path = CACHE_ROOT,
    timeout: float = 90.0,
    max_retries: int = 3,
    proxy: str | None = None,
) -> bytes:
    _require_httpx()
    import httpx

    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.encode()).hexdigest()[:16]
    host = urlparse(url).netloc.replace(".", "_")
    cached = cache_dir / f"{host}_{key}.pdf"
    if cached.exists():
        return cached.read_bytes()

    proxy_url = resolve_http_proxy(proxy)
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            data = _fetch_pdf_bytes(
                url, timeout=timeout, headers=_request_headers(url), proxy_url=proxy_url,
            )
            if not _is_pdf_payload(data):
                raise PdfScraperError(f"{url}: response is not a PDF ({len(data)} bytes)")
            cached.write_bytes(data)
            return data
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (attempt + 1))
    hint = ""
    if "analog.com" in url and _hostname_resolves_to_fake_ip(urlparse(url).hostname or ""):
        hint = (
            " (Clash fake-ip detected: browser works but Python may not; "
            "save PDFs in browser and run scripts/import_datasheet_pdfs.py)"
        )
    elif proxy_url is None and "analog.com" in url:
        hint = " (site reachable in browser only — check DNS / VPN routing)"
    raise PdfScraperError(f"failed to download {url}: {last_err}{hint}") from last_err


def cached_pdf_for_urls(urls: Iterable[str], *, cache_dir: Path = CACHE_ROOT) -> tuple[bytes, str] | None:
    """Return cached PDF bytes if any candidate URL was downloaded before."""
    for url in urls:
        key = hashlib.sha256(url.encode()).hexdigest()[:16]
        host = urlparse(url).netloc.replace(".", "_")
        cached = cache_dir / f"{host}_{key}.pdf"
        if not cached.exists():
            continue
        data = cached.read_bytes()
        if _is_pdf_payload(data):
            return data, url
    return None


def fetch_part_pdf(
    entry: dict[str, Any],
    *,
    timeout: float = 90.0,
    max_retries: int = 3,
    proxy: str | None = None,
) -> tuple[bytes, str]:
    """Try every known URL pattern for this part until a PDF downloads."""
    from rfnn.components.catalog.url_resolver import resolve_pdf_urls

    part = str(entry["part_number"])
    mfr = str(entry.get("manufacturer", ""))
    primary = entry.get("datasheet_url")
    urls = resolve_pdf_urls(mfr, part, primary=str(primary) if primary else None)
    hit = cached_pdf_for_urls(urls)
    if hit is not None:
        return hit

    errors: list[str] = []
    for url in urls:
        try:
            return (
                download_pdf(url, timeout=timeout, max_retries=max_retries, proxy=proxy),
                url,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url}: {exc}")
    raise PdfScraperError(
        f"no PDF for {part} ({mfr}); tried {len(errors)} URLs"
    )


def extract_frequency_band(text: str) -> tuple[float, float] | None:
    """Best-effort RF band from datasheet body text."""
    normalized = re.sub(r"\s+", " ", text)

    m = re.search(
        r"(?:DC|DC\d*)\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*(MHz|GHz)\b",
        normalized,
        re.I,
    )
    if m:
        return 1.0e6, _to_hz(float(m.group(1)), m.group(2))

    m = re.search(
        r"(\d+(?:\.\d+)?)\s*(MHz|GHz)\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*(MHz|GHz)",
        normalized,
        re.I,
    )
    if m:
        return _to_hz(float(m.group(1)), m.group(2)), _to_hz(float(m.group(3)), m.group(4))

    m = re.search(
        r"Frequency Range[^.]{0,80}?(\d+(?:\.\d+)?)\s*(MHz|GHz)\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*(MHz|GHz)",
        normalized,
        re.I,
    )
    if m:
        return _to_hz(float(m.group(1)), m.group(2)), _to_hz(float(m.group(3)), m.group(4))

    return None


def _pn_curve(fc: float) -> list[dict[str, float]]:
    return [
        {"offset_hz": off, "pn_dbc_hz": pn, "f_carrier_hz": fc}
        for off, pn in _PN_TEMPLATE
    ]


def _prov(url: str, rev: str = "auto", notes: str = "") -> dict[str, str]:
    return {
        "datasheet_url": url,
        "datasheet_rev": rev,
        "captured_by": f"scraper:{SCRAPER_VERSION}",
        "captured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": notes.strip(),
    }


def _parse_part_number_filter(part_number: str) -> dict[str, float] | None:
    """Mini-Circuits LFCN-/BFCN-/VLF- part numbers encode centre/cutoff."""
    m = re.match(r"^(LFCN|BFCN|VLF)-(\d+(?:\.\d+)?)\+", part_number, re.I)
    if not m:
        return None
    kind_map = {"LFCN": "lpf", "BFCN": "bpf", "VLF": "hpf"}
    f_hz = float(m.group(2)) * 1e6
    kind = kind_map[m.group(1).upper()]
    if kind == "lpf":
        return {
            "filter_kind": kind,
            "f_passband_low_hz": 10.0e6,
            "f_passband_high_hz": f_hz,
            "f_min_hz": 10.0e6,
            "f_max_hz": f_hz * 1.2,
        }
    if kind == "hpf":
        return {
            "filter_kind": kind,
            "f_passband_low_hz": f_hz,
            "f_passband_high_hz": f_hz * 2.5,
            "f_min_hz": f_hz * 0.8,
            "f_max_hz": f_hz * 2.5,
        }
    # BPF: ±10 % passband around centre
    return {
        "filter_kind": kind,
        "f_passband_low_hz": f_hz * 0.9,
        "f_passband_high_hz": f_hz * 1.1,
        "f_min_hz": f_hz * 0.7,
        "f_max_hz": f_hz * 1.3,
    }


def _build_minicircuits_amplifier(text: str, entry: dict[str, Any]) -> dict[str, Any]:
    part = str(entry["part_number"])
    url = str(entry["datasheet_url"])
    band = extract_frequency_band(text) or (1.0e6, 6.0e9)
    f_min, f_max = band

    nf = None
    m = re.search(r"Noise Figure\s+\d+\s+([\d.]+)\s*dB", text, re.I)
    if m:
        nf = float(m.group(1))

    iip3 = None
    m = re.search(r"Output IP3\s+\d+\s+\+?([\d.]+)\s*dBm", text, re.I)
    if m:
        iip3 = float(m.group(1))

    p1db = None
    m = re.search(
        r"Output Power @ 1 dB Compression\s+\d+\s+\+?[\d.]+\s+\+?([\d.]+)\s*dBm",
        text,
        re.I,
    )
    if m:
        p1db = float(m.group(1))

    gain_points: list[dict[str, float]] = []
    for gm in re.finditer(r"^(\d+(?:\.\d+)?)\s+([\d.]+)\s*$", text, re.M):
        freq_ghz = float(gm.group(1))
        if freq_ghz > f_max / 1e9 * 1.5:
            continue
        if freq_ghz < f_min / 1e9 * 0.5 and freq_ghz > 0.5:
            continue
        gain_db = float(gm.group(2))
        if gain_db > 40:
            continue
        gain_points.append({
            "f_hz": freq_ghz * 1e9 if freq_ghz < 1000 else freq_ghz * 1e6,
            "gain_db": gain_db,
            "nf_db": nf,
            "iip3_dbm": iip3,
            "p1db_dbm": p1db,
        })

    if not gain_points:
        mid = (f_min + f_max) / 2.0
        gain_points = [{
            "f_hz": mid,
            "gain_db": 15.0,
            "nf_db": nf or 3.0,
            "iip3_dbm": iip3 or 25.0,
            "p1db_dbm": p1db or 12.0,
        }]

    return {
        "part_number": part,
        "manufacturer": entry.get("manufacturer", "Mini-Circuits"),
        "description": entry.get("description", f"Mini-Circuits amplifier {part}"),
        "category": "amplifier",
        "role": entry.get("role", "general"),
        "f_min_hz": f_min,
        "f_max_hz": f_max,
        "gain": gain_points[:6],
        "output_p1db_dbm_typ": p1db,
        "stable": True,
        "package": entry.get("package", "SOT-89"),
        "supplies": entry.get("supplies", [{"rail": "VCC", "voltage_v": 5.0, "current_typ_ma": 60.0}]),
        "temperature": entry.get("temperature", {"t_min_c": -40.0, "t_max_c": 85.0}),
        "price_usd": entry.get("price_usd", 3.0),
        "provenance": _prov(url, notes=entry.get("notes", "Band/gain/NF scraped from PDF text tables.")),
    }


def _build_minicircuits_filter(text: str, entry: dict[str, Any]) -> dict[str, Any]:
    part = str(entry["part_number"])
    url = str(entry["datasheet_url"])
    hint = _parse_part_number_filter(part) or {
        "filter_kind": "lpf",
        "f_passband_low_hz": 10.0e6,
        "f_passband_high_hz": 1.0e9,
        "f_min_hz": 10.0e6,
        "f_max_hz": 1.2e9,
    }

    il = 1.5
    m = re.search(r"Insertion Loss[^0-9]*[\d\-–—]+\s*[\d\-–—]+\s*([\d.]+)\s*dB", text, re.I)
    if m:
        il = float(m.group(1))

    return {
        "part_number": part,
        "manufacturer": entry.get("manufacturer", "Mini-Circuits"),
        "description": entry.get("description", f"Mini-Circuits filter {part}"),
        "category": "filter",
        "filter_kind": hint["filter_kind"],
        "technology": entry.get("technology", "lc"),
        "f_min_hz": hint["f_min_hz"],
        "f_max_hz": hint["f_max_hz"],
        "f_passband_low_hz": hint["f_passband_low_hz"],
        "f_passband_high_hz": hint["f_passband_high_hz"],
        "insertion_loss_db_typ": il,
        "ripple_db_typ": 1.0,
        "order_implied": entry.get("order_implied", 5),
        "stopband_attenuation_db": 30.0,
        "stopband_offset_hz": hint["f_passband_high_hz"] * 1.5,
        "package": entry.get("package", "0805 SMD"),
        "supplies": [],
        "temperature": {"t_min_c": -55.0, "t_max_c": 100.0},
        "price_usd": entry.get("price_usd", 2.0),
        "provenance": _prov(url, notes="Passband from part number + IL from PDF table."),
    }


def _build_minicircuits_mixer(text: str, entry: dict[str, Any]) -> dict[str, Any]:
    part = str(entry["part_number"])
    url = str(entry["datasheet_url"])

    lo_band = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*(MHz|GHz)[^\n]{0,40}(?:LO|Level)",
        text,
        re.I,
    )
    rf_band = re.search(r"RF[^\n]{0,20}(?:DC|[\d.]+)\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*(MHz|GHz)", text, re.I)

    if lo_band:
        lo_min = _to_hz(float(lo_band.group(1)), lo_band.group(3))
        lo_max = _to_hz(float(lo_band.group(2)), lo_band.group(3))
    else:
        lo_min, lo_max = 3.0e9, 15.0e9

    if rf_band:
        rf_max = _to_hz(float(rf_band.group(1)), rf_band.group(2))
        rf_min = 10.0e6
    else:
        rf_min, rf_max = lo_min, lo_max

    cl = 7.0
    m = re.search(r"Conversion Loss[^\d]*(\d+(?:\.\d+)?)\s*[\d.]+\s*([\d.]+)", text, re.I)
    if m:
        cl = float(m.group(2))

    iip3 = 10.0
    m = re.search(r"IP3[^\d]*(\d+(?:\.\d+)?)", text, re.I)
    if m:
        iip3 = float(m.group(1))

    f_mid = (lo_min + lo_max) / 2.0
    return {
        "part_number": part,
        "manufacturer": entry.get("manufacturer", "Mini-Circuits"),
        "description": entry.get("description", f"Mini-Circuits mixer {part}"),
        "category": "mixer",
        "f_min_hz": min(rf_min, lo_min),
        "f_max_hz": max(rf_max, lo_max),
        "rf_min_hz": rf_min,
        "rf_max_hz": rf_max,
        "lo_min_hz": lo_min,
        "lo_max_hz": lo_max,
        "if_min_hz": 0.01e9,
        "if_max_hz": min(4.0e9, rf_max),
        "conversion_loss_db_typ": cl,
        "iip3_dbm_typ": iip3,
        "p1db_input_dbm_typ": iip3 - 10.0,
        "nf_ssb_db_typ": cl,
        "lo_drive_dbm_typ": 7.0,
        "isolation": [
            {"f_hz": f_mid, "lo_to_rf_db": 30.0, "lo_to_if_db": 25.0, "rf_to_if_db": 22.0},
        ],
        "package": entry.get("package", "coaxial module"),
        "supplies": [],
        "temperature": {"t_min_c": -40.0, "t_max_c": 85.0},
        "price_usd": entry.get("price_usd", 45.0),
        "provenance": _prov(url, notes="LO/RF bands and conversion loss scraped from PDF."),
    }


def _build_minicircuits_vco(text: str, entry: dict[str, Any]) -> dict[str, Any]:
    part = str(entry["part_number"])
    url = str(entry["datasheet_url"])
    band = extract_frequency_band(text) or (1.0e9, 2.0e9)
    f_min, f_max = band
    fc = (f_min + f_max) / 2.0

    return {
        "part_number": part,
        "manufacturer": entry.get("manufacturer", "Mini-Circuits"),
        "description": entry.get("description", f"Mini-Circuits VCO {part}"),
        "category": "vco",
        "f_min_hz": f_min,
        "f_max_hz": f_max,
        "f_tune_min_hz": f_min,
        "f_tune_max_hz": f_max,
        "k_vco_hz_per_v_typ": entry.get("k_vco_hz_per_v_typ", 100.0e6),
        "output_power_dbm_typ": entry.get("output_power_dbm_typ", 5.0),
        "phase_noise": _pn_curve(fc),
        "package": entry.get("package", "SMA connectorized"),
        "supplies": [{"rail": "VCC", "voltage_v": 5.0, "current_typ_ma": 80.0}],
        "temperature": {"t_min_c": -40.0, "t_max_c": 85.0},
        "price_usd": entry.get("price_usd", 90.0),
        "provenance": _prov(
            url,
            notes="Tuning band from PDF; PN curve is a conservative template -- review against plot.",
        ),
    }


def _build_generic_with_band(text: str, entry: dict[str, Any]) -> dict[str, Any]:
    """Fallback: frequency envelope + manifest overrides must supply the rest."""
    category = str(entry["category"])
    url = str(entry["datasheet_url"])
    part = str(entry["part_number"])
    band = extract_frequency_band(text) or (entry.get("f_min_hz", 1e6), entry.get("f_max_hz", 6e9))
    f_min, f_max = band

    base: dict[str, Any] = {
        "part_number": part,
        "manufacturer": entry.get("manufacturer", "Unknown"),
        "description": entry.get("description", part),
        "category": category,
        "f_min_hz": f_min,
        "f_max_hz": f_max,
        "provenance": _prov(url, notes="Partial PDF scrape; merged with manifest overrides."),
    }
    return base


_BUILDERS = {
    ("amplifier", "minicircuits.com"): _build_minicircuits_amplifier,
    ("filter", "minicircuits.com"): _build_minicircuits_filter,
    ("mixer", "minicircuits.com"): _build_minicircuits_mixer,
    ("vco", "minicircuits.com"): _build_minicircuits_vco,
}


def scrape_entry(
    entry: dict[str, Any],
    *,
    pdf_bytes: bytes | None = None,
    text: str | None = None,
    archive: bool = True,
) -> dict[str, Any]:
    """Scrape one manifest entry into a library-ready dict."""
    from rfnn.components.datasheet_archive import archive_pdf

    url = str(entry.get("datasheet_url", ""))
    category = str(entry["category"])
    part = str(entry["part_number"])
    pdf_data: bytes | None = None
    resolved_url = url

    if pdf_bytes is not None:
        pdf_data = pdf_bytes
    if text is not None:
        body = text
    elif pdf_data is not None:
        body = extract_pdf_text(pdf_data)
    else:
        pdf_data, resolved_url = fetch_part_pdf(entry)
        body = extract_pdf_text(pdf_data)

    host = urlparse(resolved_url or url).netloc.lower()
    builder_key = next((k for k in _BUILDERS if k[0] == category and k[1] in host), None)

    if builder_key is not None:
        raw = _BUILDERS[builder_key](body, entry)
    else:
        raw = _build_generic_with_band(body, entry)

    overrides = entry.get("overrides") or {}
    merged = _deep_merge(raw, overrides)
    prov = _prov(resolved_url or url)
    prov["datasheet_url"] = resolved_url or url
    if archive and pdf_data is not None:
        prov["datasheet_file"] = archive_pdf(category, part, pdf_data)
    merged["provenance"] = _deep_merge(merged.get("provenance", {}), prov)
    if "provenance" in overrides:
        merged["provenance"] = _deep_merge(merged["provenance"], overrides["provenance"])

    spec = parse_component(merged)
    return spec.model_dump(mode="python", exclude_none=True)


def load_manifest(path: Path | None = None) -> list[dict[str, Any]]:
    """Load one or all ``pdf_manifest*.yaml`` files under the catalog root."""
    paths: list[Path]
    if path is not None:
        paths = [path]
    else:
        paths = sorted(CATALOG_ROOT.glob("pdf_manifest*.yaml"))

    if not paths:
        return []

    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for manifest_path in paths:
        data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "parts" not in data:
            raise PdfScraperError(f"{manifest_path}: expected top-level 'parts' list")
        parts = data["parts"]
        if not isinstance(parts, list):
            raise PdfScraperError(f"{manifest_path}: 'parts' must be a list")
        for entry in parts:
            if not isinstance(entry, dict):
                continue
            key = (str(entry.get("category", "")), str(entry.get("part_number", "")))
            if key in seen:
                continue
            seen.add(key)
            merged.append(entry)
    return merged


def write_staging_yaml(spec_dict: dict[str, Any], *, staging_root: Path = STAGING_ROOT) -> Path:
    category = str(spec_dict["category"])
    part = str(spec_dict["part_number"])
    dest = staging_root / category / f"{part}.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    prov = spec_dict.get("provenance", {})
    ds_file = prov.get("datasheet_file", "")
    ds_line = f"# Local PDF: {ds_file}\n" if ds_file else ""
    header = (
        f"# {spec_dict.get('manufacturer', '')} {part} -- scraped by {SCRAPER_VERSION}\n"
        f"# Audit: {prov.get('datasheet_url', '')}\n"
        f"{ds_line}\n"
    )
    body = yaml.safe_dump(spec_dict, sort_keys=False, allow_unicode=True, width=100)
    dest.write_text(header + body, encoding="utf-8")
    return dest


def scrape_manifest(
    *,
    manifest_path: Path | None = None,
    staging_root: Path = STAGING_ROOT,
    dry_run: bool = False,
    limit: int | None = None,
) -> tuple[list[Path], list[tuple[str, str]]]:
    """Scrape manifest entries into ``staging_root``."""
    written: list[Path] = []
    failed: list[tuple[str, str]] = []

    parts = load_manifest(manifest_path)
    if limit is not None:
        parts = parts[:limit]

    for entry in parts:
        part = str(entry.get("part_number", "?"))
        try:
            spec_dict = scrape_entry(entry)
            if dry_run:
                parse_component(spec_dict)
                written.append(staging_root / str(entry["category"]) / f"{part}.yaml")
            else:
                written.append(write_staging_yaml(spec_dict, staging_root=staging_root))
        except Exception as exc:  # noqa: BLE001
            failed.append((part, str(exc)))

    return written, failed
