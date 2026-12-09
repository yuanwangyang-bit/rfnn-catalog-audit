"""Fetch datasheet PDFs through a real browser (Edge/Chrome).

Analog.com blocks plain HTTP clients.  Works reliably when reusing one
*existing* browser tab on analog.com and calling ``fetch()`` in-page —
opening many new tabs or hitting ``/en/index.html`` triggers Access Denied.
"""

from __future__ import annotations

import base64
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_PDF_MAGIC = b"%PDF"
_ACCESS_DENIED = re.compile(r"access denied", re.I)

_FETCH_JS = """
async (url) => {
  const r = await fetch(url, { credentials: 'include' });
  if (!r.ok) throw new Error('HTTP ' + r.status);
  const buf = await r.arrayBuffer();
  let s = '';
  const bytes = new Uint8Array(buf);
  for (let i = 0; i < bytes.length; i += 0x8000) {
    s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(s);
}
"""


def _require_playwright():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "playwright is required:\n"
            "  pip install playwright\n"
            "  python -m playwright install chromium"
        ) from exc
    return sync_playwright


def _is_pdf(data: bytes) -> bool:
    return len(data) >= 8_000 and data[:4] == _PDF_MAGIC


def _analog_product_url(pdf_url: str, part_number: str | None = None) -> str:
    stem = (part_number or Path(urlparse(pdf_url).path).stem).lower()
    aliases = {"hmc494lp3": "hmc494", "hmc494lp3e": "hmc494"}
    stem = aliases.get(stem, stem)
    return f"https://www.analog.com/en/products/{stem}.html"


def _dismiss_cookie_banner(page: Any) -> None:
    for sel in (
        "#onetrust-accept-btn-handler",
        "button:has-text('Accept All')",
        "button:has-text('Accept all')",
    ):
        loc = page.locator(sel)
        if loc.count() == 0:
            continue
        try:
            loc.first.click(timeout=3000)
            page.wait_for_timeout(600)
            return
        except Exception:
            continue


def _fetch_bytes_in_page(page: Any, url: str) -> bytes:
    try:
        b64: str = page.evaluate(_FETCH_JS, url)
    except Exception as exc:
        raise RuntimeError(f"in-page fetch failed for {url}: {exc}") from exc
    return base64.b64decode(b64)


def _fetch_via_goto(page: Any, url: str, *, timeout_ms: int) -> bytes:
    """Direct navigation fallback when in-page ``fetch()`` is blocked."""
    resp = page.goto(url, wait_until="commit", timeout=timeout_ms)
    if resp is None:
        raise RuntimeError(f"no response for {url}")
    if not resp.ok:
        raise RuntimeError(f"HTTP {resp.status} for {url}")
    return resp.body()


def _pick_worker_page(context: Any) -> Any | None:
    """Prefer an existing analog.com product tab the user already opened."""
    best = None
    for page in context.pages:
        url = page.url or ""
        title = (page.title() or "").lower()
        if "analog.com" not in url:
            continue
        if _ACCESS_DENIED.search(title):
            continue
        if "/en/products/" in url:
            return page
        if best is None:
            best = page
    return best


class BrowserPdfFetcher:
    """Reuse one browser tab for many Analog PDF downloads."""

    def __init__(
        self,
        *,
        headless: bool = True,
        cdp_url: str | None = None,
        channel: str = "msedge",
        timeout_ms: int = 120_000,
        retry_pause_s: float = 4.0,
    ) -> None:
        self._headless = headless
        self._cdp_url = cdp_url
        self._channel = channel
        self._timeout_ms = timeout_ms
        self._retry_pause_s = retry_pause_s
        self._pw_cm: Any = None
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._owns_browser = False
        self._worker: Any = None
        self._owns_worker = False

    def __enter__(self) -> BrowserPdfFetcher:
        sync_playwright = _require_playwright()
        self._pw_cm = sync_playwright()
        self._pw = self._pw_cm.__enter__()

        if self._cdp_url:
            try:
                self._browser = self._pw.chromium.connect_over_cdp(self._cdp_url)
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot connect to browser at {self._cdp_url}: {exc}\n\n"
                    "1. Run: .\\scripts\\start_edge_debug.ps1\n"
                    "2. In Edge, open any product page, e.g.\n"
                    "   https://www.analog.com/en/products/hmc836.html\n"
                    "3. Re-run archive with --browser --cdp http://127.0.0.1:9222"
                ) from exc
            self._context = self._browser.contexts[0] if self._browser.contexts else None
            if self._context is None:
                self._context = self._browser.new_context(accept_downloads=True)
        else:
            self._browser = self._pw.chromium.launch(
                channel=self._channel,
                headless=self._headless,
            )
            self._owns_browser = True
            self._context = self._browser.new_context(accept_downloads=True)

        return self

    def __exit__(self, *exc: object) -> None:
        if self._owns_worker and self._worker is not None:
            try:
                self._worker.close()
            except Exception:
                pass
        if self._owns_browser and self._browser is not None:
            self._browser.close()
        if self._pw_cm is not None:
            self._pw_cm.__exit__(*exc)

    def _ensure_worker(self) -> Any:
        if self._worker is not None:
            return self._worker
        existing = _pick_worker_page(self._context)
        if existing is not None:
            self._worker = existing
            return self._worker
        self._worker = self._context.new_page()
        self._owns_worker = True
        self._worker.set_default_timeout(self._timeout_ms)
        seed = "https://www.analog.com/en/products/hmc836.html"
        self._worker.goto(seed, wait_until="domcontentloaded", timeout=self._timeout_ms)
        _dismiss_cookie_banner(self._worker)
        if _ACCESS_DENIED.search(self._worker.title() or ""):
            raise RuntimeError(
                "Analog.com Access Denied. In the Edge debug window, manually open "
                "https://www.analog.com/en/products/hmc836.html until it loads, "
                "then re-run archive (do not use /en/index.html)."
            )
        return self._worker

    def warm_up(self, start_url: str = "") -> None:
        """Attach to a live analog.com tab; never use /en/index.html (triggers block)."""
        self._ensure_worker()

    def _discover_pdf_url(
        self, page: Any, product_url: str, part_number: str | None,
    ) -> str | None:
        """Read the real datasheet link from the product page."""
        page.goto(product_url, wait_until="domcontentloaded", timeout=self._timeout_ms)
        _dismiss_cookie_banner(page)
        if _ACCESS_DENIED.search(page.title() or ""):
            return None
        needle = (part_number or "").lower()
        hrefs: list[str] = page.evaluate(
            """() => Array.from(document.querySelectorAll('a[href*=".pdf"]'))
                .map(a => a.href).filter(Boolean)"""
        )
        for href in hrefs:
            if needle and needle in href.lower():
                return href
        return hrefs[0] if hrefs else None

    def _try_fetch_pdf(self, page: Any, url: str, *, allow_goto: bool = True) -> bytes:
        try:
            data = _fetch_bytes_in_page(page, url)
            if _is_pdf(data):
                return data
        except RuntimeError:
            if not allow_goto:
                raise
        if allow_goto:
            data = _fetch_via_goto(page, url, timeout_ms=self._timeout_ms)
            if _is_pdf(data):
                return data
        raise RuntimeError(f"not a PDF for {url}")

    def fetch(
        self,
        url: str,
        *,
        part_number: str | None = None,
        manufacturer: str = "",
    ) -> tuple[bytes, str]:
        resolved = url
        if "analog.com" not in url.lower():
            from rfnn.components.catalog.url_resolver import resolve_pdf_urls

            page = self._context.new_page()
            page.set_default_timeout(self._timeout_ms)
            candidates = resolve_pdf_urls(
                manufacturer, part_number or "", primary=url,
            )
            last_err: Exception | None = None
            try:
                if not candidates and url.lower().endswith(".pdf"):
                    candidates = [url]
                elif not candidates:
                    candidates = [url]
                for candidate in candidates:
                    try:
                        if "minicircuits.com" in candidate.lower():
                            page.goto(
                                "https://www.minicircuits.com/",
                                wait_until="domcontentloaded",
                            )
                        if "crystek.com/specification" in candidate.lower():
                            page.goto(candidate, wait_until="networkidle")
                            data = page.pdf(format="Letter", print_background=True)
                            if _is_pdf(data):
                                return data, candidate
                        if candidate.lower().endswith(".pdf") or "dashboardpdf" in candidate.lower():
                            data = self._try_fetch_pdf(page, candidate)
                        else:
                            page.goto(candidate, wait_until="domcontentloaded")
                            hrefs: list[str] = page.evaluate(
                                """() => Array.from(document.querySelectorAll('a[href*=".pdf"]'))
                                    .map(a => a.href).filter(Boolean)"""
                            )
                            needle = (part_number or "").lower()
                            pdf_url = next(
                                (h for h in hrefs if needle and h.lower().endswith(f"{needle}.pdf")),
                                next(
                                    (h for h in hrefs if needle and needle in h.lower()),
                                    hrefs[0] if hrefs else candidate,
                                ),
                            )
                            data = self._try_fetch_pdf(page, pdf_url)
                            candidate = pdf_url
                        resolved = candidate
                        return data, resolved
                    except RuntimeError as exc:
                        last_err = exc
            finally:
                page.close()
            raise RuntimeError(str(last_err or f"failed to fetch {url}"))

        page = self._ensure_worker()
        product = _analog_product_url(url, part_number)
        last_err: Exception | None = None

        for attempt in range(3):
            try:
                data = _fetch_bytes_in_page(page, url)
                if _is_pdf(data):
                    time.sleep(self._retry_pause_s)
                    return data, resolved
                last_err = RuntimeError(f"not a PDF ({len(data)} bytes)")
            except RuntimeError as exc:
                last_err = exc
                if "HTTP 404" in str(exc) or "HTTP 403" in str(exc):
                    alt = self._discover_pdf_url(page, product, part_number)
                    if alt and alt != url:
                        url = alt
                        resolved = alt
                        try:
                            data = _fetch_bytes_in_page(page, url)
                            if _is_pdf(data):
                                time.sleep(self._retry_pause_s)
                                return data, resolved
                        except RuntimeError as exc2:
                            last_err = exc2

            if attempt + 1 >= 3:
                break
            time.sleep(self._retry_pause_s * (attempt + 1))
            page.goto(product, wait_until="domcontentloaded", timeout=self._timeout_ms)
            _dismiss_cookie_banner(page)
            if _ACCESS_DENIED.search(page.title() or ""):
                last_err = RuntimeError(f"Access Denied at {product}")
                time.sleep(self._retry_pause_s * 2)
                continue
            try:
                data = _fetch_bytes_in_page(page, url)
                if _is_pdf(data):
                    time.sleep(self._retry_pause_s)
                    return data, resolved
            except RuntimeError as exc:
                last_err = exc

        raise RuntimeError(str(last_err or f"failed to fetch {url}"))


def fetch_pdf_via_browser(
    url: str,
    *,
    headless: bool = True,
    cdp_url: str | None = None,
    timeout_ms: int = 120_000,
) -> bytes:
    with BrowserPdfFetcher(
        headless=headless, cdp_url=cdp_url, timeout_ms=timeout_ms,
    ) as fetcher:
        fetcher.warm_up()
        data, _ = fetcher.fetch(url)
        return data
