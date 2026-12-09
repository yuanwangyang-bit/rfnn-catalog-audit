"""rfnn.server: M8 GRC-style flow-graph editor backend.

A FastAPI service that exposes the M5 search, M6 flow-graph / BOM /
Pareto export, and M7 baseline-fit functionality as REST endpoints, plus
serves the static single-page frontend that runs in any modern browser.

Install with the optional dependency group::

    pip install -e ".[gui]"

Then launch::

    python -m rfnn.server                         # http://localhost:8000
    python scripts/launch_gui.py --port 8765      # custom port

The endpoints are documented inline in :mod:`rfnn.server.app`; FastAPI
also auto-generates OpenAPI / Swagger UI at ``/docs``.
"""

from rfnn.server.app import create_app

__all__ = ["create_app"]
