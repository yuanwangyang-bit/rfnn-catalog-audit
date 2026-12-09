"""Shared CLI entry point for ``python -m rfnn.server`` and the script."""

from __future__ import annotations

import argparse


def main() -> None:
    p = argparse.ArgumentParser(
        prog="rfnn-server",
        description="Launch the RF-NN GRC-style flow-graph editor.",
    )
    p.add_argument("--host", default="127.0.0.1",
                   help="bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000,
                   help="bind port (default: 8000)")
    p.add_argument("--reload", action="store_true",
                   help="auto-reload on source changes (development)")
    p.add_argument("--log-level", default="info",
                   choices=["critical", "error", "warning", "info", "debug", "trace"])
    args = p.parse_args()

    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - explicit user-facing error
        raise SystemExit(
            "uvicorn is required. Install with `pip install -e .[gui]`."
        ) from exc

    print(f"  RF-NN flow editor:  http://{args.host}:{args.port}")
    print(f"  OpenAPI / Swagger:  http://{args.host}:{args.port}/docs")
    uvicorn.run(
        "rfnn.server.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )
