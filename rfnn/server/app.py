"""FastAPI application: REST endpoints + static frontend.

Endpoints
---------
GET  /                            -> single-page editor (static index.html)
GET  /static/<file>               -> JS / CSS / images
GET  /api/health                  -> sanity check
GET  /api/node_types              -> all RFNode type schemas (palette)
POST /api/flow_graph/evaluate     -> {offsets, L_dbc_hz, metrics}
POST /api/flow_graph/bom          -> BOM table
POST /api/flow_graph/save         -> validate + echo the canonical JSON
GET  /api/presets                 -> list of built-in starter designs
GET  /api/presets/{name}          -> one preset's FlowGraph JSON

Run:  python -m rfnn.server  (or scripts/launch_gui.py)
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from rfnn.composer import (
    dds_chain_graph,
    heterodyne_upconverter_graph,
    phased_array_element_graph,
    reference_distribution_tree_graph,
)
from rfnn.components.library_loader import load_library
from rfnn.io.flow_graph import FlowGraph, supernet_to_flow_graph
from rfnn.search import DesignSpec, run_architecture_search
from rfnn.search.supernet import PLLSuperNet
from rfnn.server.evaluate import bom_for_flow_graph, evaluate_flow_graph
from rfnn.server.introspection import get_node_type, list_node_types
from rfnn.server.jobs import get_store

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _nocache_disabled() -> bool:
    """Return True iff the no-cache middleware is opted-out via env var.

    Set ``RFNN_DISABLE_NOCACHE`` to ``"1"``, ``"true"``, ``"on"`` etc.
    in production so the browser can use normal HTTP caching.  Default
    (env var unset / empty / ``"0"``) keeps the middleware on, which
    matches the developer-loop expectation of "restart server + F5".
    """
    raw = os.environ.get("RFNN_DISABLE_NOCACHE", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


# ----------------------------------------------------------------- M14.13
# Auto-Design top-K JSON dump
#
# After every successful architecture search we drop each top-K
# candidate's FlowGraph (and a per-run manifest summarising the spec
# and scores) onto disk so the user can diff candidates, re-load them
# in the GUI, or attach them to bug reports without having to re-run
# the search.
#
# Default location is ``<repo>/scheme-json/auto-design/<run-id>/``.
# Override with the ``RFNN_AUTODESIGN_DUMP_DIR`` env var if you want
# a different parent (e.g. on a CI box pointing into a build dir).
# Set the env var to an empty string ("") or "0" to disable dumps.

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DUMP_PARENT = _REPO_ROOT / "scheme-json" / "auto-design"


def _autodump_root() -> Path | None:
    raw = os.environ.get("RFNN_AUTODESIGN_DUMP_DIR")
    if raw is None:
        return _DEFAULT_DUMP_PARENT
    raw = raw.strip()
    if raw in ("", "0", "false", "False", "off", "OFF"):
        return None
    return Path(raw).expanduser().resolve()


_RUNID_SAFE = re.compile(r"[^A-Za-z0-9._\-]+")


def _apply_objective_profile(spec: "DesignSpec", profile: str) -> None:
    """Apply GUI objective presets after DesignSpec validation.

    ``performance`` ranks by RF merit and feasibility
    (jitter/spur/carrier/mask/realism) while removing procurement
    convenience axes.  ``jitter_only`` is a diagnostic profile used to
    ask whether a topology family, e.g. heterodyne mixing, can win on
    integrated phase noise before spur and lock-time penalties are
    reintroduced.
    """
    p = str(profile or "balanced").strip().lower()
    if p not in ("performance", "performance_only", "rf", "jitter_only", "jitter"):
        return
    w = dict(spec.weights)
    w.update({
        "cost": 0.0,
        "bom_usd": 0.0,
        "power_mw": 0.0,
        "switching": 0.0,
        "fit_quality": 0.0,
    })
    if p in ("jitter_only", "jitter"):
        w.update({
            "spur": 0.0,
            "mask": 0.0,
            "filter_band": 0.0,
            "dds_clock": 0.0,
            "dds_redundant": 0.0,
            "dds_nyquist": 0.0,
        })
    # Keep carrier closure active; a lower-noise off-frequency graph is
    # not a useful RF candidate even in diagnostic mode.
    w.setdefault("jitter", 1.0)
    w.setdefault("carrier", 2.0)
    spec.weights = w


def _safe_filename(s: str, max_len: int = 80) -> str:
    """Sanitise a candidate name for use as a filename."""
    cleaned = _RUNID_SAFE.sub("_", s).strip("._-")
    if not cleaned:
        cleaned = "candidate"
    return cleaned[:max_len]


def _candidate_summary(
    rank: int,
    cand: dict[str, Any],
    *,
    file: str | None,
    f_target_hz: float | None,
) -> dict[str, Any]:
    """Build a per-candidate row for ``_manifest.json``.

    The keys here drive what shows up when you ``cat _manifest.json``
    or grep through it -- so we surface the axes that actually matter
    for diagnosing why a candidate ranked where it did:

    * the four physical-realism penalties (so you can see at a glance
      whether the score came from a Nyquist violation, a redundant
      DDS, a band-mismatched filter, or a clock-mismatched DDS);
    * the actual carrier vs. user target (so 200 MHz off-target
      candidates are obvious without opening the graph file);
    * a stable ``topology_signature`` (computed from the graph if
      not pre-stored on the candidate) so the user can cluster runs.
    """
    from rfnn.search.scoring import topology_signature  # avoid cycle

    graph = cand.get("graph") if isinstance(cand.get("graph"), dict) else {}
    fc_actual = cand.get("f_carrier_actual")
    if fc_actual is None:
        fc_actual = cand.get("carrier_hz")  # legacy/synthetic candidates

    carrier_mismatch = None
    if (fc_actual is not None and f_target_hz
            and float(f_target_hz) > 0):
        try:
            carrier_mismatch = abs(float(fc_actual) - float(f_target_hz)) / float(f_target_hz)
        except (TypeError, ValueError):
            carrier_mismatch = None

    topo = cand.get("topology_signature")
    if not topo and graph:
        try:
            topo = topology_signature(graph)
        except Exception:  # noqa: BLE001
            topo = None

    return {
        "rank":             rank,
        "file":             file,
        "name":             cand.get("name"),
        "family":           cand.get("family"),
        "topology":         topo,
        # Score axes
        "composite_score":  cand.get("composite_score"),
        "jitter_s":         cand.get("jitter_seconds"),
        "spur_dbc":         cand.get("max_spur_dbc"),
        "f_carrier_hz":     fc_actual,
        "f_target_hz":      f_target_hz,
        "carrier_mismatch_frac": carrier_mismatch,
        "switching_s":      cand.get("switching_time_s"),
        "cost_index":       cand.get("cost_index"),
        "cost_usd":         cand.get("bom_cost_usd"),
        "real_parts":       cand.get("real_parts_count"),
        "fit_quality_pen":  cand.get("fit_quality_pen"),
        # Physical-realism penalties (M14.11): non-zero values flag
        # which axis is making the candidate look bad even when the
        # primary jitter/spur metrics look great.
        "filter_band_pen":  cand.get("filter_band_pen"),
        "dds_clock_pen":    cand.get("dds_clock_pen"),
        "dds_redundant_pen": cand.get("dds_redundant_pen"),
        "dds_nyquist_pen":  cand.get("dds_nyquist_pen"),
        "mask_violation_db": cand.get("mask_violation_db"),
    }


def _dump_topk(
    result: dict[str, Any],
    *,
    payload: dict[str, Any],
    job_id: str,
) -> dict[str, Any] | None:
    """Persist ``result['top']`` to disk and return a small summary.

    Returns ``None`` (with no side effects) when dumping is disabled
    or the result has no candidates.  Failures during file IO are
    logged into the returned summary AND into the manifest's
    ``errors`` array so the user can audit silent failures (e.g.
    permission errors, missing ``graph`` key) without re-running.
    """
    parent = _autodump_root()
    if parent is None:
        return None

    top = result.get("top") or []
    if not top:
        return None

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{ts}_{job_id[:8]}"
    run_dir = parent / run_id
    errors: list[str] = []
    info: dict[str, Any] = {
        "run_id":   run_id,
        "run_dir":  str(run_dir),
        "n_top":    len(top),
        "files":    [],
        "errors":   errors,
    }
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        errors.append(f"mkdir failed: {exc}")
        return info

    spec = result.get("spec") or {}
    f_target_hz = spec.get("f_carrier_hz")

    # Track per-rank → filename so failures don't shift the mapping
    # (the previous draft used positional indexing which silently
    # mis-attributed files when any candidate was malformed).
    rank_to_file: dict[int, str] = {}
    files: list[str] = []
    for rank, cand in enumerate(top, start=1):
        # FIX: ``CandidateScore.to_dict()`` stores the FlowGraph under
        # the key ``"graph"`` -- the previous draft looked for
        # ``"graph_dict"`` and silently produced zero JSON files for
        # every Auto-Design run.
        graph = cand.get("graph")
        if not isinstance(graph, dict) or not graph.get("nodes"):
            errors.append(f"rank {rank}: candidate has no usable 'graph' key")
            continue
        name = _safe_filename(cand.get("name") or f"candidate{rank}")
        fname = f"{rank:02d}_{name}.json"
        try:
            (run_dir / fname).write_text(
                json.dumps(graph, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            rank_to_file[rank] = fname
            files.append(fname)
        except OSError as exc:
            errors.append(f"rank {rank}: write failed: {exc}")

    manifest = {
        "run_id":       run_id,
        "job_id":       job_id,
        "timestamp":    ts,
        "spec":         spec,
        "request":      {k: v for k, v in payload.items()
                         if k not in ("seed",)},
        "mode":         result.get("mode"),
        "elapsed_s":    result.get("elapsed_s"),
        "n_evaluated":  result.get("n_evaluated"),
        "n_pareto":     result.get("n_pareto"),
        "n_skipped":    result.get("n_skipped"),
        "skip_reasons": result.get("skip_reasons") or [],
        # M14.13-fix: surface the carrier-tolerance bookkeeping (and any
        # other mode_logs) so the user can tell at a glance whether the
        # search produced any in-band candidates, how many it dropped,
        # and whether the displayed top-K is a "real" Pareto or a
        # closest-attempt fallback.  Pre-fix the manifest had no signal
        # at all about why every candidate was off-target.
        "mode_logs":    result.get("mode_logs") or {},
        "errors":       errors,    # IMPORTANT: surface failures here too
        "candidates": [
            _candidate_summary(
                rank, cand,
                file=rank_to_file.get(rank),
                f_target_hz=f_target_hz,
            )
            for rank, cand in enumerate(top, start=1)
        ],
    }
    try:
        (run_dir / "_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as exc:
        errors.append(f"manifest write failed: {exc}")

    info["files"] = files
    return info


# ----------------------------------------------------------------- presets
def _adf4351_preset() -> dict[str, Any]:
    """ADF4351-class Frac-N starter design (M2/M3 baseline, LF2 + MASH-3)."""
    net = PLLSuperNet(
        batch=1, f_carrier_hz=2.2e9, f_pfd_hz=25.0e6,
        n_int=88, k_frac=0, m_frac=4096,
    )
    return supernet_to_flow_graph(
        net,
        arch=(2, 3),
        spec_meta={"chip": "ADF4351", "notes": "M2/M3 baseline preset"},
    ).to_dict()


def _lmx2594_preset() -> dict[str, Any]:
    """LMX2594-class Frac-N starter design (M7 baseline, LF2 + MASH-3)."""
    net = PLLSuperNet(
        batch=1, f_carrier_hz=1.504e10, f_pfd_hz=200.0e6,
        n_int=75, k_frac=1, m_frac=5,
    )
    return supernet_to_flow_graph(
        net,
        arch=(2, 3),
        spec_meta={"chip": "LMX2594", "notes": "M7 baseline preset"},
    ).to_dict()


def _dds_chain_preset() -> dict[str, Any]:
    """Crystal-driven DDS clean-up chain (M10.2)."""
    return dds_chain_graph().to_dict()


def _heterodyne_preset() -> dict[str, Any]:
    """Heterodyne up-converter: x24 LO + DDS IF -> mixer -> BPF -> amp (M10.2)."""
    return heterodyne_upconverter_graph().to_dict()


def _phased_array_preset() -> dict[str, Any]:
    """One phased-array T/R element: mult -> BPF -> phase shifter -> SP4T -> amp (M10.2)."""
    return phased_array_element_graph().to_dict()


def _ref_distribution_preset() -> dict[str, Any]:
    """1:4 reference distribution tree with per-output buffers (M10.2)."""
    return reference_distribution_tree_graph().to_dict()


_PRESETS: dict[str, Any] = {
    "adf4351":                     _adf4351_preset,
    "lmx2594":                     _lmx2594_preset,
    "dds_chain":                   _dds_chain_preset,
    "heterodyne_upconverter":      _heterodyne_preset,
    "phased_array_element":        _phased_array_preset,
    "reference_distribution_tree": _ref_distribution_preset,
}

# X-band comparison schemes (Wenzel-pinned). Written by
# ``scripts/run_xband_pinned_wenzel.py --diagrams-only`` as FlowGraph
# JSON so the editor's Preset menu can open them without rebuilding
# the injection graphs on every request.
_XBAND_GRAPH_DIR = (
    Path(__file__).resolve().parents[2] / "scheme-json" / "xband_10ghz" / "graphs"
)


def _xband_preset_names() -> list[str]:
    if not _XBAND_GRAPH_DIR.is_dir():
        return []
    return sorted(
        p.stem for p in _XBAND_GRAPH_DIR.glob("*.json")
        if re.fullmatch(r"[A-Za-z0-9_]+", p.stem)
    )


def _load_xband_preset(name: str) -> dict[str, Any] | None:
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        return None
    path = _XBAND_GRAPH_DIR / f"{name}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------- factory
def create_app() -> FastAPI:
    """Build the FastAPI application (factory pattern keeps tests cheap)."""
    app = FastAPI(
        title="RF-NN Flow Editor",
        version="0.1",
        description=(
            "GRC-style web editor for differentiable PLL flow graphs. "
            "Backed by the rfnn package (M1-M7); see /docs for OpenAPI."
        ),
    )

    # Static frontend ------------------------------------------------------
    if _STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    # M14.13: disable browser caching for the editor's frontend assets.
    # During development the user restarts ``python -m rfnn.server`` and
    # expects a normal F5 to pick up the new ``app.js`` / ``styles.css``
    # / ``index.html`` -- but Chrome's disk cache + HTTP 304s often
    # serve a stale bundle even after a hard refresh, leaving features
    # like the M14.13 sticky Design-Intent fields silently undefined.
    #
    # The middleware sets ``Cache-Control: no-store`` and clears the
    # ``ETag`` / ``Last-Modified`` headers so the browser is forced to
    # re-fetch on every navigation.  Set the env var
    # ``RFNN_DISABLE_NOCACHE=1`` in production to recover normal HTTP
    # caching behaviour (recommended once the frontend stabilises).
    if not _nocache_disabled():
        @app.middleware("http")
        async def _nocache_static(request, call_next):
            response = await call_next(request)
            path = request.url.path
            if path == "/" or path.startswith("/static/"):
                response.headers["Cache-Control"] = (
                    "no-store, no-cache, must-revalidate, max-age=0"
                )
                response.headers["Pragma"]  = "no-cache"
                response.headers["Expires"] = "0"
                # Strip validators so the browser can't issue a 304 round-trip.
                # Starlette's MutableHeaders has no ``.pop()`` -- use del.
                if "etag" in response.headers:
                    del response.headers["etag"]
                if "last-modified" in response.headers:
                    del response.headers["last-modified"]
            return response

    # ------------------------------------------------------------ HEALTH
    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "rfnn-flow-editor"}

    # --------------------------------------------------------- NODE TYPES
    @app.get("/api/node_types")
    def node_types() -> list[dict[str, Any]]:
        """Return every RFNode type's schema (drives the palette + form)."""
        return list_node_types()

    @app.get("/api/node_types/{type_name}")
    def node_type_one(type_name: str) -> dict[str, Any]:
        try:
            return get_node_type(type_name)
        except KeyError as exc:
            raise HTTPException(404, detail=f"unknown node type {type_name!r}") from exc

    # ----------------------------------------------------------- PRESETS
    @app.get("/api/presets")
    def presets() -> list[str]:
        return sorted({*_PRESETS.keys(), *_xband_preset_names()})

    @app.get("/api/components")
    def components() -> dict[str, Any]:
        """Return a flat summary of the loaded M14 component library.

        Drives the GUI's "real parts available" hint and lets a future
        substitute-part picker enumerate candidates without reloading the
        whole datasheet stack.
        """
        try:
            lib = load_library()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(500, detail=f"library load failed: {exc}") from exc
        return {
            "n_parts":    len(lib),
            "categories": lib.categories(),
            "parts":      lib.to_summary_dicts(),
        }

    @app.get("/api/presets/{name}")
    def preset(name: str) -> dict[str, Any]:
        if name in _PRESETS:
            return _PRESETS[name]()
        saved = _load_xband_preset(name)
        if saved is None:
            raise HTTPException(404, detail=f"unknown preset {name!r}")
        return saved

    # -------------------------------------------------------- EVAL / BOM
    @app.post("/api/flow_graph/evaluate")
    def evaluate(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return evaluate_flow_graph(payload)
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, detail=str(exc)) from exc

    @app.post("/api/flow_graph/bom")
    def bom(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return bom_for_flow_graph(payload)
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, detail=str(exc)) from exc

    @app.post("/api/flow_graph/datasheet_check")
    def datasheet_check_ep(payload: dict[str, Any]) -> dict[str, Any]:
        """Audit every real part in the graph against its datasheet
        (frequency bands, harmonic order, drive levels, PFD rate, DDS
        Nyquist, ...).  See :mod:`rfnn.server.datasheet_check`."""
        from rfnn.server.datasheet_check import datasheet_check
        try:
            return datasheet_check(payload)
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, detail=str(exc)) from exc

    # GET serves the PDF; HEAD lets the GUI probe availability before
    # opening a tab (FastAPI does not add HEAD to @app.get routes).
    @app.api_route("/api/datasheet_pdf/{part_number}", methods=["GET", "HEAD"])
    def datasheet_pdf(part_number: str) -> Any:
        """Serve the *library's own* cached datasheet PDF for a part.

        The M14.4 scraper stores every downloaded PDF under
        ``components/catalog/.pdf_cache``; this endpoint lets the GUI
        open that local file directly (no vendor-website round-trip).
        404 when the part is unknown or its PDF was never cached.
        """
        from rfnn.server.datasheet_check import local_datasheet_pdf_path
        try:
            lib = load_library()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(500, detail=f"library load failed: {exc}") from exc
        spec = None
        for s in lib:
            if str(s.part_number) == part_number:
                spec = s
                break
        if spec is None:
            raise HTTPException(404, detail=f"unknown part {part_number!r}")
        path = local_datasheet_pdf_path(spec)
        if path is None:
            raise HTTPException(
                404, detail=f"no cached datasheet PDF for {part_number!r}")
        return FileResponse(
            str(path), media_type="application/pdf",
            filename=f"{part_number}.pdf",
            content_disposition_type="inline",
        )

    # ----------------------------------------------------- ARCH SEARCH (M11/M12)
    @app.post("/api/optimize")
    def optimize(payload: dict[str, Any]) -> dict[str, Any]:
        """Spec-driven graph-level architecture search.

        Body schema (matches :class:`DesignSpec.from_dict` plus optional
        search-control knobs)::

            {
              "f_carrier_hz":          2.4e9,
              "jitter_seconds_target": 1.0e-12,
              "max_spur_dbc_target":  -90.0,
              "f_carrier_tolerance":   0.05,
              "jitter_band_hz":        [12000, 20000000],
              "weights": {"jitter":1, "spur":0.5, "cost":0.1, "carrier":2, "mask":0.5},
              "top_k":                 5,
              "time_budget_s":         30.0,
              "mode":                  "templated"|"macro_gumbel"|
                                       "cell_gumbel"|"open_dag"|
                                       "stage_hybrid"|"auto",
              "n_steps":               200,
              "seed":                  42
            }

        ``mode`` defaults to ``"templated"`` (M11 fast enumeration).
        ``"macro_gumbel"`` / ``"cell_gumbel"`` enable M12 differentiable
        search; ``"open_dag"`` enables M13 open-DAG search with rich op
        pool (Mixer / DDS / Mult / **PLL macro**, M13.5), per-slot
        Gumbel predecessor selection, optional second source slot and
        depth Gumbel (M13.4) -- this is the most flexible mode for
        novel topologies; ``"stage_hybrid"`` (M13.3) decomposes the
        chain into reference / synthesis / output stages with role-
        specific op pools and tends to find clean cross-family hybrid
        designs faster; ``"auto"`` runs every mode and
        merges Pareto fronts.

        Returns the orchestrator output (candidates, Pareto front,
        elapsed wall-time, training logs). Raises 400 on a bad spec.
        """
        spec_payload = {k: v for k, v in payload.items()
                        if k not in ("mode", "n_steps", "seed",
                                     "use_real_parts", "objective_profile",
                                     "search_budget", "diversity",
                                     "fast_cache", "force_refresh")}
        mode    = str(payload.get("mode", "templated"))
        n_steps = int(payload.get("n_steps", 200))
        seed    = payload.get("seed", 42)
        if seed is not None:
            seed = int(seed)
        use_real_parts = bool(payload.get("use_real_parts", False))
        objective_profile = str(payload.get("objective_profile", "balanced"))
        search_budget = str(payload.get("search_budget", "normal"))
        diversity = str(payload.get("diversity", "archetype"))
        fast_cache = payload.get("fast_cache")  # None -> env default (on)
        if fast_cache is not None:
            fast_cache = bool(fast_cache)
        force_refresh = bool(payload.get("force_refresh", False))
        resolution = 128 if search_budget.strip().lower() == "quick" else 256
        try:
            spec = DesignSpec.from_dict(spec_payload)
            _apply_objective_profile(spec, objective_profile)
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(400, detail=f"bad spec: {exc}") from exc
        try:
            result = run_architecture_search(
                spec, mode=mode, n_steps=n_steps, seed=seed,
                use_real_parts=use_real_parts, search_budget=search_budget,
                resolution=resolution, diversity=diversity,
                fast_cache=fast_cache, force_refresh=force_refresh,
            )
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        out = result.to_dict()
        # M14.13: also drop the top-K JSON files to disk for offline
        # debugging.  Failures are recorded in ``out["dump"]`` but
        # never bubble up as HTTP errors.
        dump_info = _dump_topk(out, payload=payload, job_id="sync")
        if dump_info is not None:
            out["dump"] = dump_info
        return out

    # --------------------------------- ARCH SEARCH async (M14.10)
    @app.post("/api/optimize/start")
    def optimize_start(payload: dict[str, Any]) -> dict[str, Any]:
        """Asynchronous architecture-search submission.

        Same body schema as ``/api/optimize`` (see that endpoint for
        details), but returns immediately with a ``job_id``.  The
        client then polls ``/api/optimize/status/{job_id}`` for
        progress events and the final ``result`` payload (identical
        to what the synchronous endpoint would have returned).

        This unlocks the GUI's "live progress" panel without
        forcing a 30-180 second blocking HTTP request.
        """
        spec_payload = {k: v for k, v in payload.items()
                        if k not in ("mode", "n_steps", "seed",
                                     "use_real_parts", "objective_profile",
                                     "search_budget", "diversity",
                                     "fast_cache", "force_refresh")}
        mode    = str(payload.get("mode", "templated"))
        n_steps = int(payload.get("n_steps", 200))
        seed    = payload.get("seed", 42)
        if seed is not None:
            seed = int(seed)
        use_real_parts = bool(payload.get("use_real_parts", False))
        objective_profile = str(payload.get("objective_profile", "balanced"))
        search_budget = str(payload.get("search_budget", "normal"))
        diversity = str(payload.get("diversity", "archetype"))
        fast_cache = payload.get("fast_cache")  # None -> env default (on)
        if fast_cache is not None:
            fast_cache = bool(fast_cache)
        force_refresh = bool(payload.get("force_refresh", False))
        resolution = 128 if search_budget.strip().lower() == "quick" else 256
        try:
            spec = DesignSpec.from_dict(spec_payload)
            _apply_objective_profile(spec, objective_profile)
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(400, detail=f"bad spec: {exc}") from exc

        # Capture payload + (closure-bound) job_id so the dump runs
        # AFTER the search completes but BEFORE the JobStore flips
        # status to ``done``, so polling clients see the dump info
        # in their first ``include_result=True`` response.
        captured_job_id: dict[str, str] = {}

        def _target(on_progress):
            result = run_architecture_search(
                spec, mode=mode, n_steps=n_steps, seed=seed,
                use_real_parts=use_real_parts, search_budget=search_budget,
                resolution=resolution, diversity=diversity,
                fast_cache=fast_cache, force_refresh=force_refresh,
                on_progress=on_progress,
            )
            out = result.to_dict()
            try:
                dump_info = _dump_topk(
                    out, payload=payload,
                    job_id=captured_job_id.get("id", "unknown"),
                )
                if dump_info is not None:
                    out["dump"] = dump_info
                    on_progress({
                        "phase":   "topk_dumped",
                        "run_dir": dump_info["run_dir"],
                        "n_files": len(dump_info["files"]),
                    })
            except Exception as exc:  # noqa: BLE001
                # Dump should never break the search response.
                on_progress({
                    "phase":     "topk_dump_failed",
                    "error_msg": str(exc),
                })
            return out

        label = (f"mode={mode} fc={spec.f_carrier_hz:.3e}Hz "
                 f"jit={spec.jitter_seconds_target:.2e}s")
        job = get_store().submit(_target, label=label)
        captured_job_id["id"] = job.id
        return {"job_id": job.id, "status": job.status,
                "label": job.label, "started_at": job.started_at}

    @app.get("/api/optimize/status/{job_id}")
    def optimize_status(
        job_id: str, since: int = 0, include_result: bool = True,
    ) -> dict[str, Any]:
        """Query a submitted job's progress.

        ``since`` is an event index — only events with index ``>=
        since`` are returned, so the GUI can poll cheaply by
        remembering the last seen index. ``include_result``
        defaults to True; set to False to fetch only the progress
        log (lighter payload during long runs).
        """
        job = get_store().get(job_id)
        if job is None:
            raise HTTPException(404, detail=f"unknown job_id {job_id!r}")
        out = job.to_dict(include_result=include_result and (job.status == "done"))
        # Slice events to ``since`` for cheap polling.
        try:
            since_i = max(0, int(since))
        except Exception:  # noqa: BLE001
            since_i = 0
        all_events = out.get("events", [])
        out["events"] = all_events[since_i:]
        out["events_total"] = len(all_events)
        out["events_since"] = since_i
        return out

    @app.post("/api/optimize/cancel/{job_id}")
    def optimize_cancel(job_id: str) -> dict[str, Any]:
        ok = get_store().cancel(job_id)
        if not ok:
            raise HTTPException(404, detail=f"job {job_id!r} not running")
        return {"job_id": job_id, "status": "cancelled"}

    @app.post("/api/flow_graph/save")
    def save(payload: dict[str, Any]) -> dict[str, Any]:
        """Round-trip the JSON through FlowGraph for canonicalisation.

        The editor uses this to canonicalise / validate a graph before
        writing to disk; the response body is suitable for `JSON.stringify`
        + download.
        """
        try:
            graph = FlowGraph.from_dict(payload)
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, detail=f"malformed flow graph: {exc}") from exc
        return graph.to_dict()

    # ----------------------------------------------------- ROOT (frontend)
    @app.get("/")
    def index() -> Any:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.exists():
            return JSONResponse(
                status_code=200,
                content={
                    "service": "rfnn-flow-editor",
                    "static_present": False,
                    "hint": "Frontend assets not bundled; use /api/* directly.",
                },
            )
        return FileResponse(str(index_path))

    return app


# Module-level singleton for `uvicorn rfnn.server.app:app`.
app = create_app()
