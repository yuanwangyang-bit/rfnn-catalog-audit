"""Spec-keyed on-disk cache for deterministic, expensive search phases (M1).

Fast-inference plan (docs/RFNN_FAST_INFERENCE_OPTIMIZATION_PLAN.md, 4.1):
the M0 baseline showed ~97-98% of the quick-budget wall clock is spent in
supernet build+train+export and the deterministic injection generators --
all pure functions of (spec, budget, seed, component library, code).
This module provides the cache-key discipline and atomic storage those
phases need to be skipped safely on a re-run.

Correctness contract (adversarial review items 1/4):

* A cache key covers ALL of: normalized spec dict, budget params, seed,
  the component-library fingerprint (every YAML under
  ``rfnn/components/library``), and the construction-code fingerprint
  (source hash of the modules whose logic shapes the cached graphs).
  Changing any datasheet YAML or any construction module invalidates
  every prior entry automatically -- no stale LMX2820-style replays.
* Scoring / evolution are NEVER cached: hard evaluation always runs
  live, so cached artifacts are process products, not final results.
* Stores are atomic (tmp + os.replace); unreadable entries are misses.

Environment knobs:

* ``RFNN_FAST_CACHE``      -- "0" disables all caching (default "1").
* ``RFNN_CACHE_DIR``       -- cache root (default ``scheme-json/cache``).
* ``RFNN_CACHE_MAX_FILES`` -- per-kind LRU cap (default 512).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

# Bump to invalidate every cache entry when the payload layout changes.
CACHE_SCHEMA_VERSION = 2

# Bump when the supernet seed-loop protocol in architecture_search.py
# changes (torch.manual_seed placement, sample generator seeding
# ``local_seed + 7919``, temperature scheduling, export call order in
# blocks (a)/(b)/(c)).  That protocol shapes the cached exports but
# lives inside ``_run_stage_hybrid``, which we deliberately do NOT
# hash (it also contains cache/replay orchestration that must be
# editable without nuking the library).
SUPERNET_EXPORT_PROTO_VERSION = 1

_RFNN_ROOT = Path(__file__).resolve().parents[1]

# Modules whose source shapes the cached graph construction.  Scoring is
# deliberately absent: it always runs live on the current code.
# ``architecture_search.py`` is intentionally NOT here as a whole file:
# it mixes construction (injectors) with orchestration / scoring code
# whose edits must not invalidate an 11-hour library build.  Its
# construction part is hashed function-by-function below.
_CODE_FINGERPRINT_FILES = (
    _RFNN_ROOT / "search" / "stage_hybrid.py",
    _RFNN_ROOT / "search" / "compose.py",
    _RFNN_ROOT / "search" / "spec.py",
    _RFNN_ROOT / "search" / "physics_consistency.py",
    _RFNN_ROOT / "components" / "factory.py",
    _RFNN_ROOT / "components" / "schema.py",
    _RFNN_ROOT / "composer" / "graph_legalize.py",
    _RFNN_ROOT / "nodes" / "loop_motif.py",
    _RFNN_ROOT / "io" / "flow_graph.py",
)

_ARCH_SEARCH_PATH = _RFNN_ROOT / "search" / "architecture_search.py"

# The deterministic injector entry points.  Their transitive in-module
# callee closure (plus referenced module-level constants) is what gets
# hashed from architecture_search.py.
_INJECTOR_ROOT_FUNCS = (
    "_stage_hybrid_closed_loop_mixer_injected_graphs",
    "_stage_hybrid_discrete_pll_injected_graphs",
    "_stage_hybrid_high_pfd_ref_graphs",
    "_stage_hybrid_xo_comb_direct_injected_graphs",
    "_stage_hybrid_comb_dds_offset_injected_graphs",
    "_stage_hybrid_composed_graphs",
    "_stage_hybrid_coherent_array_graphs",
    "_stage_hybrid_heterodyne_injected_graphs",
)


def _construction_source_of_arch_search(src: str) -> str:
    """Source text of the injector functions + their in-module callee
    closure + referenced module-level constants.

    Editing any of that construction code changes the fingerprint (and
    kills stale cache entries); editing orchestration, scoring, caching
    or evolution code in the same file does not.
    """
    import ast

    tree = ast.parse(src)
    funcs: dict[str, Any] = {}
    consts: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs[node.name] = node
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    consts[tgt.id] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(
                node.target, ast.Name):
            consts[node.target.id] = node

    wanted_funcs: set[str] = set()
    wanted_consts: set[str] = set()
    stack = [n for n in _INJECTOR_ROOT_FUNCS if n in funcs]
    while stack:
        name = stack.pop()
        if name in wanted_funcs:
            continue
        wanted_funcs.add(name)
        for sub in ast.walk(funcs[name]):
            if isinstance(sub, ast.Name):
                if sub.id in funcs and sub.id not in wanted_funcs:
                    stack.append(sub.id)
                elif sub.id in consts:
                    wanted_consts.add(sub.id)

    parts: list[str] = []
    for name in sorted(wanted_consts):
        parts.append(ast.get_source_segment(src, consts[name]) or name)
    for name in sorted(wanted_funcs):
        parts.append(ast.get_source_segment(src, funcs[name]) or name)
    return "\n".join(parts)


def _arch_search_fingerprint() -> str:
    """Function-level construction hash of architecture_search.py."""
    try:
        st = _ARCH_SEARCH_PATH.stat()
        snapshot = (str(_ARCH_SEARCH_PATH), st.st_mtime_ns, st.st_size)
    except OSError:
        snapshot = (str(_ARCH_SEARCH_PATH), -1, -1)
    memo = _fp_memo.get("arch_search")
    if memo is not None and memo[0] == (snapshot,):
        return memo[1]
    try:
        src = _ARCH_SEARCH_PATH.read_text(encoding="utf-8")
        text = _construction_source_of_arch_search(src)
        if not text:
            raise ValueError("no injector functions found")
    except Exception:  # noqa: BLE001
        # Conservative fallback: whole-file hash (over-invalidates,
        # never under-invalidates).
        try:
            text = _ARCH_SEARCH_PATH.read_text(encoding="utf-8")
        except OSError:
            text = "<unreadable>"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    _fp_memo["arch_search"] = ((snapshot,), digest)
    return digest

# Spec fields the graph-construction phases actually read (verified by
# scanning every ``_stage_hybrid_*_graphs`` injector plus
# ``stage_hybrid.py``): carrier / reference frequencies, the jitter
# band (three injectors pick loop bandwidths from it) and lambda_phys
# (feeds the training loss).  Scoring-side fields -- jitter/spur
# targets, weights, tolerance, pn mask, switching, top_k -- are
# deliberately excluded: scoring always runs live, so changing them
# must NOT invalidate construction caches.  If construction code ever
# starts reading a new field, the code fingerprint above changes and
# every stale entry dies with it.
_CONSTRUCTION_SPEC_FIELDS = (
    "f_carrier_hz",
    "f_xo_hz",
    "f_carrier_min_hz",
    "f_carrier_max_hz",
    "jitter_band_hz",
    "lambda_phys",
)


def construction_spec_projection(spec_dict: dict[str, Any]) -> dict[str, Any]:
    """Reduce a full spec dict to the construction-relevant fields."""
    return {k: spec_dict[k] for k in _CONSTRUCTION_SPEC_FIELDS
            if k in spec_dict}

_LIBRARY_DIR = _RFNN_ROOT / "components" / "library"

# fingerprint memo: tag -> (stat snapshot, digest).  The stat scan is
# cheap and re-hashes only when an mtime/size actually changed, so a
# long-running server picks up YAML edits without a restart.
_fp_memo: dict[str, tuple[tuple, str]] = {}


def cache_enabled() -> bool:
    return os.environ.get("RFNN_FAST_CACHE", "1").strip() != "0"


def cache_root() -> Path:
    env = os.environ.get("RFNN_CACHE_DIR", "").strip()
    return Path(env) if env else Path("scheme-json") / "cache"


def _max_files_per_kind() -> int:
    try:
        return max(8, int(os.environ.get("RFNN_CACHE_MAX_FILES", "512")))
    except ValueError:
        return 512


def _fingerprint_paths(tag: str, paths: list[Path]) -> str:
    stats = []
    for p in sorted(paths, key=str):
        try:
            st = p.stat()
            stats.append((str(p), st.st_mtime_ns, st.st_size))
        except OSError:
            stats.append((str(p), -1, -1))
    snapshot = tuple(stats)
    memo = _fp_memo.get(tag)
    if memo is not None and memo[0] == snapshot:
        return memo[1]
    h = hashlib.sha256()
    for pstr, mtime, size in snapshot:
        h.update(pstr.encode("utf-8", "replace"))
        if mtime < 0:
            h.update(b"<missing>")
            continue
        try:
            h.update(Path(pstr).read_bytes())
        except OSError:
            h.update(b"<unreadable>")
    digest = h.hexdigest()
    _fp_memo[tag] = (snapshot, digest)
    return digest


def library_fingerprint(library_dir: Path | None = None) -> str:
    """Content hash of every component YAML (datasheet models)."""
    root = library_dir if library_dir is not None else _LIBRARY_DIR
    try:
        paths = list(root.rglob("*.yaml"))
    except OSError:
        paths = []
    return _fingerprint_paths(f"library:{root}", paths)


def code_fingerprint() -> str:
    """Source hash of the graph-construction code.

    Whole-file hashes for the pure-construction modules, a
    function-closure hash for architecture_search.py (see
    :func:`_construction_source_of_arch_search`), plus the manual
    supernet export protocol version.
    """
    file_part = _fingerprint_paths("code", list(_CODE_FINGERPRINT_FILES))
    blob = (f"{file_part}|{_arch_search_fingerprint()}"
            f"|proto{SUPERNET_EXPORT_PROTO_VERSION}")
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def make_key(kind: str, spec_dict: dict[str, Any],
             params: dict[str, Any]) -> str:
    """Full cache key: spec + params + library + code + schema version.

    Every ingredient the adversarial review demanded is in here; a
    partial key (e.g. YAML-only) would silently replay stale graphs
    after a code fix.
    """
    blob = json.dumps(
        {
            "schema": CACHE_SCHEMA_VERSION,
            "kind": kind,
            "spec": spec_dict,
            "params": params,
            "library": library_fingerprint(),
            "code": code_fingerprint(),
        },
        sort_keys=True, default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _entry_path(kind: str, key: str) -> Path:
    return cache_root() / kind / f"{key}.json"


def _meta_path(kind: str, key: str) -> Path:
    return cache_root() / kind / f"{key}.meta.json"


def load(kind: str, key: str) -> dict[str, Any] | None:
    """Return the cached payload or ``None`` (any failure is a miss)."""
    path = _entry_path(kind, key)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    try:  # LRU touch so eviction drops cold entries first
        os.utime(path)
    except OSError:
        pass
    return payload


def _atomic_write(path: Path, blob: str) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(blob)
        os.replace(tmp_name, path)
    except OSError:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def store(kind: str, key: str, payload: dict[str, Any],
          meta: dict[str, Any] | None = None) -> None:
    """Atomically persist ``payload``; never raises into the search.

    ``meta`` (optional, tiny) is written to a ``<key>.meta.json``
    sidecar.  The M2 near-neighbour lookup scans only these sidecars to
    discover which library frequencies exist, then recomputes the exact
    donor key itself -- so the fingerprint discipline of :func:`make_key`
    is inherited for free and stale donors can never match.
    """
    path = _entry_path(kind, key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(path, json.dumps(payload, ensure_ascii=False))
        if meta is not None:
            _atomic_write(_meta_path(kind, key),
                          json.dumps(meta, ensure_ascii=False))
        _evict(path.parent)
    except (OSError, TypeError, ValueError):
        # Cache trouble must never break a search run.
        pass


def list_meta(kind: str) -> list[dict[str, Any]]:
    """All meta sidecars of a kind (for near-neighbour discovery)."""
    kind_dir = cache_root() / kind
    out: list[dict[str, Any]] = []
    try:
        metas = list(kind_dir.glob("*.meta.json"))
    except OSError:
        return out
    for p in metas:
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(m, dict):
            out.append(m)
    return out


def _evict(kind_dir: Path) -> None:
    """Drop the oldest entries beyond the per-kind cap (LRU by mtime)."""
    try:
        entries = [p for p in kind_dir.iterdir()
                   if p.suffix == ".json" and not p.name.endswith(".meta.json")]
    except OSError:
        return
    cap = _max_files_per_kind()
    if len(entries) <= cap:
        return
    entries.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0)
    for p in entries[: len(entries) - cap]:
        try:
            p.unlink()
        except OSError:
            pass
        meta = p.with_name(p.stem + ".meta.json")
        try:
            meta.unlink()
        except OSError:
            pass
