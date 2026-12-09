"""Catalog-only rerun for the MWTL letter.

C1 drops abstract operators and clocks a DDS from the upstream carrier,
using the part's Nyquist fraction. R1--R3 and R4 are counted separately.
C2 reruns the templated ranking on the integer-N model with MASH off at
zero fraction. Ku-band cases use the same 100 MHz reference as the
LMX2820 board.

Writes under benchmark_mwcl/catalog_audit/ and does not touch route_a/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_mwcl import _rows_from_result, write_csv  # noqa: E402
from rfnn.search import DesignSpec, run_architecture_search  # noqa: E402

OUT = ROOT / "benchmark_mwcl" / "catalog_audit"


def _spec(f_hz: float, jitter_s: float) -> DesignSpec:
    return DesignSpec(
        f_carrier_hz=f_hz,
        f_xo_hz=100e6,
        jitter_seconds_target=jitter_s,
        max_spur_dbc_target=-65.0,
        top_k=8,
    )


def _split_rules(rows, spec):
    """The legacy column folds R4 into the engineer flag. Keep both."""
    for row in rows:
        reason = str(row.get("engineer_reason") or "")
        row["r4_carrier_oob"] = reason == "carrier_oob" or (
            abs(float(row["carrier_mismatch_frac"])) > 0.05
        )
        row["r123"] = bool(row["engineer_violation"]) and not row["r4_carrier_oob"]
        if reason.startswith("R"):
            row["r123"] = True
    return rows


def _export_errors(result) -> list[str]:
    """Score/export exceptions swallowed by the open-DAG harvester."""
    logs = result.mode_logs or {}
    found: list[str] = []
    for hist in logs.get("histories") or []:
        if not isinstance(hist, dict):
            continue
        seed = hist.get("seed")
        for key in ("argmax_error", "sample_error", "error"):
            if hist.get(key):
                found.append(
                    f"seed={seed} sample={hist.get('sample_idx')} "
                    f"{key}={hist[key]}"
                )
    for reason in logs.get("skip_reasons") or []:
        found.append(str(reason))
    return found


def _run(case_id, mode, spec, *, seed, n_steps, catalog_only):
    print(
        f"[{case_id}] mode={mode} catalog_only={catalog_only} "
        f"f={spec.f_carrier_hz:.3e} seed={seed} steps={n_steps}",
        flush=True,
    )
    result = run_architecture_search(
        spec,
        mode=mode,
        use_real_parts=catalog_only or mode == "open_dag",
        catalog_only=catalog_only,
        n_steps=n_steps,
        seed=seed,
        resolution=128,
        open_dag_n_seeds=1,
        open_dag_n_samples_per_seed=3,
    )
    rows = _rows_from_result(case_id, mode, spec, result, run_seed=seed)
    _split_rules(rows, spec)
    errors = _export_errors(result)
    if errors:
        print(f"  export errors ({len(errors)}):", flush=True)
        for err in errors[:8]:
            print(f"    {err}", flush=True)
    if not rows:
        print(
            "  no exported row: "
            f"evaluated={len(result.all_evaluated)} "
            f"pareto={len(result.pareto)} top={len(result.top)} "
            f"fallback={bool((result.mode_logs or {}).get('fallback_used'))}",
            flush=True,
        )
    for row in rows:
        print(
            f"  rank {row['rank']}: {row['topology_signature'][:90]}  "
            f"J={row['jitter_ps']:.3f} ps  "
            f"S={row['max_spur_dbc']:.1f}  "
            f"BOM=${row['bom_cost_usd']:.0f}"
            f"{' incomplete' if row.get('bom_price_incomplete') else ''}  "
            f"in_band={not row['r4_carrier_oob']}  r123={row['r123']}",
            flush=True,
        )
    return rows


def main() -> None:
    import argparse
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(OUT),
        help="CSV directory. Default keeps the first catalog audit.",
    )
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument(
        "--cases",
        default="C1,C2,Ku10,Ku14",
        help="Comma-separated subset. C2 stays the templated 15 GHz check.",
    )
    parser.add_argument(
        "--seeds",
        default="42,43,44,45,46",
        help="Comma-separated seeds for C1, Ku10, and Ku14.",
    )
    args = parser.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    cases = {c.strip() for c in args.cases.split(",") if c.strip()}
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    rows = []
    if "C1" in cases:
        c1 = _spec(2.4e9, 200e-15)
        for seed in seeds:
            rows.extend(_run(
                "C1", "open_dag", c1, seed=seed, n_steps=args.steps, catalog_only=True,
            ))
    if "C2" in cases:
        c2 = _spec(15.0e9, 500e-15)
        rows.extend(_run(
            "C2", "templated", c2, seed=42, n_steps=1, catalog_only=False,
        ))
    for f_hz, name in ((10.0e9, "Ku10"), (14.0e9, "Ku14"), (40.0e9, "Mm40")):
        if name not in cases:
            continue
        for seed in seeds:
            rows.extend(_run(
                name, "open_dag", _spec(f_hz, 500e-15),
                seed=seed, n_steps=args.steps, catalog_only=True,
            ))
    write_csv(rows, OUT / "results.csv")
    (OUT / "summary.json").write_text(
        json.dumps({"n_rows": len(rows)}, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {OUT / 'results.csv'}", flush=True)


if __name__ == "__main__":
    main()
