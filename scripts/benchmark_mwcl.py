"""MWCL paper benchmark: templated vs abstract vs real-parts architecture search.

Runs fixed design cases (C1 2.4 GHz, C2 15 GHz) across three baselines and
writes ``benchmark_mwcl/results.csv`` plus comparison figures.

Usage::

    python scripts/benchmark_mwcl.py --quick
    python scripts/benchmark_mwcl.py --n-steps 80 --out-dir benchmark_mwcl
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfnn.search import DesignSpec, run_architecture_search
from rfnn.search.scoring import bom_price_incomplete
from rfnn.search.architecture_search import ArchitectureSearchResult
from rfnn.search.eval_protocol import (
    _PLL_TYPES,
    _has_pll_like,
    _mult_factors,
    carrier_oob_severe,
    is_implausible_topology,
    meets_spec,
    violates_engineer_rules,
)
from rfnn.search.scoring import topology_signature

MWCL_CASES: dict[str, dict[str, float]] = {
    "C1": {
        "f_carrier_hz": 2.4e9,
        "f_xo_hz": 100e6,
        "jitter_seconds_target": 200e-15,
        "max_spur_dbc_target": -65.0,
    },
    "C2": {
        "f_carrier_hz": 15.0e9,
        "f_xo_hz": 100e6,
        "jitter_seconds_target": 500e-15,
        "max_spur_dbc_target": -65.0,
    },
}

BASELINES: dict[str, dict[str, Any]] = {
    "templated": {"mode": "templated", "use_real_parts": False},
    "abstract": {"mode": "open_dag", "use_real_parts": False},
    "real": {"mode": "open_dag", "use_real_parts": True},
    # Random search over the same constrained space: untrained super-net
    # (n_steps=0, uniform Gumbel samples), identical export/audit path.
    "random": {"mode": "open_dag", "use_real_parts": True, "n_steps": 0},
}

BASELINE_COLOURS = {
    "templated": "#1f77b4",
    "abstract": "#ff7f0e",
    "real": "#2ca02c",
}


@dataclass(frozen=True)
class RunConfig:
    seed: int
    n_steps: int
    resolution: int
    open_dag_n_seeds: int
    open_dag_n_samples_per_seed: int
    top_k: int = 5


def _build_spec(case_id: str, cfg: dict[str, float], *, top_k: int) -> DesignSpec:
    return DesignSpec(
        f_carrier_hz=float(cfg["f_carrier_hz"]),
        f_xo_hz=float(cfg["f_xo_hz"]),
        jitter_seconds_target=float(cfg["jitter_seconds_target"]),
        max_spur_dbc_target=float(cfg["max_spur_dbc_target"]),
        top_k=int(top_k),
    )


# meets_spec / violates_engineer_rules / is_implausible_topology now live
# in rfnn.search.eval_protocol (imported above) so library code and every
# benchmark script share one hard-evaluation protocol (plan §2.1).
_carrier_oob_severe = carrier_oob_severe


def run_one(
    case_id: str,
    baseline_id: str,
    spec: DesignSpec,
    run_cfg: RunConfig,
) -> ArchitectureSearchResult:
    bl = BASELINES[baseline_id]
    n_steps = int(bl.get("n_steps", run_cfg.n_steps))
    print(
        f"[{case_id}/{baseline_id}] mode={bl['mode']} "
        f"real_parts={bl['use_real_parts']} n_steps={n_steps} ...",
        flush=True,
    )
    kw: dict[str, Any] = {
        "mode": bl["mode"],
        "use_real_parts": bool(bl["use_real_parts"]),
        "n_steps": n_steps,
        "seed": run_cfg.seed,
        "resolution": run_cfg.resolution,
    }
    if bl["mode"] == "open_dag":
        kw["open_dag_n_seeds"] = run_cfg.open_dag_n_seeds
        kw["open_dag_n_samples_per_seed"] = run_cfg.open_dag_n_samples_per_seed
    result = run_architecture_search(spec, **kw)
    print(
        f"  done in {result.elapsed_s:.1f}s  evaluated={len(result.all_evaluated)} "
        f"pareto={len(result.pareto)} top={len(result.top)}",
        flush=True,
    )
    return result


def _rows_from_result(
    case_id: str,
    baseline_id: str,
    spec: DesignSpec,
    result: ArchitectureSearchResult,
    *,
    run_seed: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pool = result.top or result.pareto[: spec.top_k]
    for rank, score in enumerate(pool, start=1):
        sig = topology_signature(score.graph_dict)
        implausible, impl_reason = is_implausible_topology(
            score.graph_dict, spec, baseline=baseline_id,
        )
        engineer_viol, engineer_reason = violates_engineer_rules(
            score.graph_dict, spec,
        )
        if _carrier_oob_severe(score, spec):
            implausible = True
            impl_reason = impl_reason or "carrier_oob"
            engineer_viol = True
            engineer_reason = engineer_reason or "carrier_oob"
        rows.append({
            "case_id": case_id,
            "baseline": baseline_id,
            "run_seed": int(run_seed if run_seed is not None else 0),
            "rank": rank,
            "meets_spec": meets_spec(score, spec),
            "implausible": implausible,
            "implausible_reason": impl_reason,
            "engineer_violation": engineer_viol,
            "engineer_reason": engineer_reason,
            "topology_signature": sig,
            "name": score.name,
            "family": score.family,
            "jitter_ps": float(score.jitter_seconds) * 1e12,
            "max_spur_dbc": float(score.max_spur_dbc),
            "bom_cost_usd": float(score.bom_cost_usd),
            "bom_price_incomplete": bom_price_incomplete(score.graph_dict),
            "total_power_mw": float(score.total_power_mw),
            "real_parts_count": int(score.real_parts_count),
            "composite_score": float(score.composite_score),
            "f_carrier_actual_hz": float(score.f_carrier_actual),
            "carrier_mismatch_frac": float(score.carrier_mismatch),
            "search_elapsed_s": float(result.elapsed_s),
            "search_n_evaluated": len(result.all_evaluated),
            "search_n_pareto": len(result.pareto),
            "search_mode": result.mode,
            "fallback_used": bool(result.mode_logs.get("fallback_used", False)),
        })
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _aggregate_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["case_id"]), str(row["baseline"]))
        groups.setdefault(key, []).append(row)
    summary: list[dict[str, Any]] = []
    for (case_id, baseline), grp in sorted(groups.items()):
        n = len(grp)
        summary.append({
            "case_id": case_id,
            "baseline": baseline,
            "n_candidates": n,
            "spec_hit_rate": sum(1 for r in grp if r["meets_spec"]) / max(n, 1),
            "implausible_rate": sum(1 for r in grp if r["implausible"]) / max(n, 1),
            "engineer_violation_rate": sum(
                1 for r in grp if r.get("engineer_violation") in (True, "True")
            ) / max(n, 1),
            "best_jitter_ps": min(r["jitter_ps"] for r in grp),
            "median_bom_usd": sorted(r["bom_cost_usd"] for r in grp)[n // 2],
            "max_real_parts": max(r["real_parts_count"] for r in grp),
            "mean_elapsed_s": sum(r["search_elapsed_s"] for r in grp) / max(n, 1),
            "unique_topologies": len({r["topology_signature"] for r in grp}),
        })
    return summary


def plot_jitter_vs_bom(rows: list[dict[str, Any]], out_path: Path) -> None:
    cases = sorted({r["case_id"] for r in rows})
    if not cases:
        return
    fig, axes = plt.subplots(1, len(cases), figsize=(5.5 * len(cases), 4.5), squeeze=False)
    for ax, case_id in zip(axes.flat, cases, strict=True):
        sub = [r for r in rows if r["case_id"] == case_id]
        for baseline in ("templated", "abstract", "real"):
            pts = [r for r in sub if r["baseline"] == baseline]
            if not pts:
                continue
            xs = [r["bom_cost_usd"] for r in pts]
            ys = [r["jitter_ps"] for r in pts]
            ax.scatter(
                xs, ys,
                c=BASELINE_COLOURS.get(baseline, "#666"),
                label=baseline,
                alpha=0.85,
                s=55,
                edgecolors="white",
                linewidths=0.4,
            )
            for r in pts:
                if r["implausible"]:
                    ax.scatter(
                        [r["bom_cost_usd"]], [r["jitter_ps"]],
                        facecolors="none", edgecolors="red", s=120, linewidths=1.5,
                    )
        ax.set_xlabel("BOM cost (USD)")
        ax.set_ylabel("Integrated jitter (ps)")
        ax.set_title(f"Case {case_id}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("MWCL benchmark: jitter vs BOM (red ring = implausible)", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_baseline_bars(summary: list[dict[str, Any]], out_path: Path) -> None:
    if not summary:
        return
    cases = sorted({s["case_id"] for s in summary})
    baselines = ["templated", "abstract", "real"]
    x = list(range(len(baselines)))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for idx, case_id in enumerate(cases):
        offset = (idx - (len(cases) - 1) / 2) * width
        spec_rates = []
        impl_rates = []
        for bl in baselines:
            rec = next(
                (s for s in summary if s["case_id"] == case_id and s["baseline"] == bl),
                None,
            )
            spec_rates.append(rec["spec_hit_rate"] * 100 if rec else 0.0)
            impl_rates.append(rec["implausible_rate"] * 100 if rec else 0.0)
        axes[0].bar(
            [xi + offset for xi in x], spec_rates, width=width,
            label=f"{case_id} spec hit %",
        )
        axes[1].bar(
            [xi + offset for xi in x], impl_rates, width=width,
            label=f"{case_id} implausible %",
        )
    for ax, title, ylabel in (
        (axes[0], "Spec satisfaction rate", "Top-K candidates meeting spec (%)"),
        (axes[1], "Implausible topology rate", "Flagged implausible (%)"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(baselines)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Abstract vs real-parts architecture search", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MWCL architecture-search benchmark")
    p.add_argument("--out-dir", type=Path, default=Path("benchmark_mwcl"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-steps", type=int, default=None)
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--open-dag-seeds", type=int, default=None)
    p.add_argument("--open-dag-samples", type=int, default=None)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument(
        "--cases", type=str, default="C1,C2",
        help="Comma-separated case ids (default C1,C2)",
    )
    p.add_argument(
        "--baselines", type=str, default="templated,abstract,real",
        help="Comma-separated baseline ids",
    )
    p.add_argument(
        "--quick", action="store_true",
        help="Fast smoke settings (n_steps=50, 1 seed, 2 samples, resolution=128)",
    )
    return p.parse_args()


def _resolve_run_config(args: argparse.Namespace) -> RunConfig:
    if args.quick:
        return RunConfig(
            seed=args.seed,
            n_steps=args.n_steps if args.n_steps is not None else 50,
            resolution=args.resolution if args.resolution is not None else 128,
            open_dag_n_seeds=args.open_dag_seeds if args.open_dag_seeds is not None else 1,
            open_dag_n_samples_per_seed=(
                args.open_dag_samples if args.open_dag_samples is not None else 2
            ),
            top_k=args.top_k,
        )
    return RunConfig(
        seed=args.seed,
        n_steps=args.n_steps if args.n_steps is not None else 80,
        resolution=args.resolution if args.resolution is not None else 256,
        open_dag_n_seeds=args.open_dag_n_seeds if args.open_dag_seeds is not None else 2,
        open_dag_n_samples_per_seed=(
            args.open_dag_samples if args.open_dag_samples is not None else 4
        ),
        top_k=args.top_k,
    )


def main() -> None:
    args = parse_args()
    run_cfg = _resolve_run_config(args)
    case_ids = [c.strip() for c in args.cases.split(",") if c.strip()]
    baseline_ids = [b.strip() for b in args.baselines.split(",") if b.strip()]
    for cid in case_ids:
        if cid not in MWCL_CASES:
            raise SystemExit(f"Unknown case {cid!r}; expected one of {list(MWCL_CASES)}")
    for bid in baseline_ids:
        if bid not in BASELINES:
            raise SystemExit(f"Unknown baseline {bid!r}; expected one of {list(BASELINES)}")

    out_dir = args.out_dir
    all_rows: list[dict[str, Any]] = []
    raw_runs: list[dict[str, Any]] = []

    print(
        f"MWCL benchmark  seed={run_cfg.seed}  n_steps={run_cfg.n_steps}  "
        f"cases={case_ids}  baselines={baseline_ids}",
        flush=True,
    )

    for case_id in case_ids:
        spec = _build_spec(case_id, MWCL_CASES[case_id], top_k=run_cfg.top_k)
        for baseline_id in baseline_ids:
            result = run_one(case_id, baseline_id, spec, run_cfg)
            rows = _rows_from_result(case_id, baseline_id, spec, result)
            all_rows.extend(rows)
            raw_runs.append({
                "case_id": case_id,
                "baseline": baseline_id,
                "elapsed_s": result.elapsed_s,
                "n_evaluated": len(result.all_evaluated),
                "n_pareto": len(result.pareto),
                "mode_logs": result.mode_logs,
            })

    csv_path = out_dir / "results.csv"
    write_csv(all_rows, csv_path)
    summary = _aggregate_summary(all_rows)
    summary_path = out_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {"run_config": run_cfg.__dict__, "summary": summary, "runs": raw_runs},
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_jitter_vs_bom(all_rows, out_dir / "jitter_vs_bom.png")
    plot_baseline_bars(summary, out_dir / "baseline_comparison.png")

    print(f"\nWrote {csv_path.resolve()}")
    print(f"Wrote {summary_path.resolve()}")
    print(f"Figures in {out_dir.resolve()}")
    print("\nSummary:")
    for s in summary:
        print(
            f"  {s['case_id']}/{s['baseline']}: "
            f"spec_hit={s['spec_hit_rate'] * 100:.0f}%  "
            f"implausible={s['implausible_rate'] * 100:.0f}%  "
            f"topologies={s['unique_topologies']}"
        )


if __name__ == "__main__":
    main()
