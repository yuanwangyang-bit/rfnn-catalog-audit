"""Stage-Hybrid *without* gradients (TA2 method 6, plan §4.2).

Same search space (identical supernet construction, including the
warm-start alpha biases), same carrier injection and the same
deterministic injected graphs as the gradient method -- but the alpha
logits are never updated.  Candidates are drawn by categorical sampling
from the *initial* alpha distribution.  Comparing this against
Stage-Hybrid isolates the contribution of the bilevel gradient descent
from the contribution of warm-starts + deterministic injections
(plan §9.2 方案 C judgement input).
"""

from __future__ import annotations

from typing import Any

import torch

from rfnn.search.baselines.base import HardEvaluator, SearchMethod
from rfnn.search.spec import DesignSpec
from rfnn.search.stage_hybrid import StageHybridSuperNet


def _deterministic_injected_graphs(
    spec: DesignSpec,
) -> list[tuple[dict[str, Any], dict[str, Any], str]]:
    """Same deterministic injector set the stage_hybrid orchestrator uses
    (real-parts mode).  Returns ``(graph_dict, knobs, source)`` tuples."""
    from rfnn.search import architecture_search as archs

    out: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    injectors = (
        ("closed_loop_mixer",
         lambda: archs._stage_hybrid_closed_loop_mixer_injected_graphs(
             spec, k=16)),
        ("discrete_pll",
         lambda: archs._stage_hybrid_discrete_pll_injected_graphs(spec, k=4)),
        ("high_pfd_ref",
         lambda: archs._stage_hybrid_high_pfd_ref_graphs(spec, k=6)),
        ("xo_comb_direct",
         lambda: archs._stage_hybrid_xo_comb_direct_injected_graphs(
             spec, k=3)),
        ("comb_dds_offset",
         lambda: archs._stage_hybrid_comb_dds_offset_injected_graphs(
             spec, k=6)),
        ("composed",
         lambda: archs._stage_hybrid_composed_graphs(spec, k=14)),
        ("heterodyne",
         lambda: archs._stage_hybrid_heterodyne_injected_graphs(spec, k=8)),
    )
    for source, fn in injectors:
        try:
            for g, knobs in fn():
                out.append((g, knobs, source))
        except Exception:  # noqa: BLE001
            continue
    return out


class NoGradientStageHybrid(SearchMethod):
    name = "no_gradient"

    def __init__(
        self,
        *,
        resolution: int = 128,
        case_id: str = "",
        use_real_parts: bool = False,
        enable_deterministic_injections: bool = True,
        k_carrier_inject: int = 4,
        sample_temperature: float = 1.0,
    ) -> None:
        super().__init__(resolution=resolution, case_id=case_id)
        self.use_real_parts = bool(use_real_parts)
        self.enable_deterministic_injections = bool(
            enable_deterministic_injections
        )
        self.k_carrier_inject = int(k_carrier_inject)
        self.sample_temperature = float(sample_temperature)

    def _search(
        self,
        spec: DesignSpec,
        evaluator: HardEvaluator,
        seed: int,
    ) -> dict[str, Any]:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            net = StageHybridSuperNet(
                spec, use_real_parts=self.use_real_parts,
            )
        gen = torch.Generator().manual_seed(int(seed))
        n_injected = 0
        n_sampled = 0
        seen: set[str] = set()

        # (a) warm-start argmax (zero training).
        if not evaluator.exhausted:
            try:
                with torch.no_grad():
                    g = net.export_flow_graph()
                evaluator.evaluate_graph(
                    g, name="no_grad:argmax", family="no_gradient",
                    key_knobs={"source": "warmstart_argmax"},
                )
            except Exception as exc:  # noqa: BLE001
                evaluator.failures.append({
                    "candidate": "no_grad:argmax",
                    "family": "no_gradient",
                    "error": f"{type(exc).__name__}: {exc}",
                    "eval_index": evaluator.n_hard_evaluated,
                })

        # (b) carrier injection -- same mechanism as the gradient method.
        if not evaluator.exhausted:
            try:
                with torch.no_grad():
                    graphs = net.export_carrier_injected_topk(
                        k=self.k_carrier_inject,
                    )
            except Exception:  # noqa: BLE001
                graphs = []
            for j, g in enumerate(graphs):
                if evaluator.exhausted:
                    break
                evaluator.evaluate_graph(
                    g, name=f"no_grad:inject{j}", family="no_gradient",
                    key_knobs={"source": "carrier_inject", "rank": j},
                )

        # (c) deterministic injections (real-parts mode only -- mirrors
        # the orchestrator's gating).
        if (
            self.use_real_parts
            and self.enable_deterministic_injections
            and not evaluator.exhausted
        ):
            for g, knobs, source in _deterministic_injected_graphs(spec):
                if evaluator.exhausted:
                    break
                n_injected += 1
                evaluator.evaluate_graph(
                    g, name=f"no_grad:{source}:{n_injected}",
                    family="no_gradient",
                    key_knobs={"source": source, **dict(knobs)},
                )

        # (d) fill the remaining budget with categorical samples from the
        # UNTRAINED alpha distribution (warm-start biases included).
        attempts = 0
        max_attempts = int(evaluator.budget.n_hard_evals) * 50
        while not evaluator.exhausted and attempts < max_attempts:
            attempts += 1
            try:
                with torch.no_grad():
                    g = net.sample_and_export(
                        gen, temperature=self.sample_temperature,
                    )
            except Exception as exc:  # noqa: BLE001
                evaluator.failures.append({
                    "candidate": f"no_grad:sample{n_sampled}",
                    "family": "no_gradient",
                    "error": f"{type(exc).__name__}: {exc}",
                    "eval_index": evaluator.n_hard_evaluated,
                })
                continue
            sig = "|".join(
                f"{n.type}:{sorted(n.params.items())}" for n in g.nodes
            )
            if sig in seen:
                continue
            seen.add(sig)
            n_sampled += 1
            evaluator.evaluate_graph(
                g, name=f"no_grad:sample{n_sampled}", family="no_gradient",
                key_knobs={"source": "alpha0_sample"},
            )
        return {
            "n_forward": 0,
            "n_backward": 0,
            "method_config": {
                "use_real_parts": self.use_real_parts,
                "enable_deterministic_injections":
                    self.enable_deterministic_injections,
                "k_carrier_inject": self.k_carrier_inject,
                "sample_temperature": self.sample_temperature,
                "n_injected_graphs": n_injected,
                "n_alpha0_samples": n_sampled,
            },
        }
