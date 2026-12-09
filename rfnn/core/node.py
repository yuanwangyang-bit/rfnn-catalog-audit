"""RFNode: abstract base for all differentiable RF building blocks.

Subclasses (LoopFilter, LeesonVCO, Divider, ...) live under :mod:`rfnn.nodes` and
must implement :meth:`forward` (operating on a :class:`SpectrumObject`) and
:meth:`physical_loss` (returning a scalar penalty for constraint violations).

Two design rules from Guide v2 搂3.2 are enforced here:

1. **Device is decided by the caller**, never by ``__init__``. Subclasses must
   not call ``self.to('cuda')`` inside their constructors.
2. **Hard parameter clamping is forbidden** because it kills gradients. Use
   :meth:`RFNode.soft_bound` to map an unconstrained parameter into a finite
   physical range while preserving smooth gradients.
"""

from __future__ import annotations

import abc
from typing import Any, ClassVar

import torch
from torch import nn

from rfnn.core.schema import NodeSpec
from rfnn.core.spectrum import SpectrumObject


class RFNode(nn.Module, abc.ABC):
    """Abstract base class for all RF nodes.

    Subclasses must implement :meth:`forward` and :meth:`physical_loss`.

    M6 additions:

    * :attr:`NODE_SPEC` 鈥?class-level :class:`~rfnn.io.schema.NodeSpec` that
      declares ports, parameters (engineering units, log-scale, ranges) and
      a one-line description. The default is an empty spec; concrete nodes
      override it.
    * :meth:`to_dict` / :meth:`from_dict` 鈥?JSON-friendly serialisation
      driven by :attr:`NODE_SPEC`. Subclasses get a sensible default
      implementation that reads the *physical* (post-soft-bound) values
      from properties named after each :class:`~rfnn.io.schema.ParamSpec`,
      and reconstructs the node by passing those values back through the
      constructor (kwarg name ``<param>_init`` or ``<param>``).
    """

    # Class-level metadata 鈥?overridden by every concrete subclass.
    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="RFNode",
        category="composer",
        description="abstract base",
    )

    def __init__(self) -> None:
        super().__init__()

    # ----------------------------------------------------------- abstract

    @abc.abstractmethod
    def forward(self, spec: SpectrumObject) -> SpectrumObject:  # noqa: D401
        """Process the input spectrum and return a new :class:`SpectrumObject`.

        Implementations must be **pure** with respect to ``spec`` (return a new
        object, do not mutate).
        """
        raise NotImplementedError  # pragma: no cover

    @abc.abstractmethod
    def physical_loss(self) -> torch.Tensor:
        """Return a scalar penalty for any violation of physical / engineering
        constraints (e.g. negative components, phase-margin under 45 deg).

        Should return a 0-D tensor on the same device/dtype as the node's
        parameters. Return ``torch.zeros(())`` if the node has no constraints.
        """
        raise NotImplementedError  # pragma: no cover

    # ----------------------------------------------------------- helpers

    @staticmethod
    def soft_bound(p: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        """Map an unconstrained parameter ``p`` to the open interval ``(lo, hi)``.

        Uses ``lo + (hi - lo) * sigmoid(p)``. Gradients stay finite everywhere,
        unlike ``clamp`` which kills them at the boundary.
        """
        if hi <= lo:
            raise ValueError(f"require hi > lo, got lo={lo}, hi={hi}")
        return lo + (hi - lo) * torch.sigmoid(p)

    @staticmethod
    def soft_bound_log(p: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        """Soft bound in *log* space, ideal for component values that span many
        decades (e.g. C from 1 pF to 10 uF).

        Returns a value in ``(lo, hi)`` with log-uniform sensitivity to ``p``.
        """
        if lo <= 0 or hi <= lo:
            raise ValueError(f"require 0 < lo < hi, got lo={lo}, hi={hi}")
        log_lo = torch.log(torch.as_tensor(lo, dtype=p.dtype, device=p.device))
        log_hi = torch.log(torch.as_tensor(hi, dtype=p.dtype, device=p.device))
        return torch.exp(log_lo + (log_hi - log_lo) * torch.sigmoid(p))

    # ----------------------------------------------------------- niceties

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return f"params={self.num_parameters()}"

    # ------------------------------------------------------- serialisation

    @staticmethod
    def _scalar(t: torch.Tensor) -> float:
        """Return a Python ``float`` from a 0-D or batched tensor (mean of batch)."""
        with torch.no_grad():
            return float(t.detach().reshape(-1).float().mean().item())

    def get_param_value(self, name: str) -> float:
        """Return the *physical* (post soft-bound) value of a declared parameter.

        Looks up an attribute named ``name`` on ``self`` (commonly a
        ``@property`` that applies :meth:`soft_bound_log`) and reduces it
        to a scalar. Subclasses can override for parameters that aren't
        directly exposed as a like-named property.
        """
        attr = getattr(self, name, None)
        if attr is None:
            raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")
        if isinstance(attr, torch.Tensor):
            return self._scalar(attr)
        if isinstance(attr, (int, float)):
            return float(attr)
        raise TypeError(
            f"{type(self).__name__}.{name} must be a Tensor, int or float; "
            f"got {type(attr).__name__}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise current parameter values to a JSON-friendly dict.

        Default implementation walks ``NODE_SPEC.params`` and grabs each
        physical value via :meth:`get_param_value`. The returned dict is
        round-trippable through :meth:`from_dict`.
        """
        spec = type(self).NODE_SPEC
        params: dict[str, float] = {}
        for ps in spec.params:
            params[ps.name] = self.get_param_value(ps.name)
        return {
            "type": spec.type_name,
            "params": params,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], **extra_kwargs: Any) -> RFNode:
        """Rebuild a node from a serialised dict.

        Default implementation maps each declared :class:`ParamSpec` to a
        constructor kwarg. The kwarg name is whichever of
        ``"{name}"``, ``"{name}_init"``, ``"{name}_hz"``, ``"{name}_db"``
        the constructor accepts (we inspect the signature). Unknown
        parameters are dropped silently 鈥?this lets new optional kwargs
        be added without breaking old JSON files.
        """
        import inspect

        spec = cls.NODE_SPEC
        if data.get("type") not in (spec.type_name, None):
            raise ValueError(
                f"type mismatch: dict says {data.get('type')!r}, "
                f"class is {spec.type_name!r}"
            )
        params: dict[str, float] = dict(data.get("params", {}))
        sig = inspect.signature(cls.__init__)
        accepted = set(sig.parameters.keys()) - {"self"}
        kwargs: dict[str, Any] = dict(extra_kwargs)
        for name, value in params.items():
            base_variants = (name, name.lower(), name.upper())
            suffix_variants = ("", "_init", "_hz", "_db", "_dbc_hz", "_a_per_rad",
                               "_per_v", "_v_per_v", "_loss_db", "_db_per_order")
            matched = False
            for base in base_variants:
                for suffix in suffix_variants:
                    candidate = f"{base}{suffix}"
                    if candidate in accepted and candidate not in kwargs:
                        kwargs[candidate] = value
                        matched = True
                        break
                if matched:
                    break
        return cls(**kwargs)
