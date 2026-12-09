"""Loss functions for RF-NN regression and optimisation.

* M2: dB-domain anchor regression against datasheet baselines.
* M4: PN mask hinge, spur LogSumExp, integrated jitter, total combinator.
"""

from rfnn.losses.anchor import db_anchor_errors, db_anchor_loss
from rfnn.losses.jitter import (
    F_INT_HIGH,
    F_INT_LOW,
    integrated_jitter_loss,
    integrated_jitter_seconds,
)
from rfnn.losses.mask import build_mask_from_breakpoints, pn_mask_hinge_loss
from rfnn.losses.spur import (
    anneal_temperature,
    spur_logsumexp_loss,
    spur_mask_hinge_loss,
)
from rfnn.losses.total import LossNormStats, total_loss, update_lagrangian

__all__ = [
    "F_INT_HIGH",
    "F_INT_LOW",
    "LossNormStats",
    "anneal_temperature",
    "build_mask_from_breakpoints",
    "db_anchor_errors",
    "db_anchor_loss",
    "integrated_jitter_loss",
    "integrated_jitter_seconds",
    "pn_mask_hinge_loss",
    "spur_logsumexp_loss",
    "spur_mask_hinge_loss",
    "total_loss",
    "update_lagrangian",
]
