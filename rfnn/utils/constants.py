"""Physical constants used by the RF noise models.

Values from CODATA 2018 (used by scipy.constants). We hardcode them rather than
pulling scipy in for a 4-line lookup, and to keep the rfnn package importable
without scipy at runtime.
"""

from __future__ import annotations

K_BOLTZMANN: float = 1.380_649e-23
"""Boltzmann constant in J/K."""

T0_KELVIN: float = 290.0
"""Reference temperature for noise calculations (IEEE std, ~17 degC)."""

KT_J: float = K_BOLTZMANN * T0_KELVIN
"""kT product at T0 in joules (~ 4.003e-21 J)."""

FOUR_KT_J: float = 4.0 * KT_J
"""4 kT product, factor that appears in resistor thermal noise 4 k T R."""
