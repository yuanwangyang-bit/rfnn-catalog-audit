"""Frozen research cases for the G0 baseline freeze (research plan §3).

A *research case* is a :class:`~rfnn.search.spec.DesignSpec` frozen to a
JSON file under ``configs/research_cases/`` together with:

- ``spec_hash``: sha256 over the canonical spec JSON, so any silent drift
  of the spec is detected at load time;
- ``search_space_version``: version tag of the discrete search space the
  case was frozen against;
- ``budgets``: the short/normal/long budget tiers expressed on the primary
  budget axis (number of *hard* discrete-candidate evaluations,
  ``n_hard_evaluated`` -- see plan §2.2);
- ``status``: ``"frozen"`` (usable for formal comparisons) or
  ``"candidate"`` (new case, not yet validated; formal experiments must
  degrade to frozen cases per plan §9.1).

The historical C1/C2 definitions in ``scripts/benchmark_mwcl.py``
(``MWCL_CASES``) are intentionally left untouched and serve as a
cross-check for the frozen files.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rfnn.search.spec import DesignSpec

#: Version tag for the discrete search space (Stage-Hybrid slot encoding,
#: op pools, injection set).  Bump whenever the encoding changes so old
#: frozen results cannot be silently compared against a different space.
SEARCH_SPACE_VERSION = "sh-slots-v1"

#: Default location of the frozen case files.
DEFAULT_CASES_DIR = (
    Path(__file__).resolve().parents[2] / "configs" / "research_cases"
)

#: Budget tiers on the primary axis (hard evaluations of discrete
#: candidates).  Frozen at G0 time; per-case files may override.
DEFAULT_BUDGETS: dict[str, int] = {"short": 50, "normal": 150, "long": 400}


def canonical_spec_json(spec_dict: dict[str, Any]) -> str:
    """Deterministic JSON serialisation used for hashing."""
    return json.dumps(spec_dict, sort_keys=True, separators=(",", ":"))


def compute_spec_hash(spec_dict: dict[str, Any]) -> str:
    """sha256 hex digest over the canonical spec JSON."""
    return hashlib.sha256(
        canonical_spec_json(spec_dict).encode("utf-8")
    ).hexdigest()


@dataclass
class ResearchCase:
    """A frozen (or candidate) design case loaded from JSON."""

    case_id: str
    spec: DesignSpec
    status: str = "candidate"           # "frozen" | "candidate"
    description: str = ""
    spec_hash: str = ""
    search_space_version: str = SEARCH_SPACE_VERSION
    budgets: dict[str, int] = field(
        default_factory=lambda: dict(DEFAULT_BUDGETS)
    )
    path: Path | None = None

    @property
    def is_frozen(self) -> bool:
        return self.status == "frozen"

    def budget(self, tier: str = "normal") -> int:
        """Hard-evaluation budget for a tier (short/normal/long)."""
        if tier not in self.budgets:
            raise KeyError(
                f"unknown budget tier {tier!r}; "
                f"expected one of {sorted(self.budgets)}"
            )
        return int(self.budgets[tier])

    def to_file_dict(self) -> dict[str, Any]:
        spec_dict = self.spec.to_dict()
        return {
            "case_id": self.case_id,
            "status": self.status,
            "description": self.description,
            "search_space_version": self.search_space_version,
            "budgets": {k: int(v) for k, v in self.budgets.items()},
            "spec_hash": compute_spec_hash(spec_dict),
            "spec": spec_dict,
        }


def write_case_file(case: ResearchCase, cases_dir: Path | None = None) -> Path:
    """Serialise a case (recomputing its spec hash) to JSON."""
    out_dir = Path(cases_dir) if cases_dir is not None else DEFAULT_CASES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{case.case_id}.json"
    path.write_text(
        json.dumps(case.to_file_dict(), indent=2) + "\n", encoding="utf-8"
    )
    return path


def list_research_cases(cases_dir: Path | None = None) -> list[str]:
    """Case ids available under the cases directory (sorted)."""
    d = Path(cases_dir) if cases_dir is not None else DEFAULT_CASES_DIR
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob("*.json"))


def load_research_case(
    case_id: str,
    cases_dir: Path | None = None,
    *,
    verify_hash: bool = True,
) -> ResearchCase:
    """Load a frozen case, verifying its spec hash.

    Raises
    ------
    FileNotFoundError
        If the case file does not exist.
    ValueError
        If ``verify_hash`` and the stored ``spec_hash`` does not match
        the sha256 of the stored spec (i.e. the file was hand-edited
        without re-freezing).
    """
    d = Path(cases_dir) if cases_dir is not None else DEFAULT_CASES_DIR
    path = d / f"{case_id}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"research case {case_id!r} not found at {path}; "
            f"available: {list_research_cases(d)}"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    spec_dict = data["spec"]
    stored_hash = str(data.get("spec_hash", ""))
    actual_hash = compute_spec_hash(spec_dict)
    if verify_hash and stored_hash and stored_hash != actual_hash:
        raise ValueError(
            f"spec_hash mismatch for case {case_id!r}: file says "
            f"{stored_hash[:12]}..., actual {actual_hash[:12]}...; "
            "the frozen spec was modified without re-freezing"
        )
    spec = DesignSpec.from_dict(spec_dict)
    budgets = {
        str(k): int(v)
        for k, v in (data.get("budgets") or DEFAULT_BUDGETS).items()
    }
    return ResearchCase(
        case_id=str(data.get("case_id", case_id)),
        spec=spec,
        status=str(data.get("status", "candidate")),
        description=str(data.get("description", "")),
        spec_hash=actual_hash,
        search_space_version=str(
            data.get("search_space_version", SEARCH_SPACE_VERSION)
        ),
        budgets=budgets,
        path=path,
    )


# --------------------------------------------------------------------------
# Canonical case definitions used to (re)generate the frozen files.
#
# C1/C2 mirror scripts/benchmark_mwcl.py::MWCL_CASES exactly (top_k=5).
# All six cases are status="frozen": C1/C2 at the original G0 freeze,
# C0/C3/C4/C5 after passing the G0 same-seed stability check (rel_diff
# 0.0, see benchmark_research/baseline_freeze/candidate_cases/).
# --------------------------------------------------------------------------

def build_canonical_cases() -> list[ResearchCase]:
    """Construct the canonical C0..C5 case set (plan §3)."""
    cases = [
        ResearchCase(
            case_id="C0",
            status="frozen",  # G0 stability check passed 2026-08-01
            description=(
                "Low-frequency DDS: 50 MHz output from a 100 MHz XO; "
                "single-step DDS should dominate (plan §3 C0)."
            ),
            spec=DesignSpec(
                f_carrier_hz=50.0e6,
                f_xo_hz=100.0e6,
                jitter_seconds_target=1.0e-12,
                max_spur_dbc_target=-60.0,
                top_k=5,
            ),
        ),
        ResearchCase(
            case_id="C1",
            status="frozen",
            description=(
                "MWCL case C1: 2.4 GHz carrier, 100 MHz XO, 200 fs RMS "
                "jitter, -65 dBc worst spur (mirrors "
                "scripts/benchmark_mwcl.py::MWCL_CASES['C1'])."
            ),
            spec=DesignSpec(
                f_carrier_hz=2.4e9,
                f_xo_hz=100.0e6,
                jitter_seconds_target=200.0e-15,
                max_spur_dbc_target=-65.0,
                top_k=5,
            ),
        ),
        ResearchCase(
            case_id="C2",
            status="frozen",
            description=(
                "MWCL case C2: 15 GHz carrier, 100 MHz XO, 500 fs RMS "
                "jitter, -65 dBc worst spur (mirrors "
                "scripts/benchmark_mwcl.py::MWCL_CASES['C2'])."
            ),
            spec=DesignSpec(
                f_carrier_hz=15.0e9,
                f_xo_hz=100.0e6,
                jitter_seconds_target=500.0e-15,
                max_spur_dbc_target=-65.0,
                top_k=5,
            ),
        ),
        ResearchCase(
            case_id="C3",
            status="frozen",  # G0 stability check passed 2026-08-01
            description=(
                "6 GHz heterodyne/PLL case: 100 MHz XO, 300 fs jitter, "
                "-60 dBc spur; offset/heterodyne loops become attractive "
                "(plan §3 C3)."
            ),
            spec=DesignSpec(
                f_carrier_hz=6.0e9,
                f_xo_hz=100.0e6,
                jitter_seconds_target=300.0e-15,
                max_spur_dbc_target=-60.0,
                top_k=5,
            ),
        ),
        ResearchCase(
            case_id="C4",
            status="frozen",  # G0 stability check passed 2026-08-01
            description=(
                "20 GHz mm-wave case from a 100 MHz XO (N=200): 600 fs "
                "jitter, -55 dBc spur; stresses multiplier/PLL choices "
                "(plan §3 C4)."
            ),
            spec=DesignSpec(
                f_carrier_hz=20.0e9,
                f_xo_hz=100.0e6,
                jitter_seconds_target=600.0e-15,
                max_spur_dbc_target=-55.0,
                top_k=5,
            ),
        ),
        ResearchCase(
            case_id="C5",
            status="frozen",  # G0 stability check passed 2026-08-01
            description=(
                "Band mode: 9.0-10.0 GHz output range from a 100 MHz XO, "
                "500 fs jitter, -60 dBc spur; exercises range-mode "
                "evaluation (plan §3 C5)."
            ),
            spec=DesignSpec(
                f_carrier_min_hz=9.0e9,
                f_carrier_max_hz=10.0e9,
                f_xo_hz=100.0e6,
                jitter_seconds_target=500.0e-15,
                max_spur_dbc_target=-60.0,
                top_k=5,
            ),
        ),
    ]
    return cases


def freeze_canonical_cases(cases_dir: Path | None = None) -> list[Path]:
    """Write all canonical case files (used once at G0 freeze time)."""
    return [write_case_file(c, cases_dir) for c in build_canonical_cases()]


def set_case_status(
    case_id: str,
    status: str,
    *,
    note: str = "",
    cases_dir: Path | None = None,
) -> Path:
    """Flip a case's status in its JSON file (e.g. candidate -> frozen
    after passing the G0 same-seed stability check).

    The spec itself (and therefore ``spec_hash``) is untouched; a
    ``status_history`` entry records when and why the flip happened.
    """
    if status not in ("frozen", "candidate", "degraded"):
        raise ValueError(f"invalid status {status!r}")
    d = Path(cases_dir) if cases_dir is not None else DEFAULT_CASES_DIR
    path = d / f"{case_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    import time as _time
    history = list(data.get("status_history") or [])
    history.append({
        "from": data.get("status"),
        "to": status,
        "at": _time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": note,
    })
    data["status"] = status
    data["status_history"] = history
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path
