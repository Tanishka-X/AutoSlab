"""
slab_engine.py -- IS 456:2000 RC slab design engine
====================================================
Rulebook : RC Slab Design Dashboard Logic v2.0
Textbook : Reinforced Concrete Design (2nd Ed.), Pillai & Menon
Code     : IS 456:2000

Public entry point
------------------
    run_slab_design(inputs: dict) -> dict

The result always carries ``status`` in {"PASS", "FAIL", "ERROR", "INFO"}:
    ERROR  pre-flight validation failed (``errors`` lists every problem)
    INFO   the case is routed outside the automated scope (message explains)
    FAIL   no thickness <= MAX_D satisfies every check
    PASS   complete design (see the schema in the module docstrings below)

Layout
------
    1. helpers                 floor/ceil, bar sizing, flexural strip design
    2. mandatory checks        Check 1 (deflection), Check 2 (one-way shear)
    3. pre-flight validation   validate_inputs
    4. Module A                one-way slabs (SS, continuous, cantilever)
    5. Module B                two-way slabs on walls / stiff beams
    6. Module C                flat plates and flat slabs (DDM + punching)
    7. routing + controller    run_slab_design

Every auto-design loop is bounded by MAX_D (600 mm) in D_STEP (5 mm) steps.

Site-reserve rule (client upgrade)
----------------------------------
MAX_UTIL = 0.90: Demand/Capacity <= 0.90 on every governing check (U_flex = R/R_lim, U_steel =
Ast,reqd/Ast,prov, U_defl, U_shear, U_punch).  Spacing is rounded DOWN to multiples of 25 mm (>= 75 mm).
Inputs: D_fixed, fck, fy, phi_bot, phi_top, phi_dist, s_fixed - 0 / "Auto" = automatic, any explicit value is
LOCKED (never changed; a violated code limit is reported as FAIL, never silently corrected).  Fixed-depth
mode classes each check PASS (U <= 0.90), LOW MARGIN (0.90 < U <= 1.00, verdict "PASS (Low Margin -
<10% Site Reserve)") or FAIL (U > 1.00).  ``status`` stays "PASS"/"FAIL"; ``verdict`` carries the detail.
"""

from __future__ import annotations

import contextvars
import math
from typing import Any, Dict, List, Optional, Tuple

from tables import (
    CONT_SHEAR_COEFF_ELASTIC,
    CONT_SHEAR_COEFF_TABLE13,
    DDM_COLUMN_STRIP_SHARE,
    DDM_END_SPAN,
    DDM_INTERIOR_SPAN,
    D_STEP,
    EXPOSURE_RULES,
    MAX_D,
    MIN_BAR_SPACING,
    SITE_SPACING_STEP,
    PANEL_BOUNDARIES,
    STANDARD_BARS,
    SUPPORTED_FCK,
    SUPPORTED_FY,
    TABLE12_SLAB,
    TWO_SPAN_ELASTIC,
    floor_to_25,
    get_exposure_requirements,
    get_flexure_limits,
    get_kt,
    get_ld_over_phi,
    get_panel_config,
    get_table26_coeffs,
    get_tau_c,
    get_tau_c_max,
    rankine_grashoff_coeffs,
    slab_shear_k,
    torsion_corner_factor,
)

# ---------------------------------------------------------------------------
# 0. Constants
# ---------------------------------------------------------------------------
STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_ERROR = "ERROR"
STATUS_INFO = "INFO"

SUPPORT_WALL = "Wall / Stiff Beam Supported"
SUPPORT_TWO_EDGES = "2 Opposite Edges Only"
SUPPORT_FLEX_BEAM = "Flexible Beam Supported"
SUPPORT_COLUMN = "Column-Supported (Flat Plate / Flat Slab)"
SUPPORT_TYPES = (SUPPORT_WALL, SUPPORT_TWO_EDGES, SUPPORT_FLEX_BEAM, SUPPORT_COLUMN)

BOUNDARY_ONE_WAY = ("Simply Supported", "Continuous", "Cantilever")

# Flat-slab panel position (per direction) -> key into tables.DDM_END_SPAN
# (None = interior span, which uses tables.DDM_INTERIOR_SPAN).
FLAT_PANEL_POSITIONS: Dict[str, Optional[str]] = {
    "Interior Panel": None,
    "End Span - Exterior Edge Unrestrained": "unrestrained",
    "End Span - No Edge Beam": "slab_no_edge_beam",
    "End Span - With Edge Beam": "slab_edge_beam",
    "End Span - Exterior Edge Fully Restrained": "fully_restrained",
}

CONT_SPAN_DIFF_LIMIT_PCT = 15.0          # rulebook A2 Case 3
DDM_SPAN_DIFF_LIMIT_PCT = 100.0 / 3.0    # rulebook C2 (1/3 of the longer span)
FIRST_INTERIOR_SHEAR_FACTOR = 1.15       # conservative, end-span first interior column (NOT in rulebook)
FLAT_SLAB_MIN_D = 125                    # mm, rulebook C1
TOL = 1e-9

# --- Site-reserve rule (client upgrade) -------------------------------------------------------------
# Demand / Capacity <= MAX_UTIL on every governing check (a 10 % reserve for site tolerances).
MAX_UTIL = 0.90
PUNCH_STIRRUP_UTIL = 1.5 * MAX_UTIL      # 1.35: tau_v2 / tau_c2 limit when closed stirrups are provided
_UTIL: contextvars.ContextVar = contextvars.ContextVar("util_limit", default=MAX_UTIL)


def _u() -> float:
    """Utilisation limit of the current run (0.90 unless the user entered ``util_limit``)."""
    return _UTIL.get()


def _ps() -> float:
    """Punching limit with closed stirrups = 1.5 x the utilisation limit (1.35 at 0.90)."""
    return 1.5 * _UTIL.get()


def verdict_low_margin(u: float) -> str:
    return VERDICT_LOW_MARGIN if abs(u - MAX_UTIL) < 1e-9 else f"PASS (Low Margin — above the {u:.2f} utilisation target)"


VERDICT_PASS = "PASS"
VERDICT_LOW_MARGIN = "PASS (Low Margin — <10% Site Reserve)"
AUTO_PHI_START = 10                      # Auto bar diameter starts at 10 mm (8 mm if 10 mm > D/8)
AUTO_PHI_DIST_START = 8
MAX_SPACING_CAP = 300                    # mm, IS 456 Cl. 26.3.3 / 26.5.2.2 absolute cap
# Optional per-group spacing inputs (0 / blank = Auto, otherwise locked): the five reinforcement groups.
SPACING_KEYS = {
    "s_bot_short": "Spacing - main bottom, short span (mm)",
    "s_bot_long": "Spacing - main bottom, long span (mm)",
    "s_top_short": "Spacing - extra top, short span (mm)",
    "s_top_long": "Spacing - extra top, long span (mm)",
    "s_dist": "Spacing - distribution (mm)",
}


def _sp(c: Dict[str, Any], key: str) -> int:
    """Locked spacing of one group: its own input, else (flexural groups only) the general s_fixed, else 0 = Auto."""
    v = int(c.get(key) or 0)
    if v or key == "s_dist":
        return v
    return int(c.get("s_fixed") or 0)


# ---------------------------------------------------------------------------
# 1. Helpers
# ---------------------------------------------------------------------------
DROP_PROJECTION_DEFAULT = 100.0     # mm below the slab soffit (Pillai & Menon Sec. 11.4.2, Fig. 11.28b)
DROP_PROJECTION_MIN_FRACTION = 0.25  # projection is never taken below 0.25 D
SITE_MIN_REPORT = 25                 # mm, smallest spacing reported for a congested (flagged) layer
D_FIXED_MIN = 80                     # mm, smallest accepted Desired Slab Thickness (fixed-depth mode)

# Fixed-depth mode switches the sizing helpers into "diagnostic" mode: they stop reporting
# DEPTH_FAIL / CONGESTION early and instead return the full numbers with failure flags.  The context
# variable holds None (auto-design, the default) or the list that collects every strip/bar dictionary
# computed during one attempt.  It is per-thread/per-context, so concurrent Streamlit sessions cannot
# interfere with each other.
_DIAG: "contextvars.ContextVar[Optional[List[Dict[str, Any]]]]" = contextvars.ContextVar(
    "slab_fixed_depth_diag", default=None)


def _diag_log(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Record a sizing result while a fixed-depth attempt is running (no-op in auto-design)."""
    log = _DIAG.get()
    if log is not None:
        log.append(entry)
    return entry


def _exposure(c: Dict[str, Any], fck: int, phi: float) -> Dict[str, Any]:
    """Step-1 exposure rule, with the optional user cover override (``cover_override``, mm)."""
    ex = get_exposure_requirements(c["exposure"], fck, phi)
    ov = c.get("cover_override") or 0.0
    if ov > 0.0:
        kept = [w for w in ex["warnings"] if not w.startswith("Nominal cover reduced")]
        return {**ex, "cover": ov,
                "warnings": kept + [f"Nominal cover set by the user to {ov:g} mm (rulebook Step 1 value overridden)."]}
    return ex


def floor_to_5(val: float) -> int:
    """Largest multiple of 5 that is <= val (tolerant of float noise)."""
    return int(math.floor(val / 5.0 + 1e-9) * 5)


def ceil_to_5(val: float) -> int:
    """Smallest multiple of 5 that is >= val (tolerant of float noise)."""
    return int(math.ceil(val / 5.0 - 1e-9) * 5)


def bar_area(phi: float) -> float:
    """Area of one bar, mm^2."""
    return math.pi * phi * phi / 4.0


def bars_up_to(D: float) -> List[int]:
    """Standard bars with phi <= D/8 (IS 456 Cl. 26.5.2.2), ascending."""
    return [b for b in STANDARD_BARS if b <= D / 8.0 + TOL]


def step_phi_for_depth(phi: int, D: float) -> Optional[int]:
    """phi unchanged if phi <= D/8, else the next smaller standard size (None if none fits)."""
    allowed = bars_up_to(D)
    if not allowed:
        return None
    if phi in allowed:
        return phi
    smaller = [b for b in allowed if b <= phi]
    return smaller[-1] if smaller else None


def _phi_options(locked: int, D: float, auto_start: int) -> List[int]:
    """Bar sizes to try for one bar group: only the locked size, or the Auto sizes (>= auto_start, phi <= D/8)."""
    if locked:
        return [int(locked)]
    allowed = bars_up_to(D)
    opts = [b for b in allowed if b >= auto_start]
    return opts if opts else allowed[-1:]


def _phi_combos(c: Dict[str, Any], D: float) -> List[Dict[str, int]]:
    """
    Candidate (phi_bot, phi_top) pairs for the current D, cheapest first; ``dist`` is 0 for Auto (the sizing
    helper starts at 8 mm and steps up only if the spacing would be < 75 mm) or the locked diameter.  Locked
    groups never change; Auto groups step up independently.
    """
    bots = _phi_options(c["phi_bot"], D, AUTO_PHI_START)
    if c.get("top_used", True):
        tops = _phi_options(c["phi_top"], D, AUTO_PHI_START)
        pairs = [(b, t) for b in bots for t in tops]
    else:
        pairs = [(b, b) for b in bots]
    pairs.sort(key=lambda bt: (bt[0] + bt[1], bt[0]))
    return [{"bot": b, "top": t, "dist": int(c["phi_dist"])} for b, t in pairs]


def _phi_violation(c: Dict[str, Any], ph: Dict[str, int], D: float) -> Optional[str]:
    """A LOCKED bar larger than D/8 (IS 456 Cl. 26.5.2.2) - never silently changed."""
    for key, name in (("bot", "bottom"), ("top", "top"), ("dist", "distribution")):
        if key == "top" and not c.get("top_used", True):
            continue
        locked = c[f"phi_{key}"]
        if locked and locked > D / 8.0 + TOL:
            return f"locked {name} bar phi {locked} mm > D/8 = {D / 8.0:.1f} mm (IS 456 Cl. 26.5.2.2)"
    return None


def _dedupe(items: List[str]) -> List[str]:
    seen, out = set(), []
    for s in items:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _phi_change_note(phi_user: int, phi_final: int) -> str:
    reason = "phi <= D/8, Cl. 26.5.2.2" if phi_final < phi_user else "bar spacing >= 75 mm"
    return f"Main bar diameter changed from {phi_user} mm to {phi_final} mm ({reason})."


def _phi_notes(c: Dict[str, Any], a: Dict[str, Any]) -> List[str]:
    """Report the Auto bar selections (locked sizes are never changed, so they need no note)."""
    out: List[str] = []
    for key, name in (("phi_bot", "bottom"), ("phi_top", "top"), ("phi_dist", "distribution")):
        if key == "phi_top" and not c.get("top_used", True):
            continue
        if not c[key] and a.get(key):
            out.append(f"Auto {name} bars: {a[key]} mm selected "
                       f"(start {AUTO_PHI_DIST_START if key == 'phi_dist' else AUTO_PHI_START} mm, stepped up only "
                       f"when the spacing would be < 75 mm; phi <= D/8).")
    return out


def size_bars(Ast_reqd: float, phi_start: int, D: float, s_cap: float, lock: bool = False,
              s_lock: int = 0) -> Optional[Dict[str, Any]]:
    """
    Choose bar size and spacing for a required area (mm^2 per metre).

    Spacing is rounded DOWN to a multiple of 25 mm (tables.floor_to_25).  Auto (``lock`` False): starts from
    phi_start (stepped down if phi > D/8) and steps UP through the standard sizes (phi <= D/8) only when the
    spacing would be < 75 mm.  Locked: the diameter is used exactly as given (never stepped).  Returns None if
    no size works.

    ``s_lock`` > 0 fixes the spacing at the user's value (never changed): the smallest permitted diameter
    whose area at that spacing covers ``Ast_reqd`` is used (or the locked diameter, if ``lock``); None when
    none does or when s_lock > s_cap.  In fixed-depth diagnostics the entry is returned flagged instead.
    """
    if s_lock:
        s = int(s_lock)
        if lock:
            cands = [phi_start]
        else:
            phi0 = step_phi_for_depth(phi_start, D)
            cands = [b for b in bars_up_to(D) if b >= phi0] if phi0 is not None else []
        ok_cap = s <= s_cap + TOL
        for phi in cands:
            if ok_cap and 1000.0 * bar_area(phi) / s >= Ast_reqd - 1e-9:
                return _diag_log({"phi": phi, "spacing": s, "Ast_reqd": round(Ast_reqd, 1),
                                  "Ast_prov": round(1000.0 * bar_area(phi) / s, 1),
                                  "util_steel": round(Ast_reqd / (1000.0 * bar_area(phi) / s), 3) if Ast_reqd > 0 else 0.0,
                                  "s_locked": True, "s_cap": round(s_cap, 1)})
        if _DIAG.get() is not None and cands:
            phi = cands[-1]
            return _diag_log({"phi": phi, "spacing": s, "Ast_reqd": round(Ast_reqd, 1),
                              "Ast_prov": round(1000.0 * bar_area(phi) / s, 1),
                              "util_steel": round(Ast_reqd / (1000.0 * bar_area(phi) / s), 3) if Ast_reqd > 0 else 0.0,
                              "s_locked": True, "s_cap": round(s_cap, 1)})
        return None
    if lock:
        cands = [phi_start]
    else:
        phi0 = step_phi_for_depth(phi_start, D)
        if phi0 is None:
            return None
        cands = [b for b in bars_up_to(D) if b >= phi0]
    for phi in cands:
        s_calc = 1000.0 * bar_area(phi) / Ast_reqd if Ast_reqd > 0 else s_cap
        s = floor_to_25(min(s_calc, s_cap))
        if s >= MIN_BAR_SPACING:
            return _diag_log({
                "phi": phi,
                "spacing": s,
                "Ast_reqd": round(Ast_reqd, 1),
                "Ast_prov": round(1000.0 * bar_area(phi) / s, 1),
            })
    if _DIAG.get() is not None:        # fixed-depth: report the largest permitted bar, flagged as congested
        phi = cands[-1] if lock else bars_up_to(D)[-1]
        s = max(floor_to_25(min(1000.0 * bar_area(phi) / Ast_reqd if Ast_reqd > 0 else s_cap, s_cap)), SITE_MIN_REPORT)
        return _diag_log({"phi": phi, "spacing": s, "Ast_reqd": round(Ast_reqd, 1),
                          "Ast_prov": round(1000.0 * bar_area(phi) / s, 1), "congested": True})
    return None


def design_flexural_strip(
    Mu_kNm: float, d: float, D: float, fck: int, fy: int, phi: int, s_cap: Optional[float] = None,
    s_fixed: int = 0,
) -> Dict[str, Any]:
    """
    Module A3 for a 1000 mm strip: R check, Ast,reqd, Ast,min, spacing.

    Site-reserve rule: R <= 0.90 R_lim and Ast,prov >= max(Ast,reqd / 0.90, Ast,min), i.e.
    U_flex = R/R_lim <= 0.90 and U_steel = Ast,reqd/Ast,prov <= 0.90.  The spacing is rounded DOWN to a
    multiple of 25 mm (never below 75 mm).  ``s_fixed`` > 0 locks the spacing (audited, never changed).

    status: "OK" | "DEPTH_FAIL" (U_flex > 0.90, or a locked spacing that cannot work) |
            "CONGESTION" (spacing < 75 mm).
    ``s_cap`` overrides the main-bar spacing cap min(3d, 300).
    """
    b = 1000.0
    lim = get_flexure_limits(fy, fck)
    R_lim, min_pt = lim["R_lim"], lim["min_pt"]
    Mu = abs(Mu_kNm)
    R = Mu * 1e6 / (b * d * d)
    flags: List[str] = []
    if R > _u() * R_lim + 1e-12:
        if _DIAG.get() is None:
            return {"status": "DEPTH_FAIL", "R": round(R, 3), "R_lim": round(R_lim, 3),
                    "reason": f"flexure: R/R_lim > {_u():.2f}"}
        if R > R_lim + 1e-12:
            flags.append("R>R_lim")    # fixed-depth: carry on with the singly-reinforced formula, flagged

    if R > 0.0:
        pt_reqd = (50.0 * fck / fy) * (1.0 - math.sqrt(max(0.0, 1.0 - 4.598 * R / fck)))
    else:
        pt_reqd = 0.0
    Ast_reqd = pt_reqd / 100.0 * b * d
    Ast_min = min_pt / 100.0 * b * D
    Ast_design = max(Ast_reqd, Ast_min)
    Ast_target = max(Ast_reqd / _u(), Ast_min)       # 10 % site reserve on the flexure-governed steel

    cap = s_cap if s_cap is not None else min(3.0 * d, float(MAX_SPACING_CAP))
    A1 = bar_area(phi)
    locked = bool(s_fixed and s_fixed > 0)
    if locked:
        s_prov = int(s_fixed)
        if s_prov > cap + TOL:
            if _DIAG.get() is None:
                return {"status": "DEPTH_FAIL", "reason": f"locked spacing {s_prov} mm > min(3d, 300) = {cap:.0f} mm"}
            flags.append("s>cap")
        if _DIAG.get() is None and b * A1 / s_prov < Ast_target - 1e-9:
            return {"status": "DEPTH_FAIL", "reason": f"locked spacing {s_prov} mm gives Ast,prov < Ast,reqd / {_u():.2f}"}
    else:
        s_prov = floor_to_25(min(b * A1 / Ast_target, floor_to_25(cap)))
        if s_prov < MIN_BAR_SPACING:
            if _DIAG.get() is None:
                return {"status": "CONGESTION", "phi": phi, "spacing": s_prov, "Ast_design": round(Ast_design, 1)}
            # fixed-depth: 75 mm at the limit (low margin) while Ast,prov still covers Ast,reqd, else congested
            s_alt = floor_to_25(min(b * A1 / Ast_design, floor_to_25(cap)))
            if s_alt >= MIN_BAR_SPACING:
                s_prov = MIN_BAR_SPACING
            else:
                flags.append("spacing<75")
                s_prov = max(s_prov, SITE_MIN_REPORT)
    if locked and s_prov < MIN_BAR_SPACING and _DIAG.get() is not None:
        flags.append("spacing<75")

    Ast_prov = b * A1 / s_prov
    out = {
        "status": "OK",
        "Mu": round(Mu, 2),
        "R": round(R, 3),
        "R_lim": round(R_lim, 3),
        "pt_reqd": round(pt_reqd, 4),
        "Ast_reqd": round(Ast_reqd, 2),
        "Ast_min": round(Ast_min, 2),
        "Ast_design": round(Ast_design, 2),
        "Ast_prov": round(Ast_prov, 2),
        "pt_prov": round(100.0 * Ast_prov / (b * d), 4),
        "phi": phi,
        "spacing": s_prov,
        "d": round(d, 1),
        "util_flex": round(R / R_lim, 3),
        "util_steel": round(Ast_reqd / Ast_prov, 3),
        "s_locked": locked,
        "s_cap": round(cap, 1),
    }
    if _DIAG.get() is not None:
        out["flags"] = flags
        _diag_log(out)
    return out


# ---------------------------------------------------------------------------
# 2. Mandatory checks (rulebook Section 4)
# ---------------------------------------------------------------------------
def deflection_check(
    lx_eff: float, d: float, ld_basic: float, pt_prov: float, Ast_reqd: float, Ast_prov: float,
    fy: int, kc: float = 1.0,
) -> Tuple[Dict[str, Any], List[str]]:
    """Check 1: (l/d)prov <= (l/d)basic * kt * kc, kt from Table 5.2 with clamping."""
    fst = 0.58 * fy * (Ast_reqd / Ast_prov)
    kt, kt_warn = get_kt(pt_prov, fst)
    ld_max = ld_basic * kt * kc
    ld_prov = lx_eff / d
    util = ld_prov / ld_max
    return (
        {
            "ok": util <= 1.0 + TOL,                 # code limit (U <= 1.00)
            "ok_margin": util <= _u() + TOL,     # with the 10 % site reserve (U <= 0.90)
            "util": round(util, 3),
            "ld_basic": ld_basic,
            "kt": kt,
            "kc": kc,
            "fst": round(fst, 1),
            "ld_prov": round(ld_prov, 2),
            "ld_max": round(ld_max, 2),
        },
        kt_warn,
    )


def shear_check(Vu_kN: float, d: float, D: float, pt_support: float, fck: int) -> Tuple[Dict[str, Any], List[str]]:
    """Check 2: tau_v <= k tau_c and tau_v <= 0.5 tau_c,max (solid slab)."""
    tau_v = max(Vu_kN, 0.0) * 1000.0 / (1000.0 * d)
    k = slab_shear_k(D)
    tau_c, warn = get_tau_c(pt_support, fck)
    limit = 0.5 * get_tau_c_max(fck)
    allow = min(k * tau_c, limit)
    util = tau_v / allow if allow > 0 else 99.0
    return (
        {
            "ok": util <= 1.0 + TOL,                 # code limit
            "ok_margin": util <= _u() + TOL,     # with the 10 % site reserve
            "util": round(util, 3),
            "Vu": round(max(Vu_kN, 0.0), 2),
            "tau_v": round(tau_v, 3),
            "k": k,
            "tau_c": tau_c,
            "k_tau_c": round(k * tau_c, 3),
            "tau_max_limit": round(limit, 3),
        },
        warn,
    )


def _tighten_for_deflection(ten: Dict[str, Any], lx: float, d: float, ld_basic: float, fy: int,
                            kc: float = 1.0) -> None:
    """
    If U_defl = (l/d)prov/(l/d)max > 0.90, tighten the main-bar spacing of the tension steel ``ten`` in 25 mm
    steps (down to MIN_BAR_SPACING): a larger Ast,prov lowers fs = 0.58 fy Ast,reqd/Ast,prov, which raises kt.
    Stops at the first spacing that reaches U_defl <= 0.90, otherwise keeps the tightest one.  A locked spacing
    (``s_locked``) is never changed.  ``ten`` is updated in place (spacing, Ast_prov, pt_prov, util_steel,
    tightened_from).
    """
    if ten.get("s_locked"):
        return
    A1 = bar_area(ten["phi"])

    def util(sp: int) -> float:
        Ast_prov = 1000.0 * A1 / sp
        res, _ = deflection_check(lx, d, ld_basic, 100.0 * Ast_prov / (1000.0 * d), ten["Ast_reqd"], Ast_prov, fy, kc)
        return res["util"]

    s0 = s = int(ten["spacing"])
    if util(s) <= _u() + TOL:
        return
    while s - SITE_SPACING_STEP >= MIN_BAR_SPACING:
        s -= SITE_SPACING_STEP
        if util(s) <= _u() + TOL:
            break
    if s != s0:
        Ast_prov = 1000.0 * A1 / s
        ten.update({"spacing": s, "Ast_prov": round(Ast_prov, 2),
                    "pt_prov": round(100.0 * Ast_prov / (1000.0 * d), 4), "tightened_from": s0,
                    "util_steel": round(ten["Ast_reqd"] / Ast_prov, 3) if Ast_prov > 0 else 0.0})


# ---------------------------------------------------------------------------
# 3. Pre-flight validation (rulebook Section 1)
# ---------------------------------------------------------------------------
def _num(
    inp: Dict[str, Any], key: str, errors: List[str], *, label: str, required: bool = True,
    default: Any = None, lo: Optional[float] = None, hi: Optional[float] = None,
    strict_lo: bool = False, integer: bool = False,
) -> Any:
    raw = inp.get(key)
    if raw is None or raw == "":
        if required:
            errors.append(f"Missing input: {label}.")
        return default
    try:
        v = float(raw)
    except (TypeError, ValueError):
        errors.append(f"{label} must be a number (got {raw!r}).")
        return default
    if not math.isfinite(v):
        errors.append(f"{label} must be a finite number.")
        return default
    if lo is not None and (v < lo or (strict_lo and v <= lo)):
        errors.append(f"{label} must be {'>' if strict_lo else '>='} {lo:g}.")
    if hi is not None and v > hi:
        errors.append(f"{label} must be <= {hi:g}.")
    if integer:
        if abs(v - round(v)) > 1e-9:
            errors.append(f"{label} must be a whole number.")
        return int(round(v))
    return v


def validate_inputs(inp: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """
    Reject invalid input before any routing.  Returns (clean, errors, warnings);
    ``clean`` is only meaningful when ``errors`` is empty.
    """
    errors: List[str] = []
    warnings: List[str] = []
    c: Dict[str, Any] = {}

    support = inp.get("support_type")
    if support not in SUPPORT_TYPES:
        errors.append(f"Unknown support type {support!r}; choose from {list(SUPPORT_TYPES)}.")
    c["support_type"] = support
    column = support == SUPPORT_COLUMN

    # Geometry
    c["lxn"] = _num(inp, "lxn", errors, label="Shorter clear span l_xn (mm)", lo=0.0, strict_lo=True)
    c["lyn"] = _num(inp, "lyn", errors, label="Longer clear span l_yn (mm)", lo=0.0, strict_lo=True)
    if c["lxn"] is not None and c["lyn"] is not None and c["lyn"] < c["lxn"]:
        errors.append("Invalid spans: require l_yn >= l_xn.")
    c["bs"] = _num(inp, "bs", errors, label="Support width b_s (mm)", required=not column,
                   default=0.0, lo=0.0, strict_lo=not column)

    # Loads
    c["w_LL"] = _num(inp, "w_LL", errors, label="Live load w_LL (kN/m2)", lo=0.0)
    c["w_FF"] = _num(inp, "w_FF", errors, label="Floor finish / partition load w_FF (kN/m2)", lo=0.0)

    # Materials
    exposure = inp.get("exposure")
    if exposure not in EXPOSURE_RULES:
        errors.append(f"Unknown exposure {exposure!r}; choose from {list(EXPOSURE_RULES)}.")
    c["exposure"] = exposure
    def _is_auto(key: str) -> bool:
        raw = inp.get(key)
        if raw is None or raw == "":
            return True
        if isinstance(raw, str) and raw.strip().lower() == "auto":
            return True
        try:
            return float(raw) == 0.0
        except (TypeError, ValueError):
            return False

    # fck / fy: "Auto" (missing, 0 or the text "Auto") or an explicit, strictly locked value
    for key, allowed, label, auto_val in (
        ("fck", SUPPORTED_FCK, "Concrete grade f_ck (MPa)", 0),
        ("fy", SUPPORTED_FY, "Steel grade f_y (MPa)", 415),
    ):
        c[f"{key}_auto"] = _is_auto(key)
        if c[f"{key}_auto"]:
            c[key] = auto_val
            continue
        v = _num(inp, key, errors, label=label, integer=True)
        if v is not None and v not in allowed:
            errors.append(f"{label} must be Auto or one of {list(allowed)}.")
        c[key] = v

    # Bar diameters: three independent groups, 0 / "Auto" = automatic, explicit = locked
    for key in ("phi_bot", "phi_top", "phi_dist"):
        src = key if not _is_auto(key) else None
        if src is None and key != "phi_dist" and not _is_auto("phi") and inp.get(key) in (None, ""):
            src = "phi"                      # legacy single main-bar input locks both main layers
        label = {"phi_bot": "Bottom bar diameter phi_bot (mm)", "phi_top": "Top bar diameter phi_top (mm)",
                 "phi_dist": "Distribution bar diameter phi_dist (mm)"}[key]
        if src is None:
            c[key] = 0
            continue
        v = _num(inp, src, errors, label=label, integer=True)
        if v is not None and v not in STANDARD_BARS:
            errors.append(f"{label} must be Auto or one of {list(STANDARD_BARS)}.")
        c[key] = v
    c["phi"] = c["phi_bot"]                  # legacy alias
    ul = inp.get("util_limit")
    if ul is None or ul == "" or (isinstance(ul, str) and ul.strip().lower() == "auto"):
        ul = 0
    try:
        ul = float(ul)
    except (TypeError, ValueError):
        errors.append("Utilisation ratio must be blank / 0 (default 0.90) or a number between 0.50 and 1.00.")
        ul = 0.0
    if ul != 0 and not 0.50 <= ul <= 1.00:
        errors.append("Utilisation ratio must be blank / 0 (default 0.90) or a number between 0.50 and 1.00.")
    c["util_limit"] = ul if ul else MAX_UTIL
    c["s_fixed"] = _num(inp, "s_fixed", errors, label="Fixed main-bar spacing s_fixed (mm)", required=False,
                        default=0, lo=0.0, integer=True)
    if c["s_fixed"] and (not MIN_BAR_SPACING <= c["s_fixed"] <= MAX_SPACING_CAP or c["s_fixed"] % 5 != 0):
        errors.append(f"Fixed spacing s_fixed must be 0 (Auto) or a multiple of 5 mm between "
                      f"{MIN_BAR_SPACING} and {MAX_SPACING_CAP} mm.")
    for key, label in SPACING_KEYS.items():
        raw = inp.get(key)
        if raw is None or raw == "" or (isinstance(raw, str) and raw.strip().lower() == "auto"):
            c[key] = 0
            continue
        v = _num(inp, key, errors, label=label, required=False, default=0, lo=0.0, integer=True)
        if v and (not MIN_BAR_SPACING <= v <= MAX_SPACING_CAP or v % 5 != 0):
            errors.append(f"{label} must be 0 / blank (Auto) or a multiple of 5 mm between "
                          f"{MIN_BAR_SPACING} and {MAX_SPACING_CAP} mm.")
        c[key] = v or 0

    # System parameters
    c["n_spans"] = _num(inp, "n_spans", errors, label="Number of spans", required=False,
                        default=1, lo=1, integer=True)
    c["span_diff_pct"] = _num(inp, "span_diff_pct", errors, label="Max adjacent span difference (%)",
                              required=False, default=0.0, lo=0.0, hi=100.0)
    c["corner_restrained"] = bool(inp.get("corner_restrained", True))
    c["cant_continuous"] = bool(inp.get("cant_continuous", False))
    c["beam_depth"] = _num(inp, "beam_depth", errors, label="Supporting beam depth D_beam (mm)",
                           required=False, default=0.0, lo=0.0)
    c["D_min"] = _num(inp, "D_min", errors, label="Minimum overall depth D_min (mm)",
                      required=False, default=0.0, lo=0.0)
    c["D_fixed"] = _num(inp, "D_fixed", errors, label="Desired slab thickness D_fixed (mm)",
                        required=False, default=0.0, lo=0.0)
    if c["D_fixed"] and (not D_FIXED_MIN <= c["D_fixed"] <= MAX_D or abs(c["D_fixed"] / 5.0 - round(c["D_fixed"] / 5.0)) > 1e-9):
        errors.append(f"Desired slab thickness D_fixed must be 0 (automatic) or a multiple of 5 mm between "
                      f"{D_FIXED_MIN} and {MAX_D} mm.")
    c["cover_override"] = _num(inp, "cover_override", errors, label="Nominal cover override (mm)",
                               required=False, default=0.0, lo=0.0)
    c["alpha_bm"] = _num(inp, "alpha_bm", errors, label="Average beam/slab stiffness ratio alpha_bm",
                         required=False, default=0.0, lo=0.0)

    # Boundary condition
    boundary = inp.get("boundary_type")
    c["boundary_type"] = boundary
    r_clear = (c["lyn"] / c["lxn"]) if c["lxn"] and c["lyn"] else None
    if support == SUPPORT_TWO_EDGES:
        if boundary not in BOUNDARY_ONE_WAY:
            errors.append(f"A slab on 2 opposite edges needs a boundary condition from {list(BOUNDARY_ONE_WAY)}.")
    elif support == SUPPORT_WALL:
        allowed = list(BOUNDARY_ONE_WAY) + list(PANEL_BOUNDARIES)
        if boundary not in allowed:
            errors.append("Unknown boundary condition; choose Simply Supported / Cantilever or a panel Type 1-9.")
        elif boundary == "Continuous" and r_clear is not None and r_clear <= 2.0 + TOL:
            errors.append("A four-edge supported slab with l_yn/l_xn <= 2 acts two-way: "
                          "select the panel type (1-9) that describes which edges are continuous.")
    if boundary == "Continuous" and c["n_spans"] is not None and c["n_spans"] < 2:
        errors.append("A continuous one-way slab needs at least 2 spans.")

    # Column-supported inputs (Module C)
    if column:
        c["c1"] = _num(inp, "c1", errors, label="Column dimension c1 along x (mm)", lo=0.0, strict_lo=True)
        c["c2"] = _num(inp, "c2", errors, label="Column dimension c2 along y (mm)", lo=0.0, strict_lo=True)
        c["H"] = _num(inp, "H", errors, label="Floor height H (mm)", required=False,
                      default=3000.0, lo=0.0, strict_lo=True)
        if inp.get("Dd") not in (None, 0, 0.0, ""):
            errors.append("D_d is no longer an input: the drop depth is D_d = D + drop_projection and follows D "
                          "as the design loop steps the slab thickness. Give 'drop_projection' (mm) and 'xd' instead.")
        c["xd"] = _num(inp, "xd", errors, label="Drop panel extension x_d (mm)", required=False, default=0.0, lo=0.0)
        c["drop_projection"] = _num(inp, "drop_projection", errors, label="Drop projection below the slab (mm)",
                                    required=False, default=DROP_PROJECTION_DEFAULT, lo=0.0)
        if (c["xd"] or 0.0) > 0.0 and (c["drop_projection"] or 0.0) <= 0.0:
            errors.append("Drop projection must be > 0 mm when a drop panel (x_d > 0) is given.")
        c["cap_c1"] = _num(inp, "cap_c1", errors, label="Column capital size along x (mm)", required=False, default=0.0, lo=0.0)
        c["cap_c2"] = _num(inp, "cap_c2", errors, label="Column capital size along y (mm)", required=False, default=0.0, lo=0.0)
        for ax in ("x", "y"):
            pos = inp.get(f"panel_position_{ax}", "Interior Panel")
            if pos not in FLAT_PANEL_POSITIONS:
                errors.append(f"panel_position_{ax} must be one of {list(FLAT_PANEL_POSITIONS)}.")
            c[f"panel_position_{ax}"] = pos
        c["alpha_edge_beam"] = _num(inp, "alpha_edge_beam", errors, label="Edge beam stiffness ratio alpha_b",
                                    required=False, default=0.0, lo=0.0)
        c["n_spans_y"] = _num(inp, "n_spans_y", errors, label="Number of spans in y direction", required=False,
                              default=c["n_spans"] or 1, lo=1, integer=True)
        c["column_offset_pct"] = _num(inp, "column_offset_pct", errors, label="Column offset (% of span)",
                                      required=False, default=0.0, lo=0.0, hi=100.0)
        c["lateral_loads"] = bool(inp.get("lateral_loads", False))

    return c, errors, warnings


# ---------------------------------------------------------------------------
# 4. MODULE A -- one-way slabs (Chapters 5 & 10)
# ---------------------------------------------------------------------------
def one_way_effective_span(
    lxn: float, bs: float, d: float, boundary: str, cant_continuous: bool
) -> Tuple[float, str]:
    """Effective span per IS 456 Cl. 22.2 (rulebook A1)."""
    if boundary == "Cantilever":
        if cant_continuous:
            return lxn, "Cantilever continuous over its support: l_x = l_xn (from face of support)"
        return lxn + d / 2.0, "Isolated cantilever: l_x = l_xn + d/2"
    if boundary == "Continuous" and bs > min(lxn / 12.0, 600.0):
        return (
            lxn + min(d / 2.0, bs / 2.0),
            "Continuous, wide supports: critical end span l_x = l_xn + min(d/2, b_s/2)",
        )
    return min(lxn + d, lxn + bs), "Simply supported rule: l_x = min(l_xn + d, l_xn + b_s)"


def one_way_interior_span(lxn: float, bs: float, d: float) -> float:
    """Effective length of an interior span of a continuous slab (IS 456 Cl. 22.2): the clear span when the
    support is wider than min(l_xn/12, 600 mm), otherwise the simply-supported rule."""
    if bs > min(lxn / 12.0, 600.0):
        return lxn
    return min(lxn + d, lxn + bs)


def _coef_moment(entry: Dict[str, float], wu_DL: float, wu_LL: float, lx_m: float) -> float:
    return (entry["DL"] * wu_DL + entry["LL"] * wu_LL) * lx_m ** 2


def _one_way_attempt(c: Dict[str, Any], D: float, ph: Dict[str, int]) -> Dict[str, Any]:
    """Full Module A design at a given (D, bar sizes).  status: OK | DEPTH_FAIL | CONGESTION."""
    fck, fy = c["fck_used"], c["fy"]
    boundary = c["boundary_one_way"]
    viol = _phi_violation(c, ph, D)
    if viol and _DIAG.get() is None:
        return {"status": "DEPTH_FAIL", "reason": viol}
    phi_b, phi_t = ph["bot"], ph["top"]
    phi = max(phi_b, phi_t) if c.get("top_used", True) else phi_b
    ex = _exposure(c, fck, phi)
    cover = ex["cover"]
    d_bot = D - cover - phi_b / 2.0
    d_top = D - cover - phi_t / 2.0
    d = d_top if boundary == "Cantilever" else d_bot
    if min(d_bot, d_top) <= 0:
        return {"status": "DEPTH_FAIL"}

    lxn = c["lxn"]
    lxn_m = lxn / 1000.0
    lx, span_note = one_way_effective_span(lxn, c["bs"], d, boundary, c["cant_continuous"])
    lx_m = lx / 1000.0

    # A2: loads
    w_sw = 25.0 * D / 1000.0
    wu_DL = 1.5 * (w_sw + c["w_FF"])
    wu_LL = 1.5 * c["w_LL"]
    wu = wu_DL + wu_LL

    # A2: design actions
    n_spans = c["n_spans_eff"]
    spans = None
    if boundary == "Cantilever":
        Mu_neg, Mu_pos = wu * lx_m ** 2 / 2.0, 0.0
        moments = {"Mu_pos": 0.0, "Mu_neg": round(Mu_neg, 2)}
        note = "Cantilever One-Way Slab (Mu = wu*lx^2/2, hogging at support)"
        ld_basic = 7.0
        Vu = wu * lxn_m  # critical section taken at the support face (conservative)
        shear_note = "Cantilever: Vu = wu*l_xn at the support face (conservative)"
    elif boundary == "Simply Supported":
        Mu_pos, Mu_neg = wu * lx_m ** 2 / 8.0, 0.0
        moments = {"Mu_pos": round(Mu_pos, 2), "Mu_neg": 0.0}
        note = "Simply Supported One-Way Slab (Mu = wu*lx^2/8)"
        ld_basic = 20.0
        Vu = wu * (0.5 * lxn_m - d / 1000.0)
        shear_note = "Vu = wu*(0.5*l_xn - d)"
    else:  # Continuous
        ld_basic = 23.0  # critical end span: one discontinuous edge (rulebook A1)
        if n_spans >= 3 and c["span_diff_pct"] <= CONT_SPAN_DIFF_LIMIT_PCT + TOL:
            l_int_m = one_way_interior_span(lxn, c["bs"], d) / 1000.0
            l_avg_m = 0.5 * (lx_m + l_int_m)                 # first interior support: average of the two spans
            spans = {"l_end_m": round(lx_m, 3), "l_int_m": round(l_int_m, 3), "l_first_support_m": round(l_avg_m, 3)}
            m_end_neg = _coef_moment(TABLE12_SLAB["end_support_neg"], wu_DL, wu_LL, lx_m)
            m_end_pos = _coef_moment(TABLE12_SLAB["end_span_pos"], wu_DL, wu_LL, lx_m)
            m_first_neg = _coef_moment(TABLE12_SLAB["first_interior_neg"], wu_DL, wu_LL, l_avg_m)
            m_int_pos = _coef_moment(TABLE12_SLAB["interior_span_pos"], wu_DL, wu_LL, l_int_m)
            m_other_neg = _coef_moment(TABLE12_SLAB["other_interior_neg"], wu_DL, wu_LL, l_int_m)
            Mu_pos = max(m_end_pos, m_int_pos)
            Mu_neg = max(m_end_neg, m_first_neg, m_other_neg)
            moments = {
                "Mu_pos": round(Mu_pos, 2), "Mu_neg": round(Mu_neg, 2),
                "end_support_neg": round(m_end_neg, 2), "end_span_pos": round(m_end_pos, 2),
                "first_interior_support_neg": round(m_first_neg, 2),
                "interior_span_pos": round(m_int_pos, 2),
                "other_interior_support_neg": round(m_other_neg, 2),
            }
            note = "Continuous One-Way Slab (>= 3 spans, IS 456 Table 12 coefficients)"
            span_note += (f"; interior span l_int = {l_int_m:.3f} m; first interior support uses the average "
                          f"(l_end + l_int)/2 = {l_avg_m:.3f} m")
            v_coef = CONT_SHEAR_COEFF_TABLE13
        else:
            Mu_neg = _coef_moment(TWO_SPAN_ELASTIC["support_neg"], wu_DL, wu_LL, lx_m)
            Mu_pos = _coef_moment(TWO_SPAN_ELASTIC["span_pos"], wu_DL, wu_LL, lx_m)
            moments = {"Mu_pos": round(Mu_pos, 2), "Mu_neg": round(Mu_neg, 2)}
            note = "Continuous One-Way Slab (2-Span / Unequal-Span Elastic Fallback)"
            v_coef = CONT_SHEAR_COEFF_ELASTIC
        Vu = wu * (v_coef * lxn_m - d / 1000.0)
        shear_note = f"Vu = wu*({v_coef:g}*l_xn - d) at the first interior support (IS 456 Table 13)"
    Vu = max(Vu, 0.0)

    # A3: flexural reinforcement (bottom = sagging, top = hogging)
    flex_bot = (design_flexural_strip(Mu_pos, d_bot, D, fck, fy, phi_b, s_fixed=_sp(c, "s_bot_short"))
                if Mu_pos > 0 else None)
    flex_top = (design_flexural_strip(Mu_neg, d_top, D, fck, fy, phi_t, s_fixed=_sp(c, "s_top_short"))
                if Mu_neg > 0 else None)
    parts = [f for f in (flex_bot, flex_top) if f is not None]
    if any(f["status"] == "DEPTH_FAIL" for f in parts):
        return {"status": "DEPTH_FAIL", "reason": next(f.get("reason", "") for f in parts if f["status"] == "DEPTH_FAIL")}
    if any(f["status"] == "CONGESTION" for f in parts):
        return {"status": "CONGESTION"}

    # A3: distribution steel (Ast,dist = Ast,min, s <= min(5d, 450))
    min_pt = get_flexure_limits(fy, fck)["min_pt"]
    Ast_dist = min_pt / 100.0 * 1000.0 * D
    dist = size_bars(Ast_dist, ph["dist"] or AUTO_PHI_DIST_START, D, min(5.0 * d, 450.0), lock=bool(ph["dist"]),
                     s_lock=_sp(c, "s_dist"))
    if dist is None:
        if _sp(c, "s_dist"):
            return {"status": "DEPTH_FAIL", "reason": f"locked distribution spacing {_sp(c, 's_dist')} mm cannot "
                    f"provide Ast,dist within min(5d, 450 mm) at any permitted bar size"}
        return {"status": "CONGESTION"}

    # Check 1: deflection (tension steel at the critical section)
    ten = flex_top if boundary == "Cantilever" else flex_bot
    _tighten_for_deflection(ten, lx, d, ld_basic, fy)       # 25 mm steps to 75 mm before the depth is raised
    defl, kt_warn = deflection_check(
        lx, d, ld_basic, ten["pt_prov"], ten["Ast_reqd"], ten["Ast_prov"], fy
    )
    # Check 2: one-way shear, tau_c from the steel in tension at the support
    support_steel = flex_top if flex_top is not None else flex_bot
    d_sh = d_top if flex_top is not None else d_bot
    shear, tau_warn = shear_check(Vu, d_sh, D, support_steel["pt_prov"], fck)

    return {
        "status": "OK",
        "phi": phi_b, "phi_bot": phi_b, "phi_top": phi_t, "phi_dist": dist["phi"],
        "cover": cover, "d": d, "d_bot": d_bot, "d_top": d_top, "lx": lx, "lx_m": lx_m, "span_note": span_note,
        "w_sw": w_sw, "wu_DL": wu_DL, "wu_LL": wu_LL, "wu": wu,
        "moments": moments, "spans": spans, "note": note, "shear_note": shear_note,
        "flex_bot": flex_bot, "flex_top": flex_top, "dist": dist,
        "defl": defl, "shear": shear,
        "checks": {"deflection (l/d)": defl["ok_margin"], "one-way shear": shear["ok_margin"]},
        "util": {"flexure": max(f["util_flex"] for f in parts), "steel": max(f["util_steel"] for f in parts),
                 "deflection": defl["util"], "shear": shear["util"]},
        "warnings": list(ex["warnings"]) + kt_warn + tau_warn,
    }


def design_one_way(c: Dict[str, Any], base_warnings: List[str]) -> Dict[str, Any]:
    """Module A controller: trial depth (A1) + bounded auto-design loop (Section 4)."""
    boundary = c["boundary_one_way"]
    c["top_used"] = boundary != "Simply Supported"
    phi_user = c["phi_bot"] or c["phi_top"] or AUTO_PHI_START
    cover0 = _exposure(c, c["fck_used"], phi_user)["cover"]
    if boundary == "Cantilever":
        d_trial = c["lxn"] / 8.0
    elif boundary == "Simply Supported":
        d_trial = c["lxn"] / 25.0
    else:
        d_trial = c["lxn"] / 32.0
    D = max(
        ceil_to_5(d_trial + cover0 + phi_user / 2.0),
        ceil_to_5(cover0 + phi_user / 2.0 + 50.0),  # pre-flight: D_initial >= Cmin + phi/2 + 50
    )

    return _run_mode(c, _one_way_attempt, D, _build_one_way_result, base_warnings)


def _build_one_way_result(c: Dict[str, Any], a: Dict[str, Any], D: int, base_warnings: List[str]) -> Dict[str, Any]:
    boundary = c["boundary_one_way"]
    warnings = list(base_warnings) + a["warnings"]
    warnings += _phi_notes(c, a)

    anchorage = None
    if boundary == "Cantilever":
        anchorage = ceil_to_5(get_ld_over_phi(c["fy"], c["fck_used"]) * a["phi_top"])

    defl, shear = a["defl"], a["shear"]
    return {
        "status": STATUS_PASS,
        "module": "A",
        "classification": a["note"],
        "D": D,
        "cover": a["cover"],
        "dx": round(a["d"], 1),
        "dy": None,
        "lx_m": round(a["lx_m"], 3),
        "wu": round(a["wu"], 2),
        "wu_DL": round(a["wu_DL"], 2),
        "wu_LL": round(a["wu_LL"], 2),
        "w_sw": round(a["w_sw"], 3),
        "fck_used": c["fck_used"],
        "phi": a["phi"], "phi_bot": a["phi_bot"], "phi_top": a["phi_top"], "phi_dist": a["phi_dist"],
        "utilisation": a["util"],
        "Vu": shear["Vu"],
        "moments": a["moments"],
        "continuous_spans": a["spans"],
        "reinf_short": a["flex_bot"],        # sagging (bottom) main steel
        "reinf_short_top": a["flex_top"],    # hogging (top) main steel
        "reinf_long": None,
        "reinf_long_top": None,
        "reinf_dist": {
            "phi": a["dist"]["phi"], "spacing": a["dist"]["spacing"],
            "Ast_reqd": a["dist"]["Ast_reqd"], "Ast_prov": a["dist"]["Ast_prov"],
            "s_locked": bool(a["dist"].get("s_locked")),
        },
        "torsion_mesh": None,
        "anchorage_Ld_mm": anchorage,
        "audit": {
            "ld_prov": defl["ld_prov"], "ld_max": defl["ld_max"], "ld_basic": defl["ld_basic"],
            "kt": defl["kt"], "fst": defl["fst"],
            "tau_v": shear["tau_v"], "k": shear["k"], "tau_c": shear["tau_c"],
            "k_tau_c": shear["k_tau_c"], "tau_max_limit": shear["tau_max_limit"],
            "deflection_ok": True, "shear_ok": True,
            "effective_span_rule": a["span_note"], "shear_rule": a["shear_note"],
        },
        "warnings": _dedupe(warnings),
    }


# ---------------------------------------------------------------------------
# Generic bounded auto-design loop (rulebook Section 4 guardrail)
# ---------------------------------------------------------------------------
def run_bounded_loop(c, attempt_fn, D_start, build_fn, base_warnings):
    """
    Auto-design: walk D upward in D_STEP increments while D <= MAX_D.  For each D:
      * the Auto bar groups start at 10 mm (8 mm distribution) and step up independently, cheapest first,
        only when the spacing would be < 75 mm (phi <= D/8); LOCKED diameters never change;
      * spacing is optimised in 25 mm steps (inside the sizing helpers) so that every utilisation
        (U_flex, U_steel, U_defl, U_shear, U_punch) is <= MAX_UTIL = 0.90;
      * a flexural / locked-input failure raises D (a larger bar cannot help);
      * accept the first D whose attempt reports every named check as True.

    ``attempt_fn(c, D, ph)`` returns {"status": "OK" | "DEPTH_FAIL" | "CONGESTION", "checks": {name: bool}, ...}.
    The loop cannot run forever: each pass either returns or raises D by D_STEP toward MAX_D.
    """
    D = max(int(D_start), ceil_to_5(c.get("D_min") or 0.0))   # optional user minimum thickness
    last_reasons: List[str] = ["no thickness evaluated"]
    if D > MAX_D:
        last_reasons = [f"the trial depth alone already gives D = {D} mm"]
    while D <= MAX_D:
        combos = _phi_combos(c, D)
        if not combos:
            last_reasons = ["no standard bar satisfies phi <= D/8"]
            D += D_STEP
            continue
        accepted: Optional[Dict[str, Any]] = None
        reason: List[str] = []
        for ph in combos:
            att = attempt_fn(c, D, ph)
            if att["status"] == "DEPTH_FAIL":
                reason = [att.get("reason") or f"flexure (R/R_lim > {_u():.2f})"]
                break
            if att["status"] == "CONGESTION":
                reason = ["bar spacing < 75 mm at every permitted bar size"]
                continue
            accepted = att
            break
        if accepted is None:
            last_reasons = reason or ["no bar combination fits"]
            D += D_STEP
            continue
        failed = [name for name, ok in accepted["checks"].items() if not ok]
        if not failed:
            return build_fn(c, accepted, D, base_warnings)
        last_reasons = failed
        D += D_STEP

    return {
        "status": STATUS_FAIL,
        "message": (
            f"No slab thickness up to MAX_D = {MAX_D} mm keeps every Demand/Capacity ratio <= {_u():.2f} "
            f"(last failing check: {', '.join(last_reasons)}). Review the span, load, locked inputs "
            f"(grade, bar sizes, spacing) or consider a beam-supported / ribbed system."
        ),
        "warnings": _dedupe(base_warnings),
    }


# ---------------------------------------------------------------------------
# Fixed-depth (site-restricted) design and audit
# ---------------------------------------------------------------------------
def _run_mode(c, attempt_fn, D_start, build_fn, base_warnings):
    """Auto-design (bounded D loop) by default; fixed-depth solver when ``D_fixed`` > 0."""
    if c.get("D_fixed"):
        return run_fixed_depth(c, attempt_fn, D_start, build_fn, base_warnings)
    return run_bounded_loop(c, attempt_fn, D_start, build_fn, base_warnings)


def _level(util: float) -> str:
    """Site-reserve classification of a Demand/Capacity ratio."""
    if util <= _u() + TOL:
        return "pass"
    if util <= 1.0 + TOL:
        return "low_margin"
    return "fail"


def _fixed_checks(c: Dict[str, Any], a: Dict[str, Any], D: int) -> List[Dict[str, Any]]:
    """
    Every limit-state check at D_fixed (no early exit).  Each entry: name, kind, ok (False only for a FAIL),
    level ("pass" | "low_margin" | "fail"), util (Demand/Capacity, None for a yes/no check), actual,
    allowable, relation, unit, note.  0.90 < U <= 1.00 is "low_margin"; U > 1.00 is "fail".
    """
    out: List[Dict[str, Any]] = []

    def add(name: str, kind: str, *, util: Optional[float] = None, ok: Optional[bool] = None,
            actual: float = 0.0, allowable: float = 0.0, relation: str = "<=", unit: str = "",
            note: str = "", level: Optional[str] = None) -> None:
        if level is None:
            level = _level(util) if util is not None else ("pass" if ok else "fail")
        out.append({"name": name, "kind": kind, "ok": level != "fail", "level": level,
                    "util": round(float(util), 3) if util is not None else None,
                    "actual": round(float(actual), 3), "allowable": round(float(allowable), 3),
                    "relation": relation, "unit": unit, "note": note})

    log = a["_log"]
    phis = [a["phi_bot"], a["phi_dist"]] + ([a["phi_top"]] if c.get("top_used", True) else [])
    phi_big = max(phis)
    min_D = a["cover"] + max(phis) / 2.0 + 50.0
    add("Constructability: D >= cover + phi/2 + 50 mm", "constructability", ok=D >= min_D - TOL,
        actual=D, allowable=min_D, relation=">=", unit="mm")
    add("Bar size: phi <= D/8 (IS 456 Cl. 26.5.2.2)", "bar_size", ok=phi_big <= D / 8.0 + TOL,
        actual=phi_big, allowable=D / 8.0, unit="mm",
        note="" if phi_big <= D / 8.0 + TOL else "a locked bar diameter exceeds D/8 (never changed automatically)")
    spaced = [e for e in log if "spacing" in e]
    min_s = min((e["spacing"] for e in spaced), default=float(MIN_BAR_SPACING))
    add("Bar spacing >= 75 mm in every layer", "spacing", ok=min_s >= MIN_BAR_SPACING,
        actual=min_s, allowable=MIN_BAR_SPACING, relation=">=", unit="mm")
    locked_sp = [e for e in log if e.get("s_locked")]
    if locked_sp:
        worst = max(locked_sp, key=lambda e: e["spacing"] - e["s_cap"])
        add("Locked spacing <= min(3d, 300 mm) (5d / 450 mm for distribution)", "spacing_cap", ok=worst["spacing"] <= worst["s_cap"] + TOL,
            actual=worst["spacing"], allowable=worst["s_cap"], unit="mm")
    flex = [e for e in log if "util_flex" in e]
    if flex:
        w = max(flex, key=lambda e: e["util_flex"])
        add("Flexure: U = R / R_lim (worst section)", "flexure", util=w["util_flex"], actual=w["R"],
            allowable=w["R_lim"], unit="MPa",
            note="section over-reinforced (R > R_lim); steel shown is indicative" if w["util_flex"] > 1.0 else "")
        extra = [e for e in log if e.get("s_locked") and "util_flex" not in e and e.get("util_steel", 0) > 1.0 + TOL]
        w = max(flex + extra, key=lambda e: e["util_steel"])
        add("Steel: U = Ast,reqd / Ast,prov (worst strip)", "steel", util=w["util_steel"], actual=w["Ast_reqd"],
            allowable=w["Ast_prov"], unit="mm2/m")
    dfl = a["defl"]
    add("Deflection: U = (l/d)prov / (l/d)max", "deflection", util=dfl["util"], actual=dfl["ld_prov"],
        allowable=dfl["ld_max"], unit="-")
    if "shear" in a:
        sh = a["shear"]
        add("One-way shear: U = tau_v / min(k tau_c, 0.5 tau_c,max)", "shear", util=sh["util"], actual=sh["tau_v"],
            allowable=min(sh["k_tau_c"], sh["tau_max_limit"]), unit="MPa")
    else:                                                    # Module C
        add("Minimum thickness (IS 456 Cl. 31.2.1)", "thickness", ok=D + TOL >= a["D_req"], actual=D,
            allowable=a["D_req"], relation=">=", unit="mm")
        for key, label in (("pc_col", "Punching shear at the column"), ("pc_drop", "Punching shear at the drop-panel edge")):
            pc = a.get(key)
            if not pc:
                continue
            u = pc["util"]
            if u <= _u() + TOL:
                lvl, note = "pass", ""
            elif u <= _ps() + TOL:
                lvl, note = "pass", f"closed stirrups required ({_u():.2f} < tau_v2/tau_c2 <= {_ps():.2f})"
            elif u <= 1.5 + TOL:
                lvl, note = "low_margin", "closed stirrups required; within the 1.5 tau_c2 code limit but above the utilisation target"
            else:
                lvl, note = "fail", "tau_v2 > 1.5 tau_c2 (Cl. 31.6.3)"
            add(f"{label}: U = tau_v2 / tau_c2", "punching", util=u, level=lvl, actual=pc["tau_v2"],
                allowable=pc["tau_c2"], unit="MPa", note=note)
    return out


def _drop_key(obj: Any, key: str) -> Any:
    """Remove ``key`` from every dictionary nested in ``obj`` (in place) and return ``obj``."""
    if isinstance(obj, dict):
        obj.pop(key, None)
        for v in obj.values():
            _drop_key(v, key)
    elif isinstance(obj, list):
        for v in obj:
            _drop_key(v, key)
    return obj


def _check_overshoot(chk: Dict[str, Any]) -> float:
    """How far a failed check is beyond its limit (>= 1.0 means failed), used to rank candidate bar sizes."""
    if chk["ok"]:
        return 0.0
    if chk.get("util") is not None:
        return float(chk["util"])
    a, b = chk["actual"], chk["allowable"]
    return (a / b if chk["relation"] == "<=" else b / a) if a > 0 and b > 0 else 99.0


def _fixed_suggestions(c: Dict[str, Any], failed: List[Dict[str, Any]], D: int, ph: Dict[str, int],
                       D_auto: Optional[int]) -> List[str]:
    """Actionable recommendations for the failed checks."""
    kinds = {f["kind"] for f in failed}
    fck, fy = c["fck_used"], c["fy"]
    grade = f"M{fck + 5} / M{fck + 10}" if fck <= 35 else "a higher grade"
    out: List[str] = []
    if "flexure" in kinds:
        out.append(f"Flexure (R > R_lim): increase the concrete grade (for example from M{fck} to {grade}) "
                   f"or increase the slab depth D above {D} mm.")
    if "steel" in kinds:
        out.append("Steel utilisation (Ast,reqd > Ast,prov): use a larger bar diameter or a closer spacing "
                   f"(minimum 75 mm), unlock the spacing input(s), or increase the slab depth D above {D} mm.")
    if "deflection" in kinds:
        tips = [f"increase the concrete grade (M{fck} to {grade})"]
        if fy > 415:
            tips.append(f"use Fe 415 instead of Fe {fy} (a lower service stress fs gives a higher kt)")
        tips += ["add compression reinforcement", f"increase the slab depth D above {D} mm"]
        out.append("Deflection control (l/d): " + "; ".join(tips) + ".")
    if "shear" in kinds or "punching" in kinds:
        what = "Punching shear" if "punching" in kinds else "One-way shear"
        tips = [f"increase the concrete grade (M{fck} to {grade})"]
        if c.get("support_type") == SUPPORT_COLUMN:
            tips.append("add drop panels or column capitals (or enlarge them)")
        tips.append(f"increase the slab depth D above {D} mm")
        out.append(f"{what}: " + "; ".join(tips) + ".")
    if "thickness" in kinds:
        out.append(f"Minimum thickness (Cl. 31.2.1): increase D, or add / enlarge drop panels; D = {D} mm is below the "
                   "thickness required for deflection control.")
    if "spacing" in kinds:
        bigger = [b for b in bars_up_to(D) if b > ph["bot"]]
        if bigger:
            out.append(f"Bar congestion (spacing < 75 mm): switch to a larger bar diameter (up to {bigger[-1]} mm, "
                       f"phi <= D/8 = {D / 8.0:.1f} mm) unless it is locked, or increase the concrete grade / slab depth.")
        else:
            out.append(f"Bar congestion (spacing < 75 mm): the bar size is already the largest allowed (phi <= D/8 = "
                       f"{D / 8.0:.1f} mm); increase the concrete grade or the slab depth D.")
    if "bar_size" in kinds:
        out.append(f"Bar size (Cl. 26.5.2.2): a locked bar diameter exceeds D/8 = {D / 8.0:.1f} mm; choose a smaller "
                   "diameter (or Auto) or increase D.")
    if "spacing_cap" in kinds:
        out.append("Locked spacing exceeds min(3d, 300 mm) (Cl. 26.3.3): reduce the locked spacing or set it to Auto.")
    if "constructability" in kinds:
        out.append(f"Constructability: D = {D} mm is too thin for the cover and bars (needs D >= cover + phi/2 + 50 mm); "
                   "increase D or choose a smaller bar.")
    if D_auto:
        out.append(f"For reference, the automatic design needs D = {D_auto} mm for these inputs "
                   "(set Desired Slab Thickness to 0 to run it).")
    return out


def _fixed_core(c, attempt_fn, D_start, build_fn, base_warnings):
    """
    Fixed-Depth (site-restricted) design and audit at D = ``D_fixed`` for the grade in ``c["fck_used"]``.

    * Every allowed bar-size combination is tried (locked groups fixed; Auto groups from 10 mm upwards).  The
      sizing helpers run in diagnostic mode (no early exit): the spacing is optimised in 25 mm steps (>= 75 mm)
      and tightened for l/d until every U <= 0.90 where possible.
    * Each check is classed PASS (U <= 0.90), LOW MARGIN (0.90 < U <= 1.00) or FAIL (U > 1.00).
    * status stays "PASS" when nothing fails; ``verdict`` is "PASS" or "PASS (Low Margin — <10% Site Reserve)".
      status is "FAIL" otherwise, with the complete design, the check table and suggestions.
    """
    D = int(round(c["D_fixed"]))
    warnings = list(base_warnings)
    if c.get("D_min"):
        warnings.append("Minimum overall depth (D_min) is ignored because a fixed depth was requested.")

    cands = _phi_combos(c, D)
    if not cands:          # D < 64 mm: no bar satisfies phi <= D/8; keep the locked / smallest sizes for the audit
        cands = [{"bot": c["phi_bot"] or 8, "top": c["phi_top"] or c["phi_bot"] or 8, "dist": int(c["phi_dist"])}]
    evaluated: List[Dict[str, Any]] = []
    for ph in cands:
        log: List[Dict[str, Any]] = []
        token = _DIAG.set(log)
        try:
            att = attempt_fn(c, D, ph)
        finally:
            _DIAG.reset(token)
        if att.get("status") != "OK" or "defl" not in att:
            continue
        att["_log"] = log
        att["_checks"] = _fixed_checks(c, att, D)
        att["_ph"] = ph
        for e in log:                                       # internal markers; the checks above already used them
            e.pop("flags", None)
        evaluated.append(att)
    if not evaluated:
        msg = (f"Fixed depth D = {D} mm is too thin to place the reinforcement (effective depth <= 0 for every "
               f"permitted bar size). Increase D or reduce the cover / bar size.")
        return {"status": STATUS_FAIL, "mode": "fixed", "message": msg, "warnings": _dedupe(warnings),
                "fixed_depth": {"D_fixed": D, "checks": [], "failed": [msg], "suggestions": [msg]}}

    def rank(item):
        idx, att = item
        failed = [k for k in att["_checks"] if not k["ok"]]
        lows = [k for k in att["_checks"] if k["level"] == "low_margin"]
        return (len(failed), max([_check_overshoot(k) for k in failed], default=0.0), len(lows), idx)

    best = min(enumerate(evaluated), key=rank)[1]
    checks = best["_checks"]
    failed = [k for k in checks if not k["ok"]]
    lows = [k for k in checks if k["level"] == "low_margin"]
    res = _drop_key(build_fn(c, best, D, warnings), "flags")   # internal markers stay out of the result
    if res["status"] != STATUS_PASS:                       # e.g. DDM load-ratio rule routes to EFM
        res["mode"] = "fixed"
        return res

    # the build functions assume a converged design; put the true check results in the audit block
    aud = res["audit"]
    flags = {k["kind"]: k["ok"] for k in checks}
    aud["deflection_ok"] = best["defl"]["ok"]
    if "shear_ok" in aud:
        aud["shear_ok"] = flags.get("shear", True)

    notes = list(res.get("warnings", []))
    for e in best["_log"]:
        if "tightened_from" in e:
            notes.append(f"Main-bar spacing tightened from {e['tightened_from']} mm to {e['spacing']} mm c/c "
                         f"(phi {e['phi']} mm) to raise Ast,prov and kt for the l/d check.")
    if lows:
        notes.append("LOW MARGIN: " + "; ".join(f"{k['name']} (U = {k['util']:.2f})" for k in lows)
                     + f" - the {_u():.2f} utilisation target cannot be met at this fixed depth.")
    res["warnings"] = _dedupe(notes)

    D_auto = None
    if failed:
        ref = run_bounded_loop({**c, "ddm_conditions": list(c.get("ddm_conditions", []))},
                               attempt_fn, D_start, build_fn, base_warnings)
        if ref.get("status") == STATUS_PASS:
            D_auto = ref["D"]
    res["mode"] = "fixed"
    res["verdict"] = verdict_low_margin(_u()) if (lows and not failed) else VERDICT_PASS
    res["fixed_depth"] = {
        "D_fixed": D, "phi_tried": sorted({p["bot"] for p in cands}), "phi_selected": best["phi_bot"],
        "phi_sets": cands, "checks": checks,
        "failed": [k["name"] for k in failed], "low_margin": [k["name"] for k in lows],
        "all_passed": not failed,
        "auto_design_depth_mm": D_auto,
        "suggestions": _fixed_suggestions(c, failed, D, best["_ph"], D_auto) if failed else [],
    }
    if failed:
        res["status"] = STATUS_FAIL
        res["verdict"] = "FAIL"
        res["message"] = (f"Fixed depth D = {D} mm does not satisfy: "
                          + "; ".join(k["name"] for k in failed) + ". See the audit table and suggestions.")
    return res


def run_fixed_depth(c, attempt_fn, D_start, build_fn, base_warnings):
    """
    Fixed-depth design.  A locked grade is used as given.  With the concrete grade on Auto the grade starts
    at the IS 456 Table 5 minimum for the exposure and steps M20 -> M25 -> M30 -> M35 -> M40 ONLY while
    flexure (R/R_lim), shear or punching still exceed U = 0.90.
    """
    if not c.get("fck_auto"):
        return _fixed_core(c, attempt_fn, D_start, build_fn, base_warnings)
    grades = [g for g in SUPPORTED_FCK if g >= c["fck_min"]]
    res: Dict[str, Any] = {}
    for g in grades:
        cg = {**c, "fck_used": g, "ddm_conditions": list(c.get("ddm_conditions", []))}
        res = _fixed_core(cg, attempt_fn, D_start, build_fn, base_warnings)
        fd = res.get("fixed_depth")
        if not fd or not fd.get("checks"):
            return res
        sens = [k for k in fd["checks"] if k["kind"] in ("flexure", "shear", "punching") and k["level"] != "pass"]
        if not sens:
            break
    if res.get("fck_used") and res["fck_used"] != c["fck_min"]:
        res["warnings"] = _dedupe(list(res.get("warnings", [])) + [
            f"Auto concrete grade stepped from M{c['fck_min']} (IS 456 Table 5 minimum) to M{res['fck_used']} "
            f"only to bring flexure / shear / punching within the {_u():.2f} utilisation limit."])
    return res


# ---------------------------------------------------------------------------
# 5. MODULE B -- two-way slabs on walls / stiff beams (Chapter 11, Sec. 11.2)
# ---------------------------------------------------------------------------
def two_way_ld_basic(cfg: Optional[Dict[str, Any]]) -> float:
    """
    (l/d)basic for the SHORT span (rulebook B1: 20 SS, 26 continuous, 23 two
    adjacent edges discontinuous).  Set by the continuity of the two LONG edges
    (the supports of the short span); never above 23 unless the panel is interior.
    """
    if cfg is None:
        return 20.0
    if cfg["nd"] == 0:
        return 26.0
    cont_long = sum(1 for e in (cfg["l1"], cfg["l2"]) if e == "C")
    return min({2: 26.0, 1: 23.0, 0: 20.0}[cont_long], 23.0)


def _torsion_schedule(
    cfg: Dict[str, Any], lx: float, dx: float, D: float, phi: int, Ast_x_prov: float, lock: bool = False
) -> Optional[Dict[str, Any]]:
    """Explicit 4-layer corner torsion mesh (rulebook B3, IS 456 Cl. D-1.8)."""
    mesh = ceil_to_5(0.2 * lx)
    counts = {"discontinuous": 0, "mixed": 0, "continuous": 0}
    for s_edge in (cfg["s1"], cfg["s2"]):
        for l_edge in (cfg["l1"], cfg["l2"]):
            f = torsion_corner_factor(s_edge, l_edge)
            counts["discontinuous" if f == 0.75 else ("mixed" if f == 0.375 else "continuous")] += 1

    texts = {
        "discontinuous": "Not required (no corner where two discontinuous edges meet)",
        "mixed": "Not required (no corner with one continuous and one discontinuous edge)",
    }
    details: Dict[str, Any] = {"discontinuous": None, "mixed": None}
    for key, factor in (("discontinuous", 0.75), ("mixed", 0.375)):
        if counts[key] == 0:
            continue
        Ast_t = factor * Ast_x_prov
        sized = size_bars(Ast_t, phi, D, min(3.0 * dx, 300.0), lock=lock)
        if sized is None:
            return None
        n_bars = math.ceil(0.2 * lx / sized["spacing"] - 1e-9) + 1
        text = (f"4 layers of {n_bars}-{sized['phi']}mm @ {sized['spacing']}mm c/c "
                f"over ({mesh} x {mesh}) mm [{factor:g} Ast,x+ per layer]")
        details[key] = {"corners": counts[key], "factor": factor, "Ast_per_layer": round(Ast_t, 1),
                        "n_bars": n_bars, "text": text, **sized}
        texts[key] = text
    return {
        "mesh_zone_mm": f"{mesh} x {mesh}",
        "mesh_zone_size_mm": mesh,
        "discontinuous_corner": texts["discontinuous"],
        "mixed_corner": texts["mixed"],
        "corner_counts": counts,
        "details": details,
    }


def _discontinuous_edge_steel(
    cfg: Dict[str, Any], xb: Dict[str, Any], yb: Dict[str, Any], phi: int, D: float,
    dx: float, dy: float, lx: float, ly: float, lock: bool = False,
    s_short: int = 0, s_long: int = 0,
) -> Optional[Dict[str, Any]]:
    """Top steel at discontinuous edges: 0.5 Ast,midspan extending 0.1 l into the span (rulebook B3)."""
    out: Dict[str, Any] = {"short_span_bars_at_long_edges": None, "long_span_bars_at_short_edges": None}
    n_long = sum(1 for e in (cfg["l1"], cfg["l2"]) if e == "D")
    n_short = sum(1 for e in (cfg["s1"], cfg["s2"]) if e == "D")
    if n_long:
        s = size_bars(0.5 * xb["Ast_prov"], phi, D, min(3.0 * dx, 300.0), lock=lock, s_lock=s_short)
        if s is None:
            return None
        out["short_span_bars_at_long_edges"] = {**s, "edges": n_long, "extent_mm": ceil_to_5(0.1 * lx)}
    if n_short:
        s = size_bars(0.5 * yb["Ast_prov"], phi, D, min(3.0 * dy, 300.0), lock=lock, s_lock=s_long)
        if s is None:
            return None
        out["long_span_bars_at_short_edges"] = {**s, "edges": n_short, "extent_mm": ceil_to_5(0.1 * ly)}
    return out


def _two_way_attempt(c: Dict[str, Any], D: float, ph: Dict[str, int]) -> Dict[str, Any]:
    """Full Module B design at a given (D, bar sizes): bottom bars phi_bot, top bars phi_top."""
    fck, fy = c["fck_used"], c["fy"]
    cfg = c["panel_cfg"]
    restrained = c["use_table26"]
    viol = _phi_violation(c, ph, D)
    if viol and _DIAG.get() is None:
        return {"status": "DEPTH_FAIL", "reason": viol}
    phi, phi_t = ph["bot"], ph["top"]
    ex = _exposure(c, fck, max(phi, phi_t))
    cover = ex["cover"]
    dx = D - cover - phi / 2.0
    dy = dx - phi                     # long-span bars sit above the short-span bars
    dx_t = D - cover - phi_t / 2.0    # top (hogging) layers
    dy_t = dx_t - phi_t
    if min(dy, dy_t) <= 0:
        return {"status": "DEPTH_FAIL"}

    lxn, lyn, bs = c["lxn"], c["lyn"], c["bs"]
    lx = min(lxn + dx, lxn + bs)
    ly = max(min(lyn + dy, lyn + bs), lx)     # keep r = ly/lx >= 1 for square panels
    r = ly / lx
    lx_m = lx / 1000.0
    warns = list(ex["warnings"])

    w_sw = 25.0 * D / 1000.0
    wu = 1.5 * (w_sw + c["w_FF"]) + 1.5 * c["w_LL"]

    # B2: moment coefficients
    if restrained:
        co, cw = get_table26_coeffs(c["panel_type_no"], r)
        warns += cw
        note = f"Two-Way Restrained Slab ({c['boundary_type']})"
    else:
        co = rankine_grashoff_coeffs(r)
        note = "Two-Way Simply Supported Slab (Corners Unrestrained, Rankine-Grashoff)"
    ax_pos, ax_neg = co["alpha_x_pos"], co["alpha_x_neg"]
    ay_pos, ay_neg = co["alpha_y_pos"], co["alpha_y_neg"]
    Mux_pos, Mux_neg = ax_pos * wu * lx_m ** 2, ax_neg * wu * lx_m ** 2
    Muy_pos, Muy_neg = ay_pos * wu * lx_m ** 2, ay_neg * wu * lx_m ** 2

    # B3: middle-strip steel (bottom both ways; top at continuous edges)
    flex: Dict[str, Dict[str, Any]] = {
        "x_bot": design_flexural_strip(Mux_pos, dx, D, fck, fy, phi, s_fixed=_sp(c, "s_bot_short")),
        "y_bot": design_flexural_strip(Muy_pos, dy, D, fck, fy, phi, s_fixed=_sp(c, "s_bot_long")),
    }
    if Mux_neg > 0:
        flex["x_top"] = design_flexural_strip(Mux_neg, dx_t, D, fck, fy, phi_t, s_fixed=_sp(c, "s_top_short"))
    if Muy_neg > 0:
        flex["y_top"] = design_flexural_strip(Muy_neg, dy_t, D, fck, fy, phi_t, s_fixed=_sp(c, "s_top_long"))
    if any(f["status"] == "DEPTH_FAIL" for f in flex.values()):
        return {"status": "DEPTH_FAIL",
                "reason": next(f.get("reason", "") for f in flex.values() if f["status"] == "DEPTH_FAIL")}
    if any(f["status"] == "CONGESTION" for f in flex.values()):
        return {"status": "CONGESTION"}
    xb, yb = flex["x_bot"], flex["y_bot"]
    _tighten_for_deflection(xb, lx, dx, two_way_ld_basic(cfg if restrained else None), fy)

    # B3: edge strips carry Ast,min only (distribution-bar group)
    Ast_min = get_flexure_limits(fy, fck)["min_pt"] / 100.0 * 1000.0 * D
    dlock, dstart = bool(ph["dist"]), ph["dist"] or AUTO_PHI_DIST_START
    edge_x = size_bars(Ast_min, dstart, D, min(3.0 * dx, 300.0), lock=dlock)
    edge_y = size_bars(Ast_min, dstart, D, min(3.0 * dy, 300.0), lock=dlock)
    if edge_x is None or edge_y is None:
        return {"status": "CONGESTION"}
    edge_strips = {
        "short_span_bars": {**edge_x, "edge_strip_width_mm": round(0.125 * ly), "middle_strip_width_mm": round(0.75 * ly)},
        "long_span_bars": {**edge_y, "edge_strip_width_mm": round(0.125 * lx), "middle_strip_width_mm": round(0.75 * lx)},
    }

    disc_top = None
    torsion = None
    if restrained:
        disc_top = _discontinuous_edge_steel(cfg, xb, yb, phi_t, D, dx_t, dy_t, lx, ly, lock=bool(c["phi_top"]),
                                         s_short=_sp(c, "s_top_short"), s_long=_sp(c, "s_top_long"))
        torsion = _torsion_schedule(cfg, lx, dx, D, phi, xb["Ast_prov"], lock=bool(c["phi_bot"]))
        if disc_top is None or torsion is None:
            return {"status": "CONGESTION"}

    # Check 1: deflection on the short span (governing)
    ld_basic = two_way_ld_basic(cfg if restrained else None)
    defl, kt_warn = deflection_check(lx, dx, ld_basic, xb["pt_prov"], xb["Ast_reqd"], xb["Ast_prov"], fy)

    # Check 2: one-way shear with d_av = (dx + dy)/2  (rulebook Check 2 / Eq. 11.14)
    d_av = 0.5 * (dx + dy)
    Vu = max(wu * (0.5 * lxn / 1000.0 - d_av / 1000.0), 0.0)
    support_steel = flex.get("x_top", xb)
    shear, tau_warn = shear_check(Vu, d_av, D, support_steel["pt_prov"], fck)
    main = [f for f in flex.values()]

    return {
        "status": "OK", "phi": phi, "phi_bot": phi, "phi_top": phi_t, "phi_dist": edge_x["phi"],
        "cover": cover, "dx": dx, "dy": dy,
        "lx": lx, "ly": ly, "lx_m": lx_m, "r": r, "w_sw": w_sw, "wu": wu, "note": note,
        "alphas": {"alpha_x_pos": ax_pos, "alpha_x_neg": ax_neg, "alpha_y_pos": ay_pos, "alpha_y_neg": ay_neg},
        "moments": {"Mux_pos": round(Mux_pos, 2), "Mux_neg": round(Mux_neg, 2),
                    "Muy_pos": round(Muy_pos, 2), "Muy_neg": round(Muy_neg, 2)},
        "flex": flex, "edge_strips": edge_strips, "disc_top": disc_top, "torsion": torsion,
        "defl": defl, "shear": shear,
        "checks": {"deflection (l/d)": defl["ok_margin"], "one-way shear": shear["ok_margin"]},
        "util": {"flexure": max(f["util_flex"] for f in main), "steel": max(f["util_steel"] for f in main),
                 "deflection": defl["util"], "shear": shear["util"]},
        "warnings": warns + kt_warn + tau_warn,
    }


def design_two_way(c: Dict[str, Any], base_warnings: List[str]) -> Dict[str, Any]:
    """Module B controller: trial depth (B1) + bounded auto-design loop."""
    phi = c["phi_bot"] or AUTO_PHI_START
    c["top_used"] = True
    cover0 = _exposure(c, c["fck_used"], max(phi, c["phi_top"] or 0))["cover"]
    cfg = c["panel_cfg"] if c["use_table26"] else None
    d_min_pre = ceil_to_5(cover0 + phi / 2.0 + 50.0)   # pre-flight: D_initial >= Cmin + phi/2 + 50

    if c["lxn"] <= 3500.0 and c["w_LL"] <= 3.0:
        simply_supported = cfg is None or cfg["nd"] == 4
        if c["fy"] == 250:
            ratio = 35.0 if simply_supported else 40.0
        else:
            ratio = 28.0 if simply_supported else 32.0
        D_start = max(ceil_to_5(c["lxn"] / ratio), d_min_pre)          # Eq. 11.1 shortcut
    else:
        d_trial = c["lxn"] / (two_way_ld_basic(cfg) * 1.5)             # kt ~ 1.5
        D_start = max(ceil_to_5(d_trial + cover0 + phi / 2.0), d_min_pre)

    return _run_mode(c, _two_way_attempt, D_start, _build_two_way_result, base_warnings)


def _build_two_way_result(c: Dict[str, Any], a: Dict[str, Any], D: int, base_warnings: List[str]) -> Dict[str, Any]:
    warnings = list(base_warnings) + a["warnings"]
    warnings += _phi_notes(c, a)
    flex, defl, shear = a["flex"], a["defl"], a["shear"]
    return {
        "status": STATUS_PASS,
        "module": "B",
        "classification": a["note"],
        "D": D,
        "cover": a["cover"],
        "dx": round(a["dx"], 1),
        "dy": round(a["dy"], 1),
        "lx_m": round(a["lx_m"], 3),
        "r": round(a["r"], 3),
        "wu": round(a["wu"], 2),
        "w_sw": round(a["w_sw"], 3),
        "fck_used": c["fck_used"],
        "phi": a["phi"], "phi_bot": a["phi_bot"], "phi_top": a["phi_top"], "phi_dist": a["phi_dist"],
        "utilisation": a["util"],
        "Vu": shear["Vu"],
        "alphas": a["alphas"],
        "moments": a["moments"],
        "reinf_short": flex["x_bot"],
        "reinf_short_top": flex.get("x_top"),
        "reinf_long": flex["y_bot"],
        "reinf_long_top": flex.get("y_top"),
        "reinf_dist": None,
        "edge_strips": a["edge_strips"],
        "discontinuous_edge_top": a["disc_top"],
        "torsion_mesh": a["torsion"],
        "anchorage_Ld_mm": None,
        "audit": {
            "ld_prov": defl["ld_prov"], "ld_max": defl["ld_max"], "ld_basic": defl["ld_basic"],
            "kt": defl["kt"], "fst": defl["fst"],
            "tau_v": shear["tau_v"], "k": shear["k"], "tau_c": shear["tau_c"],
            "k_tau_c": shear["k_tau_c"], "tau_max_limit": shear["tau_max_limit"],
            "deflection_ok": True, "shear_ok": True,
        },
        "notes": ["At a continuous edge shared with another panel, design the top steel for the larger of the two "
                  "panels' hogging moments (no moment redistribution)."],
        "warnings": _dedupe(warnings),
    }


# ---------------------------------------------------------------------------
# 6. MODULE C -- column-supported slabs: flat plates and flat slabs
#    (Sections 11.5-11.8; IS 456 Cl. 31)
# ---------------------------------------------------------------------------
def flat_slab_min_thickness(
    ln: float, fy: int, D: float, drop_active: bool, xd: float, Dd: float, edge_increase: bool
) -> float:
    """
    C1 minimum thickness for deflection control (Eq. 11.25-11.26), ln = longer clear span (mm).
    Flat plate / capitals:  D >= ln (0.6 + fy/1000) / 30
    Drop panels (Dd > D):   D >= ln (0.6 + fy/1000) / [30 {1 + (2 xd/ln)(Dd - D)/D}]
    +10 % when a discontinuous edge has no stiff edge beam (alpha_b < 0.8); never below 125 mm.
    """
    base = ln * (0.6 + fy / 1000.0)
    if drop_active:
        D_req = base / (30.0 * (1.0 + (2.0 * xd / ln) * (Dd - D) / D))
    else:
        D_req = base / 30.0
    if edge_increase:
        D_req *= 1.10
    return max(D_req, float(FLAT_SLAB_MIN_D))


def punching_check(
    *, wu: float, panel_area_m2: float, c1: float, c2: float, d: float, fck: int, fy: int,
    M1_kNm: float, M2_kNm: float, shear_factor: float = 1.0,
) -> Dict[str, Any]:
    """
    C3 punching (two-way) shear at an INTERIOR support, IS 456 Cl. 31.6.

    b1 = c1 + d, b2 = c2 + d; critical perimeter bo = 2 (b1 + b2) at d/2 from the face.
    Vu2 = shear_factor * wu * (panel area - b1*b2);  tau_v2 = Vu2/(bo d) + gamma_v M c / Jc
    with gamma_f = 1 / [1 + (2/3) sqrt(b_dir / b_perp)],  gamma_v = 1 - gamma_f,
    Jc = d b^3/6 + b d^3/6 + d b_perp b^2/2,  c = b/2.  M1 acts along c1 (x), M2 along c2 (y);
    the governing direction is reported.
    tau_c2 = ks 0.25 sqrt(fck),  ks = min(0.5 + beta_c, 1.0),  beta_c = min(c1,c2)/max(c1,c2).
    Site-reserve rule: U_punch = tau_v2 / tau_c2.
    PASS (no stirrups) if U <= 0.90;  REINF if U <= 1.5 (Asv = (tau_v2 - 0.5 tau_c2) bo d / 0.87 fy), where
    U <= 1.35 (= 0.90 x 1.5) keeps the 10 % reserve and 1.35 < U <= 1.5 is flagged ``low_margin``;  else FAIL.
    """
    b1, b2 = c1 + d, c2 + d
    bo = 2.0 * (b1 + b2)
    Vu2 = shear_factor * wu * (panel_area_m2 - b1 * b2 / 1e6)
    tau_shear = Vu2 * 1000.0 / (bo * d)

    def moment_stress(M_kNm: float, b_dir: float, b_perp: float) -> Tuple[float, float, float]:
        gamma_f = 1.0 / (1.0 + (2.0 / 3.0) * math.sqrt(b_dir / b_perp))
        gamma_v = 1.0 - gamma_f
        Jc = d * b_dir ** 3 / 6.0 + b_dir * d ** 3 / 6.0 + d * b_perp * b_dir ** 2 / 2.0
        return gamma_v * M_kNm * 1e6 * (b_dir / 2.0) / Jc, gamma_f, Jc

    t1, g1, J1 = moment_stress(M1_kNm, b1, b2)
    t2, g2, J2 = moment_stress(M2_kNm, b2, b1)
    tau_m, governing = (t1, "x") if t1 >= t2 else (t2, "y")
    tau_v2 = tau_shear + tau_m

    beta_c = min(c1, c2) / max(c1, c2)
    ks = min(0.5 + beta_c, 1.0)
    tau_c2 = ks * 0.25 * math.sqrt(fck)

    util = tau_v2 / tau_c2
    if util <= _u() + TOL:
        status = "PASS"
    elif util <= 1.5 + TOL:
        status = "REINF"
    else:
        status = "FAIL"
    low_margin = status == "REINF" and util > _ps() + TOL
    Asv = (tau_v2 - 0.5 * tau_c2) * bo * d / (0.87 * fy) if status == "REINF" else None
    return {
        "status": status, "d": round(d, 1), "bo": round(bo, 1),
        "Vu2": round(Vu2, 2), "tau_shear": round(tau_shear, 3), "tau_moment": round(tau_m, 3),
        "governing_moment_direction": governing,
        "gamma_f_x": round(g1, 3), "gamma_f_y": round(g2, 3),
        "M_unbalanced_x": round(M1_kNm, 2), "M_unbalanced_y": round(M2_kNm, 2),
        "beta_c": round(beta_c, 3), "ks": round(ks, 3),
        "tau_v2": round(tau_v2, 3), "tau_c2": round(tau_c2, 3),
        "ratio": round(util, 3), "util": round(util, 3), "low_margin": low_margin,
        "Asv_mm2": round(Asv, 1) if Asv is not None else None,
    }


def _ddm_direction(
    l1: float, l2: float, ln: float, wu: float, pos_key: Optional[str],
    d: float, D: float, phi: int, fck: int, fy: int, phi_t: Optional[int] = None, s_fixed: int = 0,
) -> Dict[str, Any]:
    """
    DDM for one direction: Mo = wu l2 ln^2 / 8, longitudinal split (Cl. 31.4.3),
    column-strip / middle-strip split (Cl. 31.5.5), then Module A3 per strip.
    """
    Mo = wu * (l2 / 1000.0) * (ln / 1000.0) ** 2 / 8.0
    if pos_key is None:
        co = {"int_neg": DDM_INTERIOR_SPAN["neg"], "pos": DDM_INTERIOR_SPAN["pos"], "ext_neg": 0.0}
    else:
        co = DDM_END_SPAN[pos_key]
    totals = {"neg_int": co["int_neg"] * Mo, "pos": co["pos"] * Mo, "neg_ext": co["ext_neg"] * Mo}

    b_cs = 0.5 * min(l1, l2)            # 0.25 min(l1, l2) on each side of the column line
    b_ms = l2 - b_cs
    share = DDM_COLUMN_STRIP_SHARE
    strip_moments = {
        "column": {k: share[k] * totals[k] for k in totals},
        "middle": {k: (1.0 - share[k]) * totals[k] for k in totals},
    }
    widths = {"column": b_cs, "middle": b_ms}

    out: Dict[str, Any] = {
        "status": "OK", "Mo": round(Mo, 2), "l1": round(l1), "l2": round(l2), "ln": round(ln),
        "totals": {k: round(v, 2) for k, v in totals.items()},
    }
    for strip in ("column", "middle"):
        res: Dict[str, Any] = {"width_mm": round(widths[strip])}
        for loc, M_total in strip_moments[strip].items():
            if M_total <= 1e-9:
                res[loc] = None
                continue
            hog = loc != "pos"                                   # hogging (top) vs sagging (bottom) steel
            ph_s = (phi_t if phi_t else phi) if hog else phi
            d_s = d + (phi - ph_s) / 2.0                         # top layer: own bar size
            f = design_flexural_strip(M_total / (widths[strip] / 1000.0), d_s, D, fck, fy, ph_s, s_fixed=s_fixed)
            if f["status"] != "OK":
                return {"status": f["status"], "reason": f.get("reason", "")}
            res[loc] = {**f, "M_strip_kNm": round(M_total, 2)}
        out[f"{strip}_strip"] = res
    return out


def _unbalanced_moment(Mo: float, wu_LL: float, l2: float, ln: float, pos_key: Optional[str]) -> float:
    """
    Gravity unbalanced moment at the interior column (kN.m).
    Pattern-loading estimate 0.07[(wDL + 0.5 wLL) - wDL] l2 ln^2 = 0.035 wLL l2 ln^2 (equal spans),
    and, for an end span, the difference of the two adjoining negative moments.
    """
    pattern = 0.035 * wu_LL * (l2 / 1000.0) * (ln / 1000.0) ** 2
    if pos_key is None:
        return pattern
    diff = max(DDM_END_SPAN[pos_key]["int_neg"] - DDM_INTERIOR_SPAN["neg"], 0.0) * Mo
    return max(pattern, diff)


def _flat_attempt(c: Dict[str, Any], D: float, ph: Dict[str, int]) -> Dict[str, Any]:
    """Module C design at a given (D, bar sizes): C1 thickness, DDM flexure, punching shear."""
    fck, fy = c["fck_used"], c["fy"]
    viol = _phi_violation(c, ph, D)
    if viol and _DIAG.get() is None:
        return {"status": "DEPTH_FAIL", "reason": viol}
    phi, phi_t = ph["bot"], ph["top"]
    ex = _exposure(c, fck, max(phi, phi_t))
    cover = ex["cover"]
    dx = D - cover - phi / 2.0
    dy = dx - phi
    d_avg = D - cover - phi
    if dy <= 0:
        return {"status": "DEPTH_FAIL"}
    warns = list(ex["warnings"])

    c1e, c2e = c["c1_eff"], c["c2_eff"]
    lx_cc, ly_cc = c["lx_cc"], c["ly_cc"]
    xd = c["xd"]
    drop_active = c["has_drop"]
    proj_user = c["drop_projection"] if drop_active else 0.0
    proj = max(proj_user, ceil_to_5(DROP_PROJECTION_MIN_FRACTION * D)) if drop_active else 0.0
    Dd = D + proj                                          # drop depth follows D as the loop steps it
    B1, B2 = c1e + 2.0 * xd, c2e + 2.0 * xd

    # loads (drop-panel weight smeared over the panel)
    w_drop = 25.0 * (Dd - D) / 1000.0 * (B1 * B2) / (lx_cc * ly_cc) if drop_active else 0.0
    wu_DL = 1.5 * (25.0 * D / 1000.0 + w_drop + c["w_FF"])
    wu_LL = 1.5 * c["w_LL"]
    wu = wu_DL + wu_LL

    # C1: minimum thickness for deflection control
    ln_long = max(c["lxn"], c["lyn"])
    D_req = flat_slab_min_thickness(ln_long, fy, D, drop_active, xd, Dd, c["edge_increase"])
    if D + TOL < D_req and _DIAG.get() is None:
        return {"status": "OK", "phi": phi, "checks": {"minimum thickness (C1)": False}}
    s_fx = int(c["s_fixed"] or 0)

    # C2: DDM flexure in both directions
    dirs: Dict[str, Dict[str, Any]] = {}
    for ax, l1, l2, ln, d, pos in (
        ("x", lx_cc, ly_cc, c["ln_x"], dx, c["pos_key_x"]),
        ("y", ly_cc, lx_cc, c["ln_y"], dy, c["pos_key_y"]),
    ):
        res = _ddm_direction(l1, l2, ln, wu, pos, d, D, phi, fck, fy, phi_t, s_fx)
        if res["status"] != "OK":
            return {"status": res["status"], "reason": res.get("reason", "")}
        dirs[ax] = res

    # Check 1 (rulebook Section 4): l/d on the longer span, kc = 0.9 for flat slabs without drop panels
    end_span = c["pos_key_x"] is not None or c["pos_key_y"] is not None
    long_ax = "y" if ly_cc >= lx_cc else "x"
    l_long, d_long = (ly_cc, dy) if long_ax == "y" else (lx_cc, dx)
    ten = dirs[long_ax]["column_strip"]["pos"]
    kc = 1.0 if drop_active else 0.9
    _tighten_for_deflection(ten, l_long, d_long, 23.0 if end_span else 26.0, fy, kc)
    defl, kt_warn = deflection_check(l_long, d_long, 23.0 if end_span else 26.0, ten["pt_prov"],
                                     ten["Ast_reqd"], ten["Ast_prov"], fy, kc)
    warns += kt_warn

    # C3: punching shear
    M_x = _unbalanced_moment(dirs["x"]["Mo"], wu_LL, ly_cc, c["ln_x"], c["pos_key_x"])
    M_y = _unbalanced_moment(dirs["y"]["Mo"], wu_LL, lx_cc, c["ln_y"], c["pos_key_y"])
    sf = FIRST_INTERIOR_SHEAR_FACTOR if end_span else 1.0
    area = lx_cc * ly_cc / 1e6
    d_col = (Dd - cover - phi) if drop_active else d_avg
    pc_col = punching_check(wu=wu, panel_area_m2=area, c1=c1e, c2=c2e, d=d_col, fck=fck, fy=fy,
                            M1_kNm=M_x, M2_kNm=M_y, shear_factor=sf)
    checks = {"minimum thickness (C1)": D + TOL >= D_req, "deflection (l/d)": defl["ok_margin"],
              "punching shear at column": pc_col["status"] != "FAIL" and not pc_col["low_margin"]}
    pc_drop = None
    if drop_active:
        pc_drop = punching_check(wu=wu, panel_area_m2=area, c1=B1, c2=B2, d=d_avg, fck=fck, fy=fy,
                                 M1_kNm=M_x, M2_kNm=M_y, shear_factor=sf)
        checks["punching shear at drop edge"] = pc_drop["status"] != "FAIL" and not pc_drop["low_margin"]

    strips = [e for dd in dirs.values() for sk in ("column_strip", "middle_strip")
              for e in dd[sk].values() if isinstance(e, dict) and "util_flex" in e]
    util = {"flexure": max(e["util_flex"] for e in strips), "steel": max(e["util_steel"] for e in strips),
            "deflection": defl["util"], "punching": max(pc_col["util"], pc_drop["util"] if pc_drop else 0.0)}

    return {
        "status": "OK", "phi": phi, "phi_bot": phi, "phi_top": phi_t, "phi_dist": 0, "util": util, "cover": cover, "dx": dx, "dy": dy, "d_avg": d_avg,
        "wu": wu, "wu_DL": wu_DL, "wu_LL": wu_LL, "w_drop": w_drop,
        "drop_active": drop_active, "Dd": Dd, "proj": proj, "proj_user": proj_user, "D_req": D_req, "dirs": dirs,
        "pc_col": pc_col, "pc_drop": pc_drop, "shear_factor": sf, "defl": defl,
        "checks": checks, "warnings": warns,
    }


def _efm_required(c: Dict[str, Any], failed: List[str], D_c1: float, warnings: List[str]) -> Dict[str, Any]:
    return {
        "status": STATUS_INFO,
        "module": "C",
        "route": "EFM",
        "message": (
            "Direct Design Method conditions not satisfied (" + "; ".join(failed) + "). The Equivalent Frame "
            "Method (Eq. 11.45-11.46) is required for this slab and is not automated by this engine. "
            f"Indicative minimum thickness from the C1 deflection rule: D >= {ceil_to_5(D_c1)} mm."
        ),
        "ddm_conditions": c.get("ddm_conditions", []),
        "D_min_C1": ceil_to_5(D_c1),
        "warnings": _dedupe(warnings),
    }


def design_flat_slab(c: Dict[str, Any], base_warnings: List[str]) -> Dict[str, Any]:
    """Module C controller: DDM applicability (C2), then the bounded loop on D."""
    fy = c["fy"]
    c1e = max(c["c1"], c["cap_c1"])
    c2e = max(c["c2"], c["cap_c2"])
    lx_cc, ly_cc = c["lxn"] + c1e, c["lyn"] + c2e
    warnings = list(base_warnings)

    ln_x, ln_y = c["lxn"], c["lyn"]
    if ln_x < 0.65 * lx_cc:
        ln_x = 0.65 * lx_cc
        warnings.append("Clear span l_n in x is below 0.65 l_1; l_n taken as 0.65 l_1 (Cl. 31.4.2.2).")
    if ln_y < 0.65 * ly_cc:
        ln_y = 0.65 * ly_cc
        warnings.append("Clear span l_n in y is below 0.65 l_1; l_n taken as 0.65 l_1 (Cl. 31.4.2.2).")

    has_drop = c["xd"] > 0
    if has_drop:
        B1, B2 = c1e + 2.0 * c["xd"], c2e + 2.0 * c["xd"]
        if B1 >= lx_cc or B2 >= ly_cc:
            return {"status": STATUS_ERROR, "message": "Drop panel plan size exceeds the panel; reduce x_d.",
                    "errors": ["Drop panel plan size exceeds the panel; reduce x_d."]}
        if c["xd"] + c1e / 2.0 < lx_cc / 6.0 or c["xd"] + c2e / 2.0 < ly_cc / 6.0:
            warnings.append("Drop panel extends less than l/6 from the column centre-line in at least one "
                            "direction (IS 456 Cl. 31.2.2).")

    pos_x = FLAT_PANEL_POSITIONS[c["panel_position_x"]]
    pos_y = FLAT_PANEL_POSITIONS[c["panel_position_y"]]
    edge_increase = (pos_x is not None or pos_y is not None) and c["alpha_edge_beam"] < 0.8
    c.update({
        "c1_eff": c1e, "c2_eff": c2e, "lx_cc": lx_cc, "ly_cc": ly_cc, "ln_x": ln_x, "ln_y": ln_y,
        "has_drop": has_drop, "pos_key_x": pos_x, "pos_key_y": pos_y, "edge_increase": edge_increase,
    })

    # C2: DDM applicability (load-ratio condition is evaluated at the converged D)
    r_cc = ly_cc / lx_cc
    conds = [
        ("N_spans >= 3 in each direction", c["n_spans"] >= 3 and c["n_spans_y"] >= 3),
        ("aspect ratio l_y/l_x <= 2.0", r_cc <= 2.0 + TOL),
        ("column offset <= 10 % of span", c["column_offset_pct"] <= 10.0 + TOL),
        ("successive span difference <= 1/3 of the longer span", c["span_diff_pct"] <= DDM_SPAN_DIFF_LIMIT_PCT + TOL),
        ("no lateral loads on the frame", not c["lateral_loads"]),
    ]
    c["ddm_conditions"] = [{"condition": k, "ok": bool(v)} for k, v in conds]
    failed = [k for k, v in conds if not v]
    if failed:
        D_c1 = flat_slab_min_thickness(max(c["lxn"], c["lyn"]), fy, 0.0, False, 0.0, 0.0, edge_increase)
        return _efm_required(c, failed, D_c1, warnings)

    c["top_used"] = True
    phi0 = max(c["phi_bot"] or AUTO_PHI_START, c["phi_top"] or AUTO_PHI_START)
    cover0 = _exposure(c, c["fck_used"], phi0)["cover"]
    D_start = max(FLAT_SLAB_MIN_D, ceil_to_5(cover0 + phi0 / 2.0 + 50.0))
    return _run_mode(c, _flat_attempt, D_start, _build_flat_result, warnings)


def _build_flat_result(c: Dict[str, Any], a: Dict[str, Any], D: int, base_warnings: List[str]) -> Dict[str, Any]:
    warnings = list(base_warnings) + a["warnings"]
    # DDM condition 5 depends on the converged self-weight
    if a["wu_LL"] > 3.0 * a["wu_DL"] + TOL:
        c["ddm_conditions"].append({"condition": "w_u,LL <= 3.0 w_u,DL", "ok": False})
        return _efm_required(c, ["w_u,LL > 3.0 w_u,DL"], a["D_req"], warnings)
    c["ddm_conditions"].append({"condition": "w_u,LL <= 3.0 w_u,DL", "ok": True})

    warnings += _phi_notes(c, {**a, "phi_dist": 0})

    pc_col, pc_drop = a["pc_col"], a["pc_drop"]
    reinf_needed = pc_col["status"] == "REINF" or (pc_drop is not None and pc_drop["status"] == "REINF")
    notes = [
        "Punching shear is checked at an interior column (rulebook C3). Edge and corner columns need "
        "reduced-perimeter checks that are outside the rulebook and are not performed.",
        "Unbalanced moments are estimated from DDM; the governing direction is checked (no biaxial interaction).",
        "Flexural steel uses the slab effective depth (no credit for the drop panel).",
    ]
    if a["shear_factor"] > 1.0:
        notes.append(f"Vu2 increased by {int(round((a['shear_factor'] - 1.0) * 100))} % at the first interior "
                     "column of an end span (conservative allowance; not in the rulebook).")
    if reinf_needed:
        warnings.append("Punching shear reinforcement (closed stirrups) is required "
                        "(0.90 tau_c2 < tau_v2 <= 1.5 tau_c2).")

    if a["drop_active"] and a["proj"] > a["proj_user"] + TOL:
        warnings.append(f"Drop projection raised from {a['proj_user']:g} mm to {a['proj']:g} mm "
                        f"(not less than 0.25 D = {DROP_PROJECTION_MIN_FRACTION * D:g} mm).")
    classification = ("Flat Slab with Drop Panel (Direct Design Method)" if a["drop_active"]
                      else "Flat Plate (Direct Design Method)")
    return {
        "status": STATUS_PASS,
        "module": "C",
        "classification": classification,
        "D": D,
        "Dd": int(a["Dd"]) if a["drop_active"] else None,
        "drop_projection": int(a["proj"]) if a["drop_active"] else None,
        "cover": a["cover"],
        "dx": round(a["dx"], 1),
        "dy": round(a["dy"], 1),
        "d_avg": round(a["d_avg"], 1),
        "wu": round(a["wu"], 2),
        "wu_DL": round(a["wu_DL"], 2),
        "wu_LL": round(a["wu_LL"], 2),
        "fck_used": c["fck_used"],
        "phi": a["phi"], "phi_bot": a["phi_bot"], "phi_top": a["phi_top"], "phi_dist": None,
        "utilisation": a["util"],
        "thickness": {"D_req_C1": round(a["D_req"], 1), "edge_beam_increase_applied": c["edge_increase"]},
        "ddm": {"conditions": c["ddm_conditions"]},
        "moments": {"x": {**a["dirs"]["x"]["totals"], "Mo": a["dirs"]["x"]["Mo"]},
                    "y": {**a["dirs"]["y"]["totals"], "Mo": a["dirs"]["y"]["Mo"]}},
        "reinf_strips": {"x": a["dirs"]["x"], "y": a["dirs"]["y"]},
        "punching": {"column": pc_col, "drop_edge": pc_drop, "shear_reinforcement_required": reinf_needed},
        "audit": {
            "D_req_C1": round(a["D_req"], 1), "D_provided": D,
            "ld_prov": a["defl"]["ld_prov"], "ld_max": a["defl"]["ld_max"], "ld_basic": a["defl"]["ld_basic"],
            "kt": a["defl"]["kt"], "kc": a["defl"]["kc"], "deflection_ok": True,
            "tau_v2": pc_col["tau_v2"], "tau_c2": pc_col["tau_c2"], "punching_ratio": pc_col["ratio"],
            "punching_status": pc_col["status"],
        },
        "notes": notes,
        "warnings": _dedupe(warnings),
    }


# ---------------------------------------------------------------------------
# 7. Routing (rulebook Step 2) and master controller
# ---------------------------------------------------------------------------
def beam_required_depth(D: float, r: float) -> float:
    """Stiff-beam rule (Sec. 11.3.2): D_beam >= 2.5 D (r <= 1.5) or 1.5 r D (r > 1.5)."""
    return 2.5 * D if r <= 1.5 else 1.5 * r * D


def _flexible_beam_info(c: Dict[str, Any], warnings: List[str]) -> Dict[str, Any]:
    """Slabs on flexible beams are routed to Module C (DDM/EFM with beams): report, do not design."""
    out: Dict[str, Any] = {
        "status": STATUS_INFO,
        "module": "C",
        "route": "flexible beams",
        "message": ("Flexible beam support: the slab must be analysed by Module C (Direct Design / Equivalent "
                    "Frame Method with beams). Beam-supported frame analysis is not automated by this engine."),
        "warnings": _dedupe(warnings),
    }
    if c["alpha_bm"] > 0:
        beta = c["lyn"] / c["lxn"]
        a_bm = min(c["alpha_bm"], 2.0)
        D_min = c["lyn"] * (0.6 + c["fy"] / 1000.0) / (30.0 + 4.0 * beta * a_bm)
        out["D_min_C1"] = max(ceil_to_5(D_min), FLAT_SLAB_MIN_D)
        out["message"] += (f" Indicative minimum thickness (Eq. 11.27, alpha_bm = {a_bm:g}): "
                           f"D >= {out['D_min_C1']} mm.")
    return out


def _finalise(c: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    """Attach the verdict and the lock / Auto summary to a PASS result."""
    if result.get("status") == STATUS_PASS:
        result.setdefault("verdict", VERDICT_PASS)
        result["fy_used"] = c["fy"]
        result["locks"] = {
            "D": c["D_fixed"] or "Auto", "fck": "Auto" if c["fck_auto"] else c["fck"],
            "fy": "Auto" if c["fy_auto"] else c["fy"], "phi_bot": c["phi_bot"] or "Auto",
            "phi_top": c["phi_top"] or "Auto", "phi_dist": c["phi_dist"] or "Auto",
            "s_fixed": c["s_fixed"] or "Auto",
            **{k: c.get(k) or "Auto" for k in SPACING_KEYS}, "util_limit": c["util_limit"],
        }
    return result


def run_slab_design(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Public entry point.  The optional input ``util_limit`` (0 / blank = 0.90, else 0.50-1.00) replaces the 0.90
    site-reserve limit on EVERY governing check, so the weakest (most utilised) section reaches that ratio.
    """
    clean, errors, _ = validate_inputs(inputs)
    token = _UTIL.set(clean["util_limit"] if not errors else MAX_UTIL)
    try:
        res = _run_slab_design(inputs)
    finally:
        _UTIL.reset(token)
    if res.get("status") in (STATUS_PASS, STATUS_FAIL) and not errors:
        res["util_limit"] = clean["util_limit"]
        if isinstance(res.get("audit"), dict):
            res["audit"]["util_limit"] = clean["util_limit"]
    return res


def _run_slab_design(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Master v2.0 controller.

    Pre-flight validation -> Step 1 (grade / cover) -> Step 2 (routing) -> Module A / B / C
    -> optional supporting-beam stiffness verification.  Never raises on user input; every
    problem is reported through ``status`` / ``message`` / ``errors``.
    """
    clean, errors, warnings = validate_inputs(inputs)
    if errors:
        return {"status": STATUS_ERROR, "message": " | ".join(errors), "errors": errors}

    c: Dict[str, Any] = dict(clean)

    # Step 1: material enforcement.  Auto grade = IS 456 Table 5 minimum for the exposure (stepped up later,
    # in fixed-depth mode only, when flexure / shear / punching need it).  An explicit grade is LOCKED: below
    # the exposure minimum it is a FAIL (Cl. 8.2.4 / Table 5), never a silent upgrade.
    phi_probe = max(c["phi_bot"], c["phi_top"], AUTO_PHI_START if not (c["phi_bot"] or c["phi_top"]) else 0)
    fck_min = get_exposure_requirements(c["exposure"], min(SUPPORTED_FCK), phi_probe)["fck"]
    c["fck_min"] = fck_min
    if c["fck_auto"]:
        c["fck_used"] = fck_min
        c["fck"] = fck_min
        warnings.append(f"Concrete grade: Auto = M{fck_min} (IS 456 Table 5 minimum for {c['exposure']} exposure).")
    else:
        if c["fck"] < fck_min:
            msg = (f"Locked concrete grade M{c['fck']} is below the IS 456 Cl. 8.2.4 / Table 5 minimum of "
                   f"M{fck_min} for {c['exposure']} exposure. Choose M{fck_min} or higher, or set the grade to Auto.")
            return {"status": STATUS_FAIL, "verdict": "FAIL", "message": msg, "warnings": _dedupe(warnings),
                    "failed_checks": ["Concrete grade vs exposure (IS 456 Cl. 8.2.4, Table 5)"]}
        c["fck_used"] = c["fck"]
    if c["fy_auto"]:
        warnings.append("Steel grade: Auto = Fe 415.")

    support = c["support_type"]

    # Step 2.1: column-supported systems go straight to Module C
    if support == SUPPORT_COLUMN:
        return _finalise(c, design_flat_slab(c, warnings))
    if support == SUPPORT_FLEX_BEAM:
        return _flexible_beam_info(c, warnings)

    # Step 2.3: aspect-ratio routing for wall / stiff-beam supported slabs
    boundary = c["boundary_type"]
    r_clear = c["lyn"] / c["lxn"]
    c["n_spans_eff"] = c["n_spans"]
    one_way = support == SUPPORT_TWO_EDGES or boundary == "Cantilever" or r_clear > 2.0 + TOL

    if one_way:
        if boundary in BOUNDARY_ONE_WAY:
            c["boundary_one_way"] = boundary
        else:  # panel type chosen but l_yn/l_xn > 2: spans between the two long edges
            cfg = get_panel_config(boundary)
            if any(cfg[k] == "C" for k in ("l1", "l2")):
                c["boundary_one_way"] = "Continuous"
                if c["n_spans"] < 2:
                    c["n_spans_eff"] = 2
                    warnings.append("Continuity at a long edge with N_spans < 2: treated as a 2-span "
                                    "continuous slab (elastic fallback).")
            else:
                c["boundary_one_way"] = "Simply Supported"
            warnings.append(f"l_yn/l_xn = {r_clear:.2f} > 2.0: slab acts one-way along the short span "
                            f"({c['boundary_one_way']}).")
        result = design_one_way(c, warnings)
    else:
        if boundary in PANEL_BOUNDARIES:
            cfg = get_panel_config(boundary)
            c["panel_type_no"] = int(cfg["type"])
            c["use_table26"] = c["corner_restrained"]
            c["panel_cfg"] = cfg if c["corner_restrained"] else None
            if not c["corner_restrained"] and cfg["nd"] != 4:
                warnings.append("Corners unrestrained: all four edges are treated as simply supported "
                                "(Rankine-Grashoff); the continuity of the selected panel type is ignored.")
        else:  # "Simply Supported" on four edges
            cfg = get_panel_config("Type 9: Four Edges Discontinuous (Corners Restrained)")
            c["panel_type_no"] = int(cfg["type"])
            c["use_table26"] = c["corner_restrained"]
            c["panel_cfg"] = cfg if c["corner_restrained"] else None
        result = design_two_way(c, warnings)

    # Step 2.2: supporting-beam stiffness verification once D is known
    if (result["status"] == STATUS_PASS and c["beam_depth"] > 0
            and support in (SUPPORT_WALL, SUPPORT_TWO_EDGES)):
        need = beam_required_depth(result["D"], r_clear)
        if c["beam_depth"] + TOL < need:
            return {
                "status": STATUS_INFO,
                "module": "C",
                "route": "flexible beams",
                "message": (f"Supporting beams are flexible: D_beam = {c['beam_depth']:.0f} mm < required "
                            f"{need:.0f} mm for D = {result['D']} mm (Sec. 11.3.2). Step 2.2 routes this slab to "
                            "Module C (DDM/EFM with beams), which is not automated by this engine."),
                "reference_design": result,
                "warnings": result["warnings"],
            }
        result.setdefault("notes", []).append(
            f"Supporting beams verified stiff: D_beam = {c['beam_depth']:.0f} mm >= {need:.0f} mm.")
    return _finalise(c, result)
