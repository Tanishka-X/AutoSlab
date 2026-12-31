"""
tables.py -- IS 456:2000 lookup tables and clamped interpolators
=================================================================
Source rulebook : RC Slab Design Dashboard Logic v2.0
Textbook        : Reinforced Concrete Design (2nd Ed.), Pillai & Menon
Code            : IS 456:2000

Contents
--------
  Table 5.1  / IS 456 Cl. 26.4.2 : exposure, minimum grade, nominal cover
  Eq. 5.7-5.8                    : flexural limiting constants (R_lim, Ast_min)
  Table 5.2  / IS 456 Fig. 4     : deflection modification factor k_t
  Table 5.6                      : development length Ld / phi
  Table 6.1  / IS 456 Table 19   : design shear strength tau_c
  Table 20   / IS 456 Table 20   : maximum shear stress tau_c,max
  Eq. 6.11   / IS 456 Cl. 40.2.1.1: slab thickness factor k
  Table 27   / Eq. 11.7-11.8     : Rankine-Grashoff (corners unrestrained)
  Table 26 panel types           : edge continuity map for panel types 1-9
  Table 26 / Eq. 11.10-11.13      : restrained two-way coefficients (grid + interpolator)
  Table 12 / Table 13            : continuous one-way slab moment and shear coefficients
  Cl. 31.4.3 / 31.5.5            : Direct Design Method distribution tables

All lookup functions are pure (no I/O, no globals mutated) and return
(value, warnings) wherever clamping can occur, so the engine can surface
boundary notices in the dashboard audit.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 0. Domain constants (Section 1 of the v2.0 rulebook)
# ---------------------------------------------------------------------------
SUPPORTED_FCK: Tuple[int, ...] = (20, 25, 30, 35, 40)
SUPPORTED_FY: Tuple[int, ...] = (250, 415, 500)
STANDARD_BARS: Tuple[int, ...] = (8, 10, 12, 16)  # phi in {8,10,12,16} mm
MAX_D: int = 600   # mm, upper constructability cap for solid RC slabs
D_STEP: int = 5    # mm
MIN_BAR_SPACING: int = 75  # mm, constructability guard

# Site spacing multiples (client specification): bar spacings are rounded DOWN to 25 mm multiples
SITE_SPACING_STEP: int = 25  # mm
SITE_SPACINGS: Tuple[int, ...] = (75, 100, 125, 150, 175, 200, 225, 250, 275, 300)  # mm c/c


def floor_to_25(val: float) -> int:
    """Largest multiple of 25 that is <= val (tolerant of float noise); e.g. 137 -> 125, 150 -> 150."""
    return int(math.floor(val / 25.0 + 1e-9) * 25)


# ---------------------------------------------------------------------------
# 1. Exposure conditions  (Table 5.1, IS 456 Cl. 26.4.2 / Tables 3 & 5)
# ---------------------------------------------------------------------------
EXPOSURE_RULES: Dict[str, Dict[str, int]] = {
    "Mild":        {"min_fck": 20, "cover": 20},
    "Moderate":    {"min_fck": 25, "cover": 30},
    "Severe":      {"min_fck": 30, "cover": 45},
    "Very Severe": {"min_fck": 35, "cover": 50},
    "Extreme":     {"min_fck": 40, "cover": 75},
}


def get_exposure_requirements(exposure: str, fck: int, phi: float) -> dict:
    """
    Step 1 of the rulebook: enforce minimum grade and nominal clear cover.

    Order matters: the grade is upgraded FIRST, and the cover allowance for
    Severe / Very Severe is then evaluated on the upgraded grade.

    Returns
    -------
    dict with keys: fck (int, possibly upgraded), cover (int, mm),
                    min_fck (int), warnings (list[str])
    """
    if exposure not in EXPOSURE_RULES:
        raise ValueError(
            f"Unknown exposure '{exposure}'. Choose from {list(EXPOSURE_RULES)}."
        )
    rule = EXPOSURE_RULES[exposure]
    warnings: List[str] = []

    fck_used = fck
    if fck < rule["min_fck"]:
        fck_used = rule["min_fck"]
        warnings.append(
            f"Concrete grade upgraded from M{fck} to M{fck_used} "
            f"for {exposure} exposure (Table 5.1)."
        )

    cover = rule["cover"]
    if exposure == "Mild" and phi < 12:
        cover = 15
        warnings.append("Nominal cover reduced to 15 mm (Mild exposure, main bar phi < 12 mm).")
    elif exposure == "Severe" and fck_used >= 35:
        cover = 40
        warnings.append("Nominal cover reduced by 5 mm to 40 mm (Severe exposure, fck >= 35 MPa).")
    elif exposure == "Very Severe" and fck_used >= 35:
        cover = 45
        warnings.append("Nominal cover reduced by 5 mm to 45 mm (Very Severe exposure, fck >= 35 MPa).")

    return {
        "fck": fck_used,
        "cover": cover,
        "min_fck": rule["min_fck"],
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 2. Flexural limiting constants  (Eq. 5.7 & 5.8, Section 5.5.2, Eq. 5.2)
# ---------------------------------------------------------------------------
# R_lim = Mu,lim / (b d^2) = R_lim_factor * fck       (rulebook A3)
# min_pt : Ast,min = min_pt/100 * b * D  (0.15 % Fe250, 0.12 % Fe415/Fe500)
FLEXURE_LIMITS: Dict[int, Dict[str, float]] = {
    250: {"R_lim_factor": 0.1498, "min_pt": 0.15},
    415: {"R_lim_factor": 0.1389, "min_pt": 0.12},
    500: {"R_lim_factor": 0.1338, "min_pt": 0.12},
}

# IS 456 Cl. 38.1: x_u,max / d  (used only for the audit cross-check below)
XU_MAX_OVER_D: Dict[int, float] = {250: 0.53, 415: 0.48, 500: 0.46}


def derived_R_lim_factor(fy: int) -> float:
    """R_lim/fck recomputed from x_u,max/d:  0.36 k (1 - 0.416 k).  Audit only."""
    k = XU_MAX_OVER_D[fy]
    return 0.36 * k * (1.0 - 0.416 * k)


def get_flexure_limits(fy: int, fck: int) -> Dict[str, float]:
    """Return R_lim (MPa) and min_pt (%) for the given steel / concrete grade."""
    if fy not in FLEXURE_LIMITS:
        raise ValueError(f"fy must be one of {SUPPORTED_FY}; got {fy}.")
    f = FLEXURE_LIMITS[fy]
    return {"R_lim": f["R_lim_factor"] * fck, "min_pt": f["min_pt"]}


# ---------------------------------------------------------------------------
# 3. Development length Ld / phi, bars in tension  (Table 5.6)
# ---------------------------------------------------------------------------
# Fe250 -> plain bars (tau_bd as for plain bars); Fe415/Fe500 -> deformed bars
# (tau_bd increased by 60 %).  Ld = 0.87 fy phi / (4 tau_bd), rounded.
LD_PHI_TABLE: Dict[int, Dict[int, int]] = {
    250: {20: 45, 25: 39, 30: 36, 35: 32, 40: 29},
    415: {20: 47, 25: 40, 30: 38, 35: 33, 40: 30},
    500: {20: 57, 25: 49, 30: 45, 35: 40, 40: 36},
}

# Design bond stress tau_bd for PLAIN bars in tension (IS 456 Cl. 26.2.1.1), MPa
TAU_BD_PLAIN: Dict[int, float] = {20: 1.2, 25: 1.4, 30: 1.5, 35: 1.7, 40: 1.9}


def get_ld_over_phi(fy: int, fck: int) -> int:
    """Ld/phi from Table 5.6 (tension)."""
    try:
        return LD_PHI_TABLE[fy][fck]
    except KeyError as exc:
        raise ValueError(f"No Ld/phi entry for fy={fy}, fck={fck}.") from exc


def derived_ld_over_phi(fy: int, fck: int) -> int:
    """Ld/phi recomputed from bond stress. Audit only (must equal the table)."""
    tau_bd = TAU_BD_PLAIN[fck] * (1.0 if fy == 250 else 1.6)
    return int(round(0.87 * fy / (4.0 * tau_bd)))


# ---------------------------------------------------------------------------
# 4. Deflection modification factor k_t  (Table 5.2 / IS 456 Fig. 4)
# ---------------------------------------------------------------------------
KT_PT_MIN, KT_PT_MAX = 0.20, 3.00
KT_FST_MIN, KT_FST_MAX = 120.0, 290.0

KT_PT_AXIS = np.array(
    [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0]
)
KT_FST_AXIS = np.array([120.0, 145.0, 190.0, 240.0, 290.0])

# Rows = pt (0.2 ... 3.0 %), Columns = fst (120, 145, 190, 240, 290 MPa).
# Cells where Fig. 4 exceeds 2.00 are capped at 2.00 (code upper limit).
KT_GRID = np.array(
    [
        [2.00, 2.00, 2.00, 1.68, 1.40],  # pt = 0.2
        [2.00, 2.00, 1.89, 1.47, 1.23],  # 0.3
        [2.00, 2.00, 1.68, 1.34, 1.13],  # 0.4
        [2.00, 1.95, 1.53, 1.23, 1.04],  # 0.5
        [2.00, 1.79, 1.43, 1.17, 0.98],  # 0.6
        [1.78, 1.57, 1.29, 1.06, 0.90],  # 0.8
        [1.60, 1.42, 1.20, 0.99, 0.85],  # 1.0
        [1.50, 1.33, 1.12, 0.95, 0.81],  # 1.2
        [1.41, 1.26, 1.08, 0.92, 0.78],  # 1.4
        [1.34, 1.21, 1.03, 0.88, 0.75],  # 1.6
        [1.30, 1.17, 0.99, 0.85, 0.72],  # 1.8
        [1.23, 1.12, 0.97, 0.83, 0.71],  # 2.0
        [1.20, 1.10, 0.94, 0.82, 0.70],  # 2.2
        [1.18, 1.06, 0.91, 0.81, 0.69],  # 2.4
        [1.15, 1.04, 0.90, 0.80, 0.68],  # 2.6
        [1.13, 1.02, 0.89, 0.79, 0.67],  # 2.8
        [1.11, 1.00, 0.88, 0.78, 0.67],  # 3.0
    ]
)


def get_kt(pt: float, fst: float) -> Tuple[float, List[str]]:
    """
    Bilinear interpolation of k_t from Table 5.2 with v2.0 boundary clamping:
        pt  clamped to [0.20, 3.00] %
        fst clamped to [120, 290] MPa
    Returns (kt, warnings).
    """
    warnings: List[str] = []
    if pt < KT_PT_MIN:
        warnings.append(f"pt = {pt:.3f}% < 0.20%; clamped to 0.20% for k_t lookup (Table 5.2).")
    elif pt > KT_PT_MAX:
        warnings.append(f"pt = {pt:.3f}% > 3.00%; clamped to 3.00% for k_t lookup (Table 5.2).")
    if fst < KT_FST_MIN:
        warnings.append(f"fst = {fst:.1f} MPa < 120 MPa; clamped to 120 MPa for k_t lookup.")
    elif fst > KT_FST_MAX:
        warnings.append(f"fst = {fst:.1f} MPa > 290 MPa; clamped to 290 MPa for k_t lookup.")

    pt_c = float(np.clip(pt, KT_PT_MIN, KT_PT_MAX))
    fst_c = float(np.clip(fst, KT_FST_MIN, KT_FST_MAX))

    # Interpolate along fst on every pt-row, then along pt (bilinear).
    kt_by_pt = np.array([np.interp(fst_c, KT_FST_AXIS, row) for row in KT_GRID])
    kt_val = float(np.interp(pt_c, KT_PT_AXIS, kt_by_pt))
    return round(kt_val, 3), warnings


def _kt_curve_fit(pt: float, fst: float) -> float:
    """
    Empirical curve fit of IS 456 Fig. 4, capped at 2.0.  NOT a code equation:
    used only as a regression guard on KT_GRID (see run_self_checks).
    """
    denom = 0.225 + 0.00322 * fst + 0.625 * math.log10(pt)
    return 2.0 if denom <= 0.5 else min(2.0, 1.0 / denom)


# ---------------------------------------------------------------------------
# 5. Design shear strength of concrete tau_c  (Table 6.1 / IS 456 Table 19)
# ---------------------------------------------------------------------------
TAUC_PT_MIN, TAUC_PT_MAX = 0.15, 3.00
TAUC_PT_AXIS = np.array(
    [0.15, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00]
)
TAUC_TABLE: Dict[int, np.ndarray] = {
    20: np.array([0.28, 0.36, 0.48, 0.56, 0.62, 0.67, 0.72, 0.75, 0.79, 0.81, 0.82, 0.82, 0.82]),
    25: np.array([0.29, 0.36, 0.49, 0.57, 0.64, 0.70, 0.74, 0.78, 0.82, 0.85, 0.88, 0.90, 0.92]),
    30: np.array([0.29, 0.37, 0.50, 0.59, 0.66, 0.71, 0.76, 0.80, 0.84, 0.88, 0.91, 0.94, 0.96]),
    35: np.array([0.29, 0.37, 0.50, 0.59, 0.67, 0.73, 0.78, 0.82, 0.86, 0.90, 0.93, 0.96, 0.99]),
    40: np.array([0.30, 0.38, 0.51, 0.60, 0.68, 0.74, 0.79, 0.84, 0.88, 0.92, 0.95, 0.98, 1.01]),
}

# Table 20 -- maximum shear stress tau_c,max (MPa), values per rulebook v2.0.
# (Check 2 uses the solid-slab limit 0.5 * tau_c,max.)
TAU_C_MAX: Dict[int, float] = {20: 2.8, 25: 3.1, 30: 3.4, 35: 3.7, 40: 3.9}


def get_tau_c(pt: float, fck: int) -> Tuple[float, List[str]]:
    """Linear interpolation of tau_c with pt clamped to [0.15, 3.00] %."""
    if fck not in TAUC_TABLE:
        raise ValueError(f"fck must be one of {SUPPORTED_FCK}; got {fck}.")
    warnings: List[str] = []
    if pt < TAUC_PT_MIN:
        warnings.append(f"pt = {pt:.3f}% < 0.15%; clamped to 0.15% for tau_c lookup (Table 6.1).")
    elif pt > TAUC_PT_MAX:
        warnings.append(f"pt = {pt:.3f}% > 3.00%; clamped to 3.00% for tau_c lookup (Table 6.1).")
    pt_c = float(np.clip(pt, TAUC_PT_MIN, TAUC_PT_MAX))
    return round(float(np.interp(pt_c, TAUC_PT_AXIS, TAUC_TABLE[fck])), 3), warnings


def get_tau_c_max(fck: int) -> float:
    """Table 20 value of tau_c,max (MPa)."""
    if fck not in TAU_C_MAX:
        raise ValueError(f"fck must be one of {SUPPORTED_FCK}; got {fck}.")
    return TAU_C_MAX[fck]


def slab_shear_k(D: float) -> float:
    """Slab thickness enhancement factor k (Eq. 6.11): 1.3 (D<=150) ... 1.0 (D>=300)."""
    if D <= 150.0:
        return 1.3
    if D >= 300.0:
        return 1.0
    return round(1.6 - 0.002 * D, 4)


# ---------------------------------------------------------------------------
# 6. Two-way slabs
# ---------------------------------------------------------------------------
# 6a. Corners UNRESTRAINED: Rankine-Grashoff (Eq. 11.7 & 11.8)
def rankine_grashoff_coeffs(r: float) -> Dict[str, float]:
    """alpha_x = r^4 / [8(1+r^4)],  alpha_y = r^2 / [8(1+r^4)],  r = ly/lx >= 1."""
    if r < 1.0:
        raise ValueError("r = ly/lx must be >= 1.0.")
    den = 8.0 * (1.0 + r ** 4)
    return {
        "alpha_x_pos": round(r ** 4 / den, 4),
        "alpha_y_pos": round(r ** 2 / den, 4),
        "alpha_x_neg": 0.0,
        "alpha_y_neg": 0.0,
    }


# 6b. IS 456 Table 27 (simply supported, corners free to lift) -- cross-check only
TABLE27_R = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0, 2.5, 3.0])
TABLE27_AX = np.array([0.062, 0.074, 0.084, 0.093, 0.099, 0.104, 0.113, 0.118, 0.122, 0.124])
TABLE27_AY = np.array([0.062, 0.061, 0.059, 0.055, 0.051, 0.046, 0.037, 0.029, 0.020, 0.014])

# 6c. Table 26 panel types 1-9 (Pillai & Menon Fig. 11.6): edge continuity map.
#   s1, s2 : the two SHORT edges (length lx);  l1, l2 : the two LONG edges (length ly)
#   "C" = continuous, "D" = discontinuous;  nd = number of discontinuous edges.
#   alpha_x- acts at the LONG edges (supports of the short span);
#   alpha_y- acts at the SHORT edges (supports of the long span).
PANEL_BOUNDARIES: Dict[str, Dict[str, object]] = {
    "Type 1: Interior Panel (All 4 edges continuous)":         {"type": 1, "nd": 0, "s1": "C", "s2": "C", "l1": "C", "l2": "C"},
    "Type 2: One Short Edge Discontinuous":                    {"type": 2, "nd": 1, "s1": "D", "s2": "C", "l1": "C", "l2": "C"},
    "Type 3: One Long Edge Discontinuous":                     {"type": 3, "nd": 1, "s1": "C", "s2": "C", "l1": "D", "l2": "C"},
    "Type 4: Two Adjacent Edges Discontinuous":                {"type": 4, "nd": 2, "s1": "D", "s2": "C", "l1": "D", "l2": "C"},
    "Type 5: Two Short Edges Discontinuous":                   {"type": 5, "nd": 2, "s1": "D", "s2": "D", "l1": "C", "l2": "C"},
    "Type 6: Two Long Edges Discontinuous":                    {"type": 6, "nd": 2, "s1": "C", "s2": "C", "l1": "D", "l2": "D"},
    "Type 7: Three Edges Discontinuous (One Long Continuous)": {"type": 7, "nd": 3, "s1": "D", "s2": "D", "l1": "D", "l2": "C"},
    "Type 8: Three Edges Discontinuous (One Short Continuous)":{"type": 8, "nd": 3, "s1": "D", "s2": "C", "l1": "D", "l2": "D"},
    "Type 9: Four Edges Discontinuous (Corners Restrained)":   {"type": 9, "nd": 4, "s1": "D", "s2": "D", "l1": "D", "l2": "D"},
}


def get_panel_config(panel_type: str) -> Dict[str, object]:
    """Edge-continuity record for a Table 26 panel type (validated against nd)."""
    if panel_type not in PANEL_BOUNDARIES:
        raise ValueError(f"Unknown panel type '{panel_type}'.")
    cfg = PANEL_BOUNDARIES[panel_type]
    n_disc = sum(1 for k in ("s1", "s2", "l1", "l2") if cfg[k] == "D")
    assert n_disc == cfg["nd"], f"Inconsistent nd for {panel_type}"
    return cfg


def torsion_corner_factor(edge_a: str, edge_b: str) -> float:
    """
    Corner torsion steel factor (x Ast,x+ per layer), rulebook B3:
        both edges discontinuous      -> 0.75
        one continuous, one discont.  -> 0.375
        both continuous               -> 0.0
    """
    n_disc = (edge_a == "D") + (edge_b == "D")
    return {2: 0.75, 1: 0.375, 0: 0.0}[n_disc]


# 6d. IS 456 Table 26 -- bending-moment coefficients for rectangular panels
#     supported on four sides with provision for torsion at corners
#     (Annex D, Cl. D-1.1; Pillai & Menon Eq. 11.10-11.13).
#
#     alpha_x (short span) varies with r = ly/lx; alpha_y (long span) is the
#     same for every r.  A hogging coefficient is stored as 0.0 where no
#     negative moment arises:
#         alpha_x-  exists only if at least one LONG  edge (l1 / l2) is continuous
#         alpha_y-  exists only if at least one SHORT edge (s1 / s2) is continuous
#     The grid is the authoritative design data.  The closed form further down
#     is NOT used for design (see yield_line_alpha_x_pos).
TABLE26_R = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0])
_Z8 = [0.0] * 8
TABLE26: Dict[int, Dict[str, object]] = {
    1: {"ax_neg": np.array([0.032, 0.037, 0.043, 0.047, 0.051, 0.053, 0.060, 0.065]),
        "ax_pos": np.array([0.024, 0.028, 0.032, 0.036, 0.039, 0.041, 0.045, 0.049]),
        "ay_neg": 0.032, "ay_pos": 0.024},
    2: {"ax_neg": np.array([0.037, 0.043, 0.048, 0.051, 0.055, 0.057, 0.064, 0.068]),
        "ax_pos": np.array([0.028, 0.032, 0.036, 0.039, 0.041, 0.044, 0.048, 0.052]),
        "ay_neg": 0.037, "ay_pos": 0.028},
    3: {"ax_neg": np.array([0.037, 0.044, 0.052, 0.057, 0.063, 0.067, 0.077, 0.085]),
        "ax_pos": np.array([0.028, 0.033, 0.039, 0.044, 0.047, 0.051, 0.059, 0.065]),
        "ay_neg": 0.037, "ay_pos": 0.028},
    4: {"ax_neg": np.array([0.047, 0.053, 0.060, 0.065, 0.071, 0.075, 0.084, 0.091]),
        "ax_pos": np.array([0.035, 0.040, 0.045, 0.049, 0.053, 0.056, 0.063, 0.069]),
        "ay_neg": 0.047, "ay_pos": 0.035},
    5: {"ax_neg": np.array([0.045, 0.049, 0.052, 0.056, 0.059, 0.060, 0.065, 0.069]),
        "ax_pos": np.array([0.035, 0.037, 0.040, 0.043, 0.044, 0.045, 0.049, 0.052]),
        "ay_neg": 0.0, "ay_pos": 0.035},
    6: {"ax_neg": np.array(_Z8),
        "ax_pos": np.array([0.035, 0.043, 0.051, 0.057, 0.063, 0.068, 0.080, 0.088]),
        "ay_neg": 0.045, "ay_pos": 0.035},
    7: {"ax_neg": np.array([0.057, 0.064, 0.071, 0.076, 0.080, 0.084, 0.091, 0.097]),
        "ax_pos": np.array([0.043, 0.048, 0.053, 0.057, 0.060, 0.064, 0.069, 0.073]),
        "ay_neg": 0.0, "ay_pos": 0.043},
    8: {"ax_neg": np.array(_Z8),
        "ax_pos": np.array([0.043, 0.051, 0.059, 0.065, 0.071, 0.076, 0.087, 0.096]),
        "ay_neg": 0.057, "ay_pos": 0.043},
    9: {"ax_neg": np.array(_Z8),
        "ax_pos": np.array([0.056, 0.064, 0.072, 0.079, 0.085, 0.089, 0.100, 0.107]),
        "ay_neg": 0.0, "ay_pos": 0.056},
}


def _panel_type_number(panel_type) -> int:
    """Accept a PANEL_BOUNDARIES key or a bare integer 1-9."""
    if isinstance(panel_type, str):
        return int(get_panel_config(panel_type)["type"])
    ptype = int(panel_type)
    if ptype not in TABLE26:
        raise ValueError(f"Panel type must be 1-9; got {panel_type}.")
    return ptype


def get_table26_coeffs(panel_type, r: float) -> Tuple[Dict[str, float], List[str]]:
    """
    IS 456 Table 26 coefficients for a restrained two-way panel.

    Linear interpolation in r = ly/lx over [1.0, 2.0]; r > 2.0 is clamped to
    the last column with a warning (the engine routes clear-span ratios > 2.0
    to one-way action, but the effective-span ratio can exceed it slightly).

    Returns ({alpha_x_neg, alpha_x_pos, alpha_y_neg, alpha_y_pos}, warnings).
    """
    ptype = _panel_type_number(panel_type)
    if r < 1.0 - 1e-9:
        raise ValueError("r = ly/lx must be >= 1.0.")
    warnings: List[str] = []
    if r > 2.0:
        warnings.append(
            f"r = ly/lx = {r:.3f} > 2.0; Table 26 coefficients taken at r = 2.0 (end of table)."
        )
    rc = float(min(max(r, 1.0), 2.0))
    row = TABLE26[ptype]
    return (
        {
            "alpha_x_neg": round(float(np.interp(rc, TABLE26_R, row["ax_neg"])), 4),
            "alpha_x_pos": round(float(np.interp(rc, TABLE26_R, row["ax_pos"])), 4),
            "alpha_y_neg": float(row["ay_neg"]),
            "alpha_y_pos": float(row["ay_pos"]),
        },
        warnings,
    )


def yield_line_alpha_x_pos(panel_type, r: float) -> float:
    """
    Closed-form yield-line estimate of alpha_x+ -- REGRESSION GUARD ONLY.

    alpha_x+ = (2/9) [3 - sqrt(18 alpha_y+) (Cs / r)] / Cl^2,
    C = 1 (discontinuous edge) or sqrt(7/3) (continuous edge),
    Cs = sum over the two short edges, Cl = sum over the two long edges.

    NOTE: the form printed in rulebook v2.0 B2 (C = sqrt(3), factor
    r^2 Cl^2 / 12) returns 0.644 for the interior square panel where Table 26
    gives 0.024, so it cannot be used.  This corrected form agrees with the
    Table 26 grid to within 0.012 over all nine panel types.
    """
    ptype = _panel_type_number(panel_type)
    cfg = next(c for c in PANEL_BOUNDARIES.values() if c["type"] == ptype)

    def c_of(edge: str) -> float:
        return 1.0 if edge == "D" else math.sqrt(7.0 / 3.0)

    cs = c_of(cfg["s1"]) + c_of(cfg["s2"])
    cl = c_of(cfg["l1"]) + c_of(cfg["l2"])
    ay_pos = float(TABLE26[ptype]["ay_pos"])
    return (2.0 / 9.0) * (3.0 - math.sqrt(18.0 * ay_pos) * (cs / r)) / (cl ** 2)


# 6e. One-way CONTINUOUS slabs (rulebook A2, IS 456 Table 12 / Table 13)
# Moment = (c_DL * wu,DL + c_LL * wu,LL) * lx^2  (hogging / sagging as named)
TABLE12_SLAB: Dict[str, Dict[str, float]] = {
    "end_support_neg":        {"DL": 1.0 / 24.0, "LL": 1.0 / 24.0},
    "end_span_pos":           {"DL": 1.0 / 12.0, "LL": 1.0 / 10.0},
    "first_interior_neg":     {"DL": 1.0 / 10.0, "LL": 1.0 / 9.0},
    "interior_span_pos":      {"DL": 1.0 / 16.0, "LL": 1.0 / 12.0},
    "other_interior_neg":     {"DL": 1.0 / 12.0, "LL": 1.0 / 9.0},
}
# Rulebook A2 Case 4: 2-span or unequal-span (> 15 %) elastic pattern-load fallback
TWO_SPAN_ELASTIC: Dict[str, Dict[str, float]] = {
    "support_neg": {"DL": 0.125, "LL": 0.125},
    "span_pos":    {"DL": 0.0703, "LL": 0.0957},
}
# Support shear coefficient (x wu x l_xn) at the first interior support.
# IS 456 Table 13 (>= 3 equal spans) and the elastic two-span value.
CONT_SHEAR_COEFF_TABLE13: float = 0.6
CONT_SHEAR_COEFF_ELASTIC: float = 0.625


# 6f. Direct Design Method for flat plates / flat slabs (IS 456 Cl. 31.4.3, 31.5.5)
# Fractions of the total static moment Mo = wu l2 ln^2 / 8.
DDM_INTERIOR_SPAN: Dict[str, float] = {"neg": 0.65, "pos": 0.35}
DDM_END_SPAN: Dict[str, Dict[str, float]] = {
    "unrestrained":            {"int_neg": 0.75, "pos": 0.63, "ext_neg": 0.00},
    "slab_beams_all_supports": {"int_neg": 0.70, "pos": 0.57, "ext_neg": 0.16},
    "slab_no_edge_beam":       {"int_neg": 0.70, "pos": 0.52, "ext_neg": 0.26},
    "slab_edge_beam":          {"int_neg": 0.70, "pos": 0.50, "ext_neg": 0.30},
    "fully_restrained":        {"int_neg": 0.65, "pos": 0.35, "ext_neg": 0.65},
}
# Share of each design moment taken by the COLUMN strip (middle strip = remainder),
# slabs without beams (alpha_f = 0).
DDM_COLUMN_STRIP_SHARE: Dict[str, float] = {"neg_int": 0.75, "neg_ext": 1.00, "pos": 0.60}


# ---------------------------------------------------------------------------
# 6g. IS 456:2000 clause reference dictionary (rendered by app.py in collapsible expanders)
# ---------------------------------------------------------------------------
# Each entry: clause (reference text), title, step (calculation step it belongs to) and body (Markdown with
# $LaTeX$).  Expander label = clause_label(key) = "📜 IS 456:2000 Cl. <clause> — <title>".
# "Table 5.6" is the Pillai & Menon table number for the development-length values (IS 456 Cl. 26.2.1).
IS456_CLAUSES: Dict[str, Dict[str, str]] = {
    "durability_cover": {
        "clause": "8.2.4 & Table 5",
        "title": "Durability and Nominal Cover",
        "step": "materials",
        "body": (
            "Minimum concrete grade and nominal clear cover are set by the environmental exposure "
            "(IS 456 Cl. 8.2.4 / Table 5 for the grade; Cl. 26.4.2 / Table 16 for the cover):\n\n"
            "| Exposure | Min. grade | Nominal cover |\n|---|---|---|\n"
            "| Mild | M20 | 20 mm (15 mm if $\\phi < 12$ mm, Table 16 footnote) |\n"
            "| Moderate | M25 | 30 mm |\n"
            "| Severe | M30 | 45 mm |\n"
            "| Very Severe | M35 | 50 mm |\n"
            "| Extreme | M40 | 75 mm |\n"),
    },
    "effective_span": {
        "clause": "22.2",
        "title": "Effective Span",
        "step": "effective_span",
        "body": (
            "- Simply supported: $l_{eff} = \\min(l_n + d,\\; l_n + b_s)$\n"
            "- Continuous, when $b_s > \\min(l_n/12,\\; 600\\text{ mm})$: $l_{eff} = l_n$ (interior span) and "
            "$l_n + \\min(d/2,\\; b_s/2)$ (end span); otherwise the simply supported rule applies\n"
            "- Cantilever: $l_{eff} = l_n + d/2$ (isolated) or $l_n$ measured from the face of the support "
            "(continuous over the support)\n"),
    },
    "continuous_moments": {
        "clause": "22.5 & Table 12",
        "title": "Continuous One-Way Slab Moments",
        "step": "moments",
        "body": (
            "Bending-moment coefficients for three or more nearly equal spans ($\\Delta l \\le 15\\,\\%$), "
            "uniformly distributed load, moment $= (c_{DL}\\, w_{u,DL} + c_{LL}\\, w_{u,LL})\\, l^2$:\n\n"
            "- End support: $-(w_{u,DL} + w_{u,LL})\\, l^2/24$\n"
            "- End-span midspan: $+\\left(\\dfrac{w_{u,DL}}{12} + \\dfrac{w_{u,LL}}{10}\\right) l^2$\n"
            "- First interior support: $-\\left(\\dfrac{w_{u,DL}}{10} + \\dfrac{w_{u,LL}}{9}\\right) l^2$\n"
            "- Interior midspan: $+\\left(\\dfrac{w_{u,DL}}{16} + \\dfrac{w_{u,LL}}{12}\\right) l^2$\n"
            "- Other interior supports: $-\\left(\\dfrac{w_{u,DL}}{12} + \\dfrac{w_{u,LL}}{9}\\right) l^2$\n"),
    },
    "deflection": {
        "clause": "23.2.1 & Fig. 4",
        "title": "Deflection Control (l/d)",
        "step": "deflection",
        "body": (
            "$(l/d)_{max} = (l/d)_{basic} \\times k_t \\;(\\times k_c \\text{ for flat slabs})$ with "
            "$(l/d)_{basic}$ = 7 (cantilever), 20 (simply supported), 26 (continuous). "
            "$k_t$ is the tension-steel modification factor from Fig. 4 as a function of $p_t$ and\n\n"
            "$$f_{st} = 0.58\\, f_y\\, \\frac{A_{st,reqd}}{A_{st,prov}}$$\n"),
    },
    "two_way_restrained": {
        "clause": "24.4 & Annex D-1.1 / Table 26",
        "title": "Two-Way Restrained Slabs",
        "step": "two_way",
        "body": (
            "Applies when $l_y/l_x \\le 2.0$ on rigid supports with corners held down: "
            "$M_{ux} = \\alpha_x\\, w_u\\, l_x^2$ and $M_{uy} = \\alpha_y\\, w_u\\, l_x^2$ per metre width, "
            "with $\\alpha$ from Table 26 for the panel type. The reinforcement is designed in the middle strips "
            "($0.75\\, l_y$ and $0.75\\, l_x$); each edge strip of width $0.125\\, l$ carries minimum steel.\n"),
    },
    "corner_torsion": {
        "clause": "D-1.8",
        "title": "Corner Torsion Mesh",
        "step": "torsion",
        "body": (
            "Restrained slabs with discontinuous edges need torsion reinforcement at the corners: 4 layers "
            "(top and bottom, both ways) over $0.2\\, l_x \\times 0.2\\, l_x$.\n\n"
            "- Two discontinuous edges meet: $0.75\\, A_{st,x}^{+}$ per layer\n"
            "- One continuous and one discontinuous edge meet: $0.375\\, A_{st,x}^{+}$ per layer\n"
            "- Both edges continuous: no torsion mesh\n"),
    },
    "development_length": {
        "clause": "26.2.1 & Table 5.6",
        "title": "Development Length",
        "step": "development",
        "body": (
            "$$L_d = \\frac{\\phi\\, \\sigma_s}{4\\, \\tau_{bd}}$$\n\n"
            "with $\\tau_{bd}$ increased by 60 % for deformed bars in tension. Cantilever top bars run to the "
            "free tip and are anchored at least $L_d$ into the support. (\"Table 5.6\" is the Pillai & Menon "
            "table of $L_d/\\phi$ values.)\n"),
    },
    "detailing_limits": {
        "clause": "26.5.2.1 & 26.5.2.2",
        "title": "Minimum Steel, Maximum Bar Size and Spacing",
        "step": "detailing",
        "body": (
            "- Minimum steel: $A_{st,min} = 0.12\\,\\%\\, bD$ (Fe 415 / Fe 500) or $0.15\\,\\%\\, bD$ (Fe 250)\n"
            "- Maximum bar diameter: $\\phi \\le D/8$\n"
            "- Maximum spacing: $\\min(3d,\\; 300\\text{ mm})$ for main bars and $\\min(5d,\\; 450\\text{ mm})$ "
            "for distribution bars\n"),
    },
    "flexural_capacity": {
        "clause": "38.1 & Annex G",
        "title": "Flexural Capacity",
        "step": "flexure",
        "body": (
            "Limiting neutral-axis depth $x_{u,max}/d = 0.53$ (Fe 250), $0.48$ (Fe 415), $0.46$ (Fe 500). "
            "Slabs are designed as singly reinforced sections: $R = M_u/(b d^2) \\le R_{lim}$, and\n\n"
            "$$p_t = \\frac{50 f_{ck}}{f_y}\\left[1 - \\sqrt{1 - \\frac{4.598\\, R}{f_{ck}}}\\right]$$\n"),
    },
    "slab_shear": {
        "clause": "40.2.1.1 & Tables 19 / 20",
        "title": "Shear in Solid Slabs",
        "step": "shear",
        "body": (
            "$\\tau_v = V_u/(b d) \\le k\\, \\tau_c$, where $k = 1.3$ for $D \\le 150$ mm, $1.6 - 0.002\\, D$ for "
            "$150 < D < 300$ mm and $1.0$ for $D \\ge 300$ mm ($\\tau_c$ from Table 19), and "
            "$\\tau_v \\le 0.5\\, \\tau_{c,max}$ (Table 20).\n"),
    },
    "flat_slab_punching": {
        "clause": "31.2, 31.4 & 31.6",
        "title": "Flat Slabs and Two-Way (Punching) Shear",
        "step": "punching",
        "body": (
            "The critical perimeter $b_o$ lies at $d/2$ from the column (or capital / drop-panel) face.\n\n"
            "$$\\tau_{c2} = k_s\\,(0.25\\sqrt{f_{ck}}), \\qquad k_s = \\min(0.5 + \\beta_c,\\; 1.0), \\qquad "
            "\\beta_c = \\frac{\\text{short side}}{\\text{long side}} \\le 1.0$$\n"),
    },
}

# Calculation step -> clause keys shown below it (used by the dashboard)
IS456_CLAUSE_STEPS: Dict[str, Tuple[str, ...]] = {
    "materials": ("durability_cover",),
    "effective_span": ("effective_span",),
    "moments": ("continuous_moments", "two_way_restrained"),
    "flexure": ("flexural_capacity", "detailing_limits"),
    "deflection": ("deflection",),
    "shear": ("slab_shear",),
    "torsion": ("corner_torsion",),
    "development": ("development_length",),
    "punching": ("flat_slab_punching",),
}


def clause_label(key: str) -> str:
    """Expander label for a clause, e.g. '📜 IS 456:2000 Cl. 22.2 — Effective Span'."""
    c = IS456_CLAUSES[key]
    return f"\U0001F4DC IS 456:2000 Cl. {c['clause']} \u2014 {c['title']}"


def get_clause(key: str) -> Dict[str, str]:
    """Clause record (clause, title, step, body) for ``key``; KeyError for an unknown key."""
    return IS456_CLAUSES[key]


def clauses_for_step(step: str) -> List[Dict[str, str]]:
    """Clause records belonging to a calculation step (empty list for an unknown step)."""
    return [{"key": k, **IS456_CLAUSES[k]} for k in IS456_CLAUSE_STEPS.get(step, ())]


# ---------------------------------------------------------------------------
# 7. Self-checks (run by test_validation.py and by:  python tables.py)
# ---------------------------------------------------------------------------
def run_self_checks() -> List[str]:
    """Return a list of failure messages (empty list == all checks passed)."""
    fails: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            fails.append(msg)

    # Shapes
    check(KT_GRID.shape == (len(KT_PT_AXIS), len(KT_FST_AXIS)), "KT_GRID shape mismatch")
    for g, arr in TAUC_TABLE.items():
        check(len(arr) == len(TAUC_PT_AXIS), f"TAUC_TABLE[{g}] length mismatch")
        check(bool(np.all(np.diff(arr) >= 0)), f"TAUC_TABLE[{g}] not monotonic in pt")
    check(bool(np.all(np.diff(KT_GRID, axis=1) <= 1e-9)), "KT_GRID must not increase with fst")
    check(bool(np.all(np.diff(KT_GRID, axis=0) <= 1e-9)), "KT_GRID must not increase with pt")

    # k_t lookups
    check(get_kt(0.5, 240.0)[0] == 1.23, "kt(0.5, 240) != 1.23 (grid node)")
    check(get_kt(1.0, 190.0)[0] == 1.20, "kt(1.0, 190) != 1.20 (grid node)")
    kt_lo, w_lo = get_kt(0.05, 100.0)
    check(kt_lo == 2.0 and len(w_lo) == 2, "kt clamp low (pt<0.2, fst<120) failed")
    kt_hi, w_hi = get_kt(5.0, 400.0)
    check(kt_hi == 0.67 and len(w_hi) == 2, "kt clamp high (pt>3, fst>290) failed")
    mid, _ = get_kt(0.7, 215.0)
    check(1.06 < mid < 1.29, "kt bilinear interior value out of bracket")
    # Regression guard against the empirical curve fit (tolerance 8 %)
    for i, pt in enumerate(KT_PT_AXIS):
        for j, fs in enumerate(KT_FST_AXIS):
            fit = _kt_curve_fit(float(pt), float(fs))
            if abs(KT_GRID[i, j] - fit) / fit > 0.08:
                check(False, f"KT_GRID[{pt},{fs}]={KT_GRID[i, j]} deviates >8% from curve fit {fit:.3f}")

    # tau_c
    check(get_tau_c(1.0, 20)[0] == 0.62, "tau_c(1.0, M20) != 0.62")
    check(get_tau_c(0.625, 20)[0] == 0.52, "tau_c(0.625, M20) interpolation != 0.52")
    t_lo, wl = get_tau_c(0.05, 25)
    check(t_lo == 0.29 and len(wl) == 1, "tau_c low clamp failed")
    t_hi, wh = get_tau_c(4.0, 40)
    check(t_hi == 1.01 and len(wh) == 1, "tau_c high clamp failed")

    # slab k factor (Eq. 6.11)
    check(slab_shear_k(150) == 1.3 and slab_shear_k(300) == 1.0, "slab k end values")
    check(abs(slab_shear_k(200) - 1.2) < 1e-9 and abs(slab_shear_k(250) - 1.1) < 1e-9, "slab k interior")

    # Ld/phi against bond-stress derivation
    for fy, row in LD_PHI_TABLE.items():
        for fck, val in row.items():
            check(derived_ld_over_phi(fy, fck) == val, f"Ld/phi mismatch fy={fy}, fck={fck}")

    # Exposure / cover
    check(get_exposure_requirements("Mild", 20, 10)["cover"] == 15, "Mild cover phi<12")
    check(get_exposure_requirements("Mild", 20, 12)["cover"] == 20, "Mild cover phi=12")
    r = get_exposure_requirements("Very Severe", 25, 12)
    check(r["fck"] == 35 and r["cover"] == 45, "Very Severe upgrade + cover allowance")
    r = get_exposure_requirements("Severe", 35, 12)
    check(r["cover"] == 40, "Severe fck>=35 cover allowance")
    r = get_exposure_requirements("Severe", 30, 12)
    check(r["cover"] == 45, "Severe fck=30 cover")

    # Flexural constants (spec vs derived: informational tolerance 1 %)
    for fy in SUPPORTED_FY:
        spec, der = FLEXURE_LIMITS[fy]["R_lim_factor"], derived_R_lim_factor(fy)
        check(abs(spec - der) / der < 0.01, f"R_lim factor Fe{fy}: spec {spec} vs derived {der:.4f}")

    # Rankine-Grashoff vs Table 27
    for r_val, ax, ay in zip(TABLE27_R, TABLE27_AX, TABLE27_AY):
        c = rankine_grashoff_coeffs(float(r_val))
        check(abs(c["alpha_x_pos"] - ax) <= 0.003, f"RG alpha_x vs Table 27 at r={r_val}")
        check(abs(c["alpha_y_pos"] - ay) <= 0.003, f"RG alpha_y vs Table 27 at r={r_val}")

    # Panel map
    for name in PANEL_BOUNDARIES:
        get_panel_config(name)
    check(torsion_corner_factor("D", "D") == 0.75, "torsion D-D")
    check(torsion_corner_factor("D", "C") == 0.375, "torsion D-C")
    check(torsion_corner_factor("C", "C") == 0.0, "torsion C-C")

    # --- Table 26 grid: shape, monotonicity, edge-map consistency ---
    for t, row in TABLE26.items():
        check(len(row["ax_neg"]) == 8 and len(row["ax_pos"]) == 8, f"TABLE26[{t}] column count")
        check(bool(np.all(np.diff(row["ax_pos"]) > 0)), f"TABLE26[{t}] ax_pos must rise with r")
        has_neg = bool(row["ax_neg"][0] > 0)
        check(bool(np.all(row["ax_neg"] > 0)) == has_neg, f"TABLE26[{t}] ax_neg partly zero")
        if has_neg:
            check(bool(np.all(np.diff(row["ax_neg"]) > 0)), f"TABLE26[{t}] ax_neg must rise with r")
            ratio = row["ax_neg"] / row["ax_pos"]
            check(bool(np.all(np.abs(ratio - 4.0 / 3.0) < 0.08)), f"TABLE26[{t}] ax-/ax+ not ~4/3")
        if row["ay_neg"] > 0:
            check(abs(row["ay_neg"] / row["ay_pos"] - 4.0 / 3.0) < 0.06, f"TABLE26[{t}] ay-/ay+ not ~4/3")
    for name, cfg in PANEL_BOUNDARIES.items():
        t = int(cfg["type"])
        long_cont = "C" in (cfg["l1"], cfg["l2"])
        short_cont = "C" in (cfg["s1"], cfg["s2"])
        check((TABLE26[t]["ax_neg"][0] > 0) == long_cont, f"Type {t}: ax- presence vs continuous long edge")
        check((TABLE26[t]["ay_neg"] > 0) == short_cont, f"Type {t}: ay- presence vs continuous short edge")
        for i, rv in enumerate(TABLE26_R):
            dev = abs(yield_line_alpha_x_pos(t, float(rv)) - TABLE26[t]["ax_pos"][i])
            check(dev <= 0.013, f"Type {t} r={rv}: closed form deviates {dev:.4f} from Table 26")

    # --- Table 26 lookups ---
    c, w = get_table26_coeffs(1, 1.0)
    check((c["alpha_x_neg"], c["alpha_x_pos"], c["alpha_y_neg"], c["alpha_y_pos"]) == (0.032, 0.024, 0.032, 0.024)
          and w == [], "Table 26 type 1, r=1.0 node")
    c, _ = get_table26_coeffs("Type 4: Two Adjacent Edges Discontinuous", 1.5)
    check((c["alpha_x_neg"], c["alpha_x_pos"], c["alpha_y_neg"], c["alpha_y_pos"]) == (0.075, 0.056, 0.047, 0.035),
          "Table 26 type 4, r=1.5 node")
    c, _ = get_table26_coeffs(1, 1.05)
    check(abs(c["alpha_x_neg"] - 0.0345) < 1e-9 and abs(c["alpha_x_pos"] - 0.026) < 1e-9, "Table 26 interpolation r=1.05")
    c, w = get_table26_coeffs(9, 2.2)
    check(c["alpha_x_pos"] == 0.107 and c["alpha_x_neg"] == 0.0 and len(w) == 1, "Table 26 clamp r>2.0")
    c, _ = get_table26_coeffs(6, 1.75)
    check(c["alpha_x_pos"] == 0.080 and c["alpha_y_neg"] == 0.045, "Table 26 type 6, r=1.75 node")

    # --- Continuous one-way / DDM tables ---
    check(abs(sum(DDM_INTERIOR_SPAN.values()) - 1.0) < 1e-9, "DDM interior span fractions must sum to 1")
    for k, v in DDM_END_SPAN.items():
        check(abs(v["pos"] + 0.5 * (v["int_neg"] + v["ext_neg"]) - 1.0) <= 0.006, f"DDM end-span '{k}' statics")
    check(TABLE12_SLAB["first_interior_neg"]["DL"] > TABLE12_SLAB["other_interior_neg"]["DL"],
          "Table 12: first interior support must govern interior supports")

    # --- site spacing helper and clause dictionary ---
    check([floor_to_25(v) for v in (74.9, 75, 99.9, 137, 150, 299.9, 300, 320)] == [50, 75, 75, 125, 150, 275, 300, 300],
          "floor_to_25 failed")
    check(all(v % SITE_SPACING_STEP == 0 for v in SITE_SPACINGS) and SITE_SPACINGS[0] == MIN_BAR_SPACING,
          "SITE_SPACINGS must be 25 mm multiples starting at the 75 mm minimum")
    for key, rec in IS456_CLAUSES.items():
        check(all(rec.get(f) for f in ("clause", "title", "step", "body")), f"IS456_CLAUSES['{key}'] incomplete")
        check(clause_label(key).startswith("\U0001F4DC IS 456:2000 Cl. "), f"clause_label('{key}') malformed")
    for step, keys in IS456_CLAUSE_STEPS.items():
        check(all(k in IS456_CLAUSES for k in keys), f"IS456_CLAUSE_STEPS['{step}'] refers to an unknown clause")
    check({c["clause"] for c in IS456_CLAUSES.values()} >= {"8.2.4 & Table 5", "22.2", "22.5 & Table 12", "23.2.1 & Fig. 4",
          "24.4 & Annex D-1.1 / Table 26", "D-1.8", "26.2.1 & Table 5.6", "26.5.2.1 & 26.5.2.2", "38.1 & Annex G",
          "40.2.1.1 & Tables 19 / 20", "31.2, 31.4 & 31.6"}, "IS 456 clause dictionary is missing a required clause")

    return fails


if __name__ == "__main__":
    problems = run_self_checks()
    if problems:
        print("SELF-CHECK FAILURES:")
        for p in problems:
            print(" -", p)
        raise SystemExit(1)
    print("tables.py self-checks: ALL PASSED")
