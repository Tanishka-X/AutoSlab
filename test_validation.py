"""
test_validation.py -- accuracy audit for the RC slab design engine (v2.0 rulebook)
===================================================================================
Run with either:
    pytest -q test_validation.py          (normal test run)
    python test_validation.py             (prints a categorised pass/fail accuracy audit)

How the cases are verified
--------------------------
* Hand-check cases: each recomputes the answer from first principles inside the test
  (independent of the engine's code path) and compares it with the engine.
* Textbook benchmarks (section 8): the printed Pillai & Menon (2nd Ed.) results for Examples
  5.2, 5.3, 11.2 and 11.7, as supplied by the project owner.  The engine and the book differ
  in a few documented conventions (trial-depth rounding, 15 mm vs 20 mm mild-exposure cover,
  support-moment span, spacing rounding).  Tests use the optional ``D_min`` / ``cover_override``
  inputs to reproduce the book's chosen D and cover, then compare every printed value with an
  explicit tolerance.  Anything the engine genuinely does not reproduce is marked ``known_gap``
  (strict xfail) so it stays visible and turns red if the behaviour ever changes.
* Table cases pin published IS 456 lookup values.
* Guardrail cases exercise validation, clamping, routing, MAX_D and the 75 mm spacing rule.
* A seeded random sweep asserts that every PASS design obeys the rulebook invariants.
"""

from __future__ import annotations

import math
import random
import sys

import pytest

from slab_engine import (
    FLAT_PANEL_POSITIONS, SUPPORT_COLUMN, SUPPORT_FLEX_BEAM, SUPPORT_TWO_EDGES, SUPPORT_WALL,
    BOUNDARY_ONE_WAY, MAX_UTIL, VERDICT_LOW_MARGIN, run_slab_design, two_way_ld_basic,
)
from tables import (
    EXPOSURE_RULES, MAX_D, MIN_BAR_SPACING, PANEL_BOUNDARIES, get_kt, get_table26_coeffs, get_tau_c,
    get_exposure_requirements, rankine_grashoff_coeffs, run_self_checks, slab_shear_k,
)

CATEGORY = {}          # test name -> category, for the audit printout


def cat(name):
    def deco(fn):
        CATEGORY[fn.__name__] = name
        return fn
    return deco


# ---------------------------------------------------------------------------
# Independent reference helpers (deliberately re-derived, not imported)
# ---------------------------------------------------------------------------
def floor25(v):
    return int(math.floor(v / 25.0 + 1e-9) * 25)


def ref_flexure(Mu, d, D, fck, fy, phi):
    """
    Ast,reqd, Ast,min and the spacing for a 1000 mm strip (rulebook A3 + the 10 % site reserve):
    Ast,prov >= max(Ast,reqd / 0.90, Ast,min), spacing rounded DOWN to a multiple of 25 mm, cap min(3d, 300).
    """
    R = Mu * 1e6 / (1000.0 * d * d)
    pt = 50.0 * fck / fy * (1.0 - math.sqrt(1.0 - 4.598 * R / fck))
    ast = pt / 100.0 * 1000.0 * d
    ast_min = (0.0015 if fy == 250 else 0.0012) * 1000.0 * D
    target = max(ast / 0.90, ast_min)
    s = floor25(min(1000.0 * math.pi * phi ** 2 / 4.0 / target, floor25(min(3.0 * d, 300.0))))
    return R, ast, ast_min, s


BASE_ONE_WAY = dict(
    support_type=SUPPORT_TWO_EDGES, boundary_type="Simply Supported", corner_restrained=False,
    n_spans=1, span_diff_pct=0.0, lxn=3000, lyn=5000, bs=230, w_LL=3.0, w_FF=1.0,
    exposure="Mild", fck=20, fy=415, phi=10, phi_dist=8,
)
BASE_TWO_WAY = {**BASE_ONE_WAY, "support_type": SUPPORT_WALL, "corner_restrained": True, "lxn": 4000, "lyn": 5000}
BASE_FLAT = dict(
    support_type=SUPPORT_COLUMN, boundary_type="Flat Slab", lxn=5600, lyn=5600, c1=400, c2=400, H=3200,
    n_spans=3, n_spans_y=3, w_LL=3.0, w_FF=1.5, fck=25, fy=415, phi=12, phi_dist=8, exposure="Moderate",
)
TYPE = {n: k for k in PANEL_BOUNDARIES for n in [int(k.split(":")[0].split()[1])]}


def one_way(**kw):
    return run_slab_design({**BASE_ONE_WAY, **kw})


def two_way(**kw):
    return run_slab_design({**BASE_TWO_WAY, **kw})


def flat(**kw):
    return run_slab_design({**BASE_FLAT, **kw})


# ===========================================================================
# 1. Lookup tables
# ===========================================================================
@cat("Tables")
def test_tables_internal_self_checks():
    assert run_self_checks() == []


@cat("Tables")
def test_table26_published_nodes():
    c, _ = get_table26_coeffs(1, 1.0)
    assert (c["alpha_x_neg"], c["alpha_x_pos"], c["alpha_y_neg"], c["alpha_y_pos"]) == (0.032, 0.024, 0.032, 0.024)
    assert get_table26_coeffs(9, 1.5)[0]["alpha_x_pos"] == 0.089
    assert get_table26_coeffs(8, 2.0)[0]["alpha_y_neg"] == 0.057
    assert get_table26_coeffs(3, 1.75)[0]["alpha_x_neg"] == 0.077


@cat("Tables")
def test_table26_interpolation_and_clamp():
    c, w = get_table26_coeffs(1, 1.05)
    assert c["alpha_x_neg"] == pytest.approx(0.0345) and c["alpha_x_pos"] == pytest.approx(0.026) and w == []
    c, w = get_table26_coeffs(4, 2.3)
    assert c["alpha_x_pos"] == 0.069 and len(w) == 1


@cat("Tables")
def test_rankine_grashoff_matches_table27():
    c = rankine_grashoff_coeffs(1.0)
    assert c["alpha_x_pos"] == pytest.approx(0.0625, abs=1e-4) and c["alpha_y_pos"] == pytest.approx(0.0625, abs=1e-4)
    assert rankine_grashoff_coeffs(2.0)["alpha_x_pos"] == pytest.approx(0.1176, abs=1e-3)   # Table 27: 0.118


@cat("Tables")
def test_kt_grid_nodes_and_clamping():
    assert get_kt(0.5, 240.0)[0] == 1.23 and get_kt(1.0, 190.0)[0] == 1.20
    kt, w = get_kt(0.05, 100.0)
    assert kt == 2.0 and len(w) == 2                       # both clamps reported
    kt, w = get_kt(5.0, 400.0)
    assert kt == 0.67 and len(w) == 2


@cat("Tables")
def test_tau_c_and_slab_k():
    assert get_tau_c(1.0, 20)[0] == 0.62 and get_tau_c(0.625, 20)[0] == 0.52
    assert get_tau_c(0.05, 25)[1] and get_tau_c(4.0, 40)[0] == 1.01
    assert [slab_shear_k(d) for d in (150, 200, 250, 300)] == [1.3, 1.2, 1.1, 1.0]


@cat("Tables")
def test_exposure_grade_then_cover():
    r = get_exposure_requirements("Very Severe", 25, 12)
    assert r["fck"] == 35 and r["cover"] == 45             # grade upgraded first, then the M35 allowance
    assert get_exposure_requirements("Mild", 20, 10)["cover"] == 15
    assert get_exposure_requirements("Severe", 30, 12)["cover"] == 45


# ===========================================================================
# 2. Module A -- one-way slabs (Example 5.2 / 5.3 type problems)
# ===========================================================================
@cat("Module A hand-check")
def test_A_simply_supported_matches_hand_calculation():
    r = one_way()
    assert r["status"] == "PASS" and r["D"] == 140 and r["cover"] == 15          # trial 3000/25 + 15 + 5
    d, D, phi = 120.0, 140, 10
    lx = min(3000 + d, 3000 + 230) / 1000
    wu = 1.5 * (25 * D / 1000 + 1.0) + 1.5 * 3.0
    Mu = wu * lx ** 2 / 8
    R, ast, ast_min, s = ref_flexure(Mu, d, D, 20, 415, phi)
    assert r["wu"] == pytest.approx(wu, abs=0.01) and r["lx_m"] == pytest.approx(lx, abs=1e-3)
    assert r["moments"]["Mu_pos"] == pytest.approx(Mu, abs=0.01)
    f = r["reinf_short"]
    assert f["R"] == pytest.approx(R, abs=1e-3) and f["Ast_reqd"] == pytest.approx(ast, abs=0.1)
    assert f["spacing"] == s == 200 and f["Ast_prov"] == pytest.approx(1000 * math.pi * 25 / 200, abs=0.1)
    assert f["Ast_reqd"] / f["Ast_prov"] <= 0.90                                   # U_steel with the 10 % reserve
    assert r["reinf_short_top"] is None and r["anchorage_Ld_mm"] is None
    assert r["audit"]["ld_basic"] == 20.0
    # distribution steel = Ast,min = 0.12 % b D, 8 mm bars, s <= min(5d, 450)
    assert r["reinf_dist"]["Ast_reqd"] == pytest.approx(0.0012 * 1000 * D, abs=0.1) and r["reinf_dist"]["spacing"] == 275


@cat("Module A hand-check")
def test_A_simply_supported_checks_recomputed_independently():
    r = one_way()
    a, d = r["audit"], r["dx"]
    kt, _ = get_kt(r["reinf_short"]["pt_prov"], 0.58 * 415 * r["reinf_short"]["Ast_reqd"] / r["reinf_short"]["Ast_prov"])
    assert a["kt"] == pytest.approx(kt, abs=1e-3) and a["ld_max"] == pytest.approx(20 * kt, abs=0.01)
    assert a["ld_prov"] == pytest.approx(3120 / d, abs=0.01) and a["ld_prov"] <= a["ld_max"]
    Vu = r["wu"] * (0.5 * 3.0 - d / 1000)
    assert r["Vu"] == pytest.approx(Vu, abs=0.01)
    assert a["tau_v"] == pytest.approx(Vu * 1000 / (1000 * d), abs=1e-3) and a["k"] == 1.3


@cat("Module A hand-check")
def test_A_first_interior_support_uses_average_of_end_and_interior_span():
    """Wide supports (b_s > l/12): l_end = l_xn + d/2, l_int = l_xn; Table 12 first interior support on (l_end + l_int)/2."""
    r = one_way(boundary_type="Continuous", n_spans=4, lxn=3400, bs=300, w_LL=4.0, w_FF=1.5, exposure="Moderate",
                fck=25, phi=8, D_min=160)
    assert r["status"] == "PASS" and r["D"] == 160
    d = r["dx"]
    l_end, l_int = 3.4 + d / 2000, 3.4
    l_avg = 0.5 * (l_end + l_int)
    dl, ll = 1.5 * (25 * 0.16 + 1.5), 1.5 * 4.0
    m, sp = r["moments"], r["continuous_spans"]
    assert (sp["l_end_m"], sp["l_int_m"], sp["l_first_support_m"]) == (pytest.approx(l_end, abs=1e-3), 3.4, pytest.approx(l_avg, abs=1e-3))
    assert m["end_span_pos"] == pytest.approx((dl / 12 + ll / 10) * l_end ** 2, abs=0.01)
    assert m["end_support_neg"] == pytest.approx((dl + ll) / 24 * l_end ** 2, abs=0.01)
    assert m["first_interior_support_neg"] == pytest.approx((dl / 10 + ll / 9) * l_avg ** 2, abs=0.01)
    assert m["interior_span_pos"] == pytest.approx((dl / 16 + ll / 12) * l_int ** 2, abs=0.01)
    assert m["other_interior_support_neg"] == pytest.approx((dl / 12 + ll / 9) * l_int ** 2, abs=0.01)


@cat("Module A hand-check")
def test_A_continuous_three_span_uses_table12_and_ld_basic_23():
    r = one_way(boundary_type="Continuous", n_spans=3, lxn=4000)
    assert r["status"] == "PASS" and r["D"] == 145                                # trial 4000/32 + 15 + 5
    lx = (4000 + 125) / 1000                                                       # b_s = 230 < min(l/12, 600): SS rule
    dl, ll = 1.5 * (25 * 0.145 + 1.0), 1.5 * 3.0
    m = r["moments"]
    assert m["end_span_pos"] == pytest.approx((dl / 12 + ll / 10) * lx ** 2, abs=0.01)
    assert m["first_interior_support_neg"] == pytest.approx((dl / 10 + ll / 9) * lx ** 2, abs=0.01)
    assert m["interior_span_pos"] == pytest.approx((dl / 16 + ll / 12) * lx ** 2, abs=0.01)
    assert m["other_interior_support_neg"] == pytest.approx((dl / 12 + ll / 9) * lx ** 2, abs=0.01)
    assert m["end_support_neg"] == pytest.approx((dl + ll) / 24 * lx ** 2, abs=0.01)
    assert r["audit"]["ld_basic"] == 23.0                                          # (20 + 26)/2, Example 5.3
    assert r["Vu"] == pytest.approx(r["wu"] * (0.6 * 4.0 - 0.125), abs=0.01)       # IS 456 Table 13
    # sagging steel for the end span, hogging steel for the first interior support
    _, ast_b, _, s_b = ref_flexure(m["Mu_pos"], 125.0, 145, 20, 415, 10)
    _, ast_t, _, s_t = ref_flexure(m["Mu_neg"], 125.0, 145, 20, 415, 10)
    assert r["reinf_short"]["spacing"] == s_b and r["reinf_short_top"]["spacing"] == s_t


@cat("Module A hand-check")
def test_A_two_span_and_unequal_span_use_elastic_fallback():
    for kw in (dict(n_spans=2), dict(n_spans=4, span_diff_pct=20.0)):
        r = one_way(boundary_type="Continuous", lxn=4000, **kw)
        assert r["status"] == "PASS" and "Elastic Fallback" in r["classification"]
        lx = (4000 + (r["D"] - 15 - 5)) / 1000
        wu_dl = 1.5 * (25 * r["D"] / 1000 + 1.0)
        wu_ll = 4.5
        assert r["moments"]["Mu_neg"] == pytest.approx(0.125 * (wu_dl + wu_ll) * lx ** 2, abs=0.02)
        assert r["moments"]["Mu_pos"] == pytest.approx((0.0703 * wu_dl + 0.0957 * wu_ll) * lx ** 2, abs=0.02)
        assert r["Vu"] == pytest.approx(r["wu"] * (0.625 * 4.0 - r["dx"] / 1000), abs=0.02)


@cat("Module A hand-check")
def test_A_cantilever_moment_anchorage_and_top_steel():
    r = one_way(boundary_type="Cantilever", lxn=1500, lyn=4000)
    assert r["status"] == "PASS" and r["D"] == 210                                 # trial 1500/8 + 15 + 5
    lx = 1.5 + r["dx"] / 2000
    assert r["lx_m"] == pytest.approx(lx, abs=1e-3)
    assert r["moments"]["Mu_neg"] == pytest.approx(r["wu"] * lx ** 2 / 2, abs=0.02) and r["moments"]["Mu_pos"] == 0.0
    assert r["reinf_short"] is None and r["reinf_short_top"]["phi"] == 10
    assert r["anchorage_Ld_mm"] == 470                                             # 47 phi, M20 / Fe415 (Table 5.6)
    assert r["audit"]["ld_basic"] == 7.0
    assert r["Vu"] == pytest.approx(r["wu"] * 1.5, abs=0.02)                       # taken at the support face


@cat("Module A hand-check")
def test_A_cantilever_anchorage_other_grades():
    assert one_way(boundary_type="Cantilever", lxn=1500, fy=500, fck=25, exposure="Moderate")["anchorage_Ld_mm"] == 490  # 49 phi
    assert one_way(boundary_type="Cantilever", lxn=1500, fy=250)["anchorage_Ld_mm"] == 450                              # 45 phi


# ===========================================================================
# 3. Module B -- two-way slabs (Example 11.2 type problems)
# ===========================================================================
@cat("Module B hand-check")
def test_B_interior_square_panel_coefficients_and_moments():
    r = two_way(boundary_type=TYPE[1], lxn=4000, lyn=4000)
    assert r["status"] == "PASS" and r["r"] == pytest.approx(1.0, abs=1e-3)
    assert r["alphas"] == {"alpha_x_pos": 0.024, "alpha_x_neg": 0.032, "alpha_y_pos": 0.024, "alpha_y_neg": 0.032}
    lx = (4000 + r["dx"]) / 1000
    m = r["moments"]
    assert m["Mux_neg"] == pytest.approx(0.032 * r["wu"] * lx ** 2, abs=0.02)
    assert m["Muy_pos"] == pytest.approx(0.024 * r["wu"] * lx ** 2, abs=0.02)
    assert r["dy"] == pytest.approx(r["dx"] - r["phi"], abs=1e-6)                  # long-span bars sit above
    assert r["torsion_mesh"]["discontinuous_corner"].startswith("Not required")
    assert r["torsion_mesh"]["mixed_corner"].startswith("Not required")
    assert r["audit"]["ld_basic"] == 26.0


@cat("Module B hand-check")
def test_B_type4_steel_moments_and_torsion_schedule():
    r = two_way(boundary_type=TYPE[4])
    assert r["status"] == "PASS" and r["D"] == 140
    dx, dy = r["dx"], r["dy"]
    assert (dx, dy) == (120.0, 110.0)
    lx, ly = (4000 + dx) / 1000, (5000 + dy) / 1000
    co, _ = get_table26_coeffs(TYPE[4], ly / lx)
    wu = 1.5 * (25 * 0.140 + 1.0) + 4.5
    assert r["moments"]["Mux_pos"] == pytest.approx(co["alpha_x_pos"] * wu * lx ** 2, abs=0.02)
    assert r["moments"]["Muy_neg"] == pytest.approx(co["alpha_y_neg"] * wu * lx ** 2, abs=0.02)
    _, ast, ast_min, s = ref_flexure(r["moments"]["Mux_neg"], dx, 140, 20, 415, 10)
    assert r["reinf_short_top"]["spacing"] == s
    # corners: 1 discontinuous-discontinuous, 2 mixed, 1 continuous-continuous
    tm = r["torsion_mesh"]
    assert tm["corner_counts"] == {"discontinuous": 1, "mixed": 2, "continuous": 1}
    ast_x = r["reinf_short"]["Ast_prov"]
    dd, mx = tm["details"]["discontinuous"], tm["details"]["mixed"]
    assert dd["Ast_per_layer"] == pytest.approx(0.75 * ast_x, abs=0.1) and mx["Ast_per_layer"] == pytest.approx(0.375 * ast_x, abs=0.1)
    for det in (dd, mx):
        assert det["n_bars"] == math.ceil(0.2 * lx * 1000 / det["spacing"]) + 1
        assert det["spacing"] <= min(3 * dx, 300) and det["spacing"] % 5 == 0
    assert tm["mesh_zone_size_mm"] == math.ceil(0.2 * lx * 1000 / 5 - 1e-9) * 5
    assert f"4 layers of {dd['n_bars']}-{dd['phi']}mm @ {dd['spacing']}mm c/c" in tm["discontinuous_corner"]
    # discontinuous-edge top steel = 0.5 Ast,midspan, extending 0.1 l
    ds = r["discontinuous_edge_top"]["short_span_bars_at_long_edges"]
    assert ds["Ast_reqd"] == pytest.approx(0.5 * ast_x, abs=0.1) and ds["extent_mm"] == math.ceil(0.1 * lx * 1000 / 5) * 5
    assert r["audit"]["ld_basic"] == 23.0
    es = r["edge_strips"]["short_span_bars"]
    assert es["Ast_reqd"] == pytest.approx(0.0012 * 1000 * 140, abs=0.1)


@cat("Module B hand-check")
def test_B_four_discontinuous_edges_has_four_torsion_corners():
    r = two_way(boundary_type=TYPE[9])
    tm = r["torsion_mesh"]
    assert tm["corner_counts"] == {"discontinuous": 4, "mixed": 0, "continuous": 0}
    assert tm["mixed_corner"].startswith("Not required") and r["audit"]["ld_basic"] == 20.0
    assert r["reinf_short_top"] is None and r["reinf_long_top"] is None


@cat("Module B hand-check")
def test_B_unrestrained_corners_use_rankine_grashoff_without_torsion_steel():
    r = two_way(boundary_type=TYPE[9], corner_restrained=False)
    assert r["status"] == "PASS" and r["torsion_mesh"] is None and "Rankine-Grashoff" in r["classification"]
    co = rankine_grashoff_coeffs(r["r"])
    assert r["alphas"]["alpha_x_pos"] == co["alpha_x_pos"] and r["alphas"]["alpha_x_neg"] == 0.0
    lx = (4000 + r["dx"]) / 1000
    assert r["moments"]["Mux_pos"] == pytest.approx(co["alpha_x_pos"] * r["wu"] * lx ** 2, abs=0.02)
    # continuity of a non-type-9 panel is ignored with a warning when corners are free
    w = two_way(boundary_type=TYPE[1], corner_restrained=False)["warnings"]
    assert any("simply supported" in x for x in w)


@cat("Module B hand-check")
def test_B_ld_basic_follows_short_span_continuity():
    expected = {1: 26.0, 2: 23.0, 3: 23.0, 4: 23.0, 5: 23.0, 6: 20.0, 7: 23.0, 8: 20.0, 9: 20.0}
    for n, ld in expected.items():
        assert two_way_ld_basic(__import__("tables").get_panel_config(TYPE[n])) == ld, n
    assert two_way_ld_basic(None) == 20.0


@cat("Module B hand-check")
def test_B_shortcut_trial_depth_eq_11_1():
    # l_xn <= 3500 and w_LL <= 3: Fe415 continuous -> D >= l/32, which the loop then confirms
    r = two_way(boundary_type=TYPE[1], lxn=3200, lyn=3200)
    assert r["status"] == "PASS" and r["D"] >= math.ceil(3200 / 32 / 5) * 5


# ===========================================================================
# 4. Module C -- flat plates and flat slabs (Example 11.7 type problems)
# ===========================================================================
def _flat_independent(r, c1=400.0, c2=400.0, lxn=5600.0, lyn=5600.0, fck=25, fy=415, cover=30.0, phi=None):
    phi = phi or r["phi"]
    d = r["D"] - cover - phi
    wu = r["wu"]
    b1, b2 = c1 + d, c2 + d
    bo = 2 * (b1 + b2)
    area = (lxn + c1) * (lyn + c2) / 1e6
    Vu2 = wu * (area - b1 * b2 / 1e6)
    gf = 1 / (1 + (2 / 3) * math.sqrt(b1 / b2))
    Jc = d * b1 ** 3 / 6 + b1 * d ** 3 / 6 + d * b2 * b1 ** 2 / 2
    Munb = 0.035 * r["wu_LL"] * ((lyn + c2) / 1000) * (lxn / 1000) ** 2
    tau = Vu2 * 1000 / (bo * d) + (1 - gf) * Munb * 1e6 * (b1 / 2) / Jc
    tau_c = min(0.5 + min(c1, c2) / max(c1, c2), 1.0) * 0.25 * math.sqrt(fck)
    return tau, tau_c, Vu2, bo, d


@cat("Module C hand-check")
def test_C_flat_plate_thickness_moments_and_ddm_split():
    r = flat()
    assert r["status"] == "PASS" and r["classification"].startswith("Flat Plate")
    assert r["thickness"]["D_req_C1"] == pytest.approx(5600 * (0.6 + 0.415) / 30, abs=0.1)      # Eq. 11.25
    assert r["D"] >= 190 and r["D"] % 5 == 0
    wu = r["wu"]
    Mo = wu * 6.0 * 5.6 ** 2 / 8
    mx = r["moments"]["x"]
    assert mx["Mo"] == pytest.approx(Mo, rel=1e-3)          # wu is reported to 2 decimals
    assert mx["neg_int"] == pytest.approx(0.65 * Mo, abs=0.05) and mx["pos"] == pytest.approx(0.35 * Mo, abs=0.05)
    cs = r["reinf_strips"]["x"]["column_strip"]
    assert cs["width_mm"] == 3000                                                      # 0.25 l each side
    assert cs["neg_int"]["M_strip_kNm"] == pytest.approx(0.75 * 0.65 * Mo, abs=0.05)
    assert cs["pos"]["M_strip_kNm"] == pytest.approx(0.60 * 0.35 * Mo, abs=0.05)
    ms = r["reinf_strips"]["x"]["middle_strip"]
    assert ms["neg_int"]["M_strip_kNm"] == pytest.approx(0.25 * 0.65 * Mo, abs=0.05)
    assert cs["neg_ext"] is None                                                       # interior panel


@cat("Module C hand-check")
def test_C_punching_shear_recomputed_independently():
    r = flat()
    tau, tau_c, Vu2, bo, d = _flat_independent(r)
    p = r["punching"]["column"]
    assert p["bo"] == pytest.approx(bo, abs=0.2) and p["d"] == pytest.approx(d, abs=0.1)
    assert p["Vu2"] == pytest.approx(Vu2, rel=1e-3)
    assert p["tau_v2"] == pytest.approx(tau, abs=2e-3) and p["tau_c2"] == pytest.approx(tau_c, abs=2e-3)
    assert p["status"] == ("PASS" if tau <= tau_c else "REINF" if tau <= 1.5 * tau_c else "FAIL")
    assert p["status"] != "FAIL"


@cat("Module C hand-check")
def test_C_punching_stirrup_branch_and_ks_for_rectangular_column():
    r = flat(c1=300, c2=600, lyn=5600, lxn=5600)
    p = r["punching"]["column"]
    assert p["beta_c"] == pytest.approx(0.5, abs=1e-3) and p["ks"] == pytest.approx(1.0, abs=1e-3)     # min(0.5 + 0.5, 1)
    r2 = flat(c1=300, c2=900)
    assert r2["punching"]["column"]["ks"] == pytest.approx(0.5 + 300 / 900, abs=1e-3)
    # any design that needs stirrups must report Asv from (tau_v2 - 0.5 tau_c2) bo d / 0.87 fy
    for rr in (r, r2, flat(w_LL=2.0, w_FF=1.0)):
        pc = rr["punching"]["column"]
        if pc["status"] == "REINF":
            assert pc["Asv_mm2"] == pytest.approx((pc["tau_v2"] - 0.5 * pc["tau_c2"]) * pc["bo"] * pc["d"] / (0.87 * 415), rel=2e-3)
            assert pc["tau_c2"] < pc["tau_v2"] <= 1.5 * pc["tau_c2"] + 1e-9
        else:
            assert pc["Asv_mm2"] is None


@cat("Module C hand-check")
def test_C_deflection_factor_0_9_without_drop_panel():
    r = flat()
    a = r["audit"]
    assert a["kc"] == 0.9 and a["ld_basic"] == 26.0
    assert a["ld_max"] == pytest.approx(26.0 * a["kt"] * 0.9, abs=0.01) and a["ld_prov"] <= a["ld_max"]
    assert a["D_provided"] >= a["D_req_C1"]
    rd = flat(drop_projection=100, xd=1000, lxn=6600, lyn=6600)
    assert rd["status"] == "PASS" and rd["Dd"] == rd["D"] + 100 and rd["audit"]["kc"] == 1.0
    assert rd["audit"]["ld_max"] == pytest.approx(26.0 * rd["audit"]["kt"], abs=0.01)
    assert rd["punching"]["drop_edge"] is not None and rd["classification"].startswith("Flat Slab with Drop")


@cat("Module C hand-check")
def test_C_drop_panel_fixed_projection_thickness_formula_and_rules():
    rd = flat(drop_projection=100, xd=1000, lxn=6600, lyn=6600)
    D, ln = rd["D"], 6600.0
    Dd = D + 100.0                                      # the drop follows D as the loop steps the slab
    assert rd["Dd"] == Dd and rd["drop_projection"] == 100
    expected = ln * 1.015 / (30 * (1 + (2 * 1000 / ln) * (Dd - D) / D))
    assert rd["thickness"]["D_req_C1"] == pytest.approx(max(expected, 125.0), abs=0.2) and D >= expected
    # a projection below 0.25 D is raised to 0.25 D (rounded up to 5 mm) and the user is told
    rt = flat(drop_projection=20, xd=1000, lxn=6600, lyn=6600)
    assert rt["status"] == "PASS" and rt["drop_projection"] == math.ceil(0.25 * rt["D"] / 5.0) * 5 and rt["drop_projection"] > 20
    assert any("Drop projection raised" in w for w in rt["warnings"])
    # a drop panel without x_d is simply a flat plate; x_d with a zero projection, or the retired D_d input, is an error
    assert flat(drop_projection=100)["classification"].startswith("Flat Plate")
    assert flat(xd=1000, drop_projection=0)["status"] == "ERROR"
    assert flat(Dd=300, xd=1000)["status"] == "ERROR"


@cat("Module C hand-check")
def test_C_end_span_factors_edge_beam_increase_and_shear_amplification():
    ri, re = flat(), flat(panel_position_x="End Span - No Edge Beam")
    assert re["status"] == "PASS"
    assert re["thickness"]["D_req_C1"] == pytest.approx(1.10 * ri["thickness"]["D_req_C1"], abs=0.1)   # +10 %, alpha_b < 0.8
    assert flat(panel_position_x="End Span - With Edge Beam", alpha_edge_beam=1.0)["thickness"]["D_req_C1"] == pytest.approx(ri["thickness"]["D_req_C1"], abs=0.1)
    mx = re["moments"]["x"]
    assert mx["pos"] == pytest.approx(0.52 * mx["Mo"], abs=0.05) and mx["neg_int"] == pytest.approx(0.70 * mx["Mo"], abs=0.05)
    assert mx["neg_ext"] == pytest.approx(0.26 * mx["Mo"], abs=0.05)
    cs = re["reinf_strips"]["x"]["column_strip"]
    assert cs["neg_ext"]["M_strip_kNm"] == pytest.approx(1.00 * 0.26 * mx["Mo"], abs=0.05)          # column strip takes 100 %
    assert any("15 %" in n for n in re["notes"]) and not any("15 %" in n for n in ri["notes"])
    assert re["audit"]["ld_basic"] == 23.0
    tau_amp = re["punching"]["column"]
    assert tau_amp["Vu2"] == pytest.approx(1.15 * re["wu"] * ((5600 + 400) ** 2 / 1e6 - (400 + tau_amp["d"]) ** 2 / 1e6), rel=1e-3)


@cat("Module C hand-check")
def test_C_ddm_not_permitted_returns_info_with_reason():
    for kw, text in (
        (dict(n_spans=2), "N_spans"),
        (dict(lateral_loads=True), "lateral"),
        (dict(column_offset_pct=12.0), "offset"),
        (dict(span_diff_pct=40.0), "span difference"),
        (dict(lxn=3000, lyn=7000), "aspect ratio"),
    ):
        r = flat(**kw)
        assert r["status"] == "INFO" and r["route"] == "EFM" and text in r["message"], kw
        assert r["D_min_C1"] >= 125
    # live load > 3 x dead load is evaluated at the converged self-weight
    r = flat(lxn=4000, lyn=4000, w_LL=20.0, w_FF=0.0)
    assert r["status"] == "INFO" and "w_u,LL" in r["message"]


# ===========================================================================
# 5. Routing and guardrails
# ===========================================================================
@cat("Routing")
def test_routing_by_aspect_ratio_and_support():
    assert two_way(boundary_type=TYPE[1], lxn=4000, lyn=8000)["module"] == "B"                  # r = 2.0 -> two-way
    r = two_way(boundary_type=TYPE[1], lxn=4000, lyn=8100)                                       # r > 2.0 -> one-way
    assert r["module"] == "A" and any("one-way" in w for w in r["warnings"])
    assert two_way(boundary_type=TYPE[9], lxn=3000, lyn=7000)["classification"].startswith("Simply Supported")
    assert one_way(lxn=3000, lyn=3200)["module"] == "A"                                          # two opposite edges stay one-way
    assert one_way(boundary_type="Cantilever", lxn=1500, lyn=1500)["module"] == "A"
    assert run_slab_design({**BASE_ONE_WAY, "support_type": SUPPORT_WALL, "lyn": 3500})["module"] == "B"
    assert flat()["module"] == "C"


@cat("Routing")
def test_beam_stiffness_rule_and_flexible_beams():
    kw = dict(boundary_type=TYPE[1], lxn=4000, lyn=5000)
    ok = two_way(**kw, beam_depth=600)
    assert ok["status"] == "PASS" and any("verified stiff" in n for n in ok["notes"])
    bad = two_way(**kw, beam_depth=200)
    assert bad["status"] == "INFO" and bad["route"] == "flexible beams" and bad["reference_design"]["status"] == "PASS"
    need = 2.5 * ok["D"]                     # r = 1.25 <= 1.5
    assert two_way(**kw, beam_depth=need)["status"] == "PASS" and two_way(**kw, beam_depth=need - 5)["status"] == "INFO"
    fb = run_slab_design({**BASE_TWO_WAY, "support_type": SUPPORT_FLEX_BEAM, "alpha_bm": 1.2})
    assert fb["status"] == "INFO" and fb["D_min_C1"] >= 125


@cat("Guardrails")
def test_preflight_validation_reports_every_problem():
    r = one_way(lyn=2000)
    assert r["status"] == "ERROR" and "l_yn >= l_xn" in r["message"]
    r = one_way(fck=22, phi=14, exposure="Bogus", w_LL=-1)
    assert r["status"] == "ERROR" and len(r["errors"]) >= 4
    assert one_way(boundary_type="Continuous", n_spans=1)["status"] == "ERROR"
    assert two_way(boundary_type="Continuous", lxn=4000, lyn=5000)["status"] == "ERROR"
    assert one_way(w_LL=None)["status"] == "ERROR" and one_way(lxn=0)["status"] == "ERROR"
    assert one_way(bs=0)["status"] == "ERROR" and one_way(support_type="Mystery")["status"] == "ERROR"
    assert flat(c1=0)["status"] == "ERROR" and flat(panel_position_x="nowhere")["status"] == "ERROR"
    assert two_way(boundary_type="Type 99")["status"] == "ERROR"


@cat("Guardrails")
def test_grade_auto_minimum_locked_fail_and_cover_enforced():
    # Auto grade = IS 456 Table 5 minimum for the exposure (then the cover allowance of that grade)
    r = one_way(exposure="Very Severe", fck="Auto")
    assert r["status"] == "PASS" and r["fck_used"] == 35 and r["cover"] == 45
    assert any("Auto = M35" in w for w in r["warnings"])
    assert one_way(exposure="Extreme", fck="Auto")["cover"] == 75
    # An explicit grade below the minimum is LOCKED -> FAIL (Cl. 8.2.4 / Table 5), never silently upgraded
    r = one_way(exposure="Very Severe", fck=20)
    assert r["status"] == "FAIL" and "Table 5" in r["message"] and "fck_used" not in r
    # explicit grade at/above the minimum is used exactly as given
    assert one_way(exposure="Very Severe", fck=40)["fck_used"] == 40
    assert one_way(phi=12)["cover"] == 20 and one_way(phi=10)["cover"] == 15


@cat("Guardrails")
def test_locked_bar_never_changes_and_auto_steps_up_only_for_spacing():
    # A locked phi > D/8 is never stepped down: D is raised instead (Cl. 26.5.2.2)
    r = one_way(lxn=2000, phi=16)
    assert r["status"] == "PASS" and r["phi_bot"] == r["phi"] == 16 and r["phi"] <= r["D"] / 8
    assert not any("changed from" in w for w in r["warnings"])
    # a locked small bar that cannot reach spacing >= 75 mm FAILS rather than switching bar
    r = one_way(lxn=5000, lyn=6000, phi=8, phi_dist=8, w_LL=10.0)
    assert r["status"] == "FAIL" and "0.90" in r["message"]
    # Auto bars start at 10 mm (8 mm distribution) and step up only when the spacing would be < 75 mm
    r = one_way(lxn=3000)
    assert r["status"] == "PASS" and (r["phi_bot"], r["phi_dist"]) == (10, 8) and r["phi_bot"] == r["phi"]
    r = one_way(lxn=5000, lyn=6000, w_LL=10.0, phi=0, phi_dist=0)
    assert r["status"] == "PASS" and r["phi_bot"] == 12 and r["reinf_short"]["spacing"] >= MIN_BAR_SPACING
    assert any("Auto bottom bars: 12 mm" in w for w in r["warnings"])


@cat("Guardrails")
def test_max_d_cap_and_termination():
    r = one_way(lxn=12000, lyn=14000, w_LL=50.0)
    assert r["status"] == "FAIL" and "MAX_D = 600" in r["message"]
    r = one_way(boundary_type="Cantilever", lxn=4700, lyn=6000)
    assert r["status"] == "FAIL" and "trial depth" in r["message"]
    assert flat(lxn=15000, lyn=15000, w_LL=10.0)["status"] in ("FAIL", "PASS")                   # must return, never hang


@cat("Guardrails")
def test_table_clamp_notices_reach_the_result():
    r = two_way(boundary_type=TYPE[1], lxn=4000, lyn=5000)
    assert r["audit"]["kt"] == pytest.approx(r["audit"]["ld_max"] / 26.0, abs=0.01) and r["audit"]["kt"] <= 2.0
    if r["reinf_short"]["pt_prov"] < 0.2:
        assert any("clamped to 0.20%" in w for w in r["warnings"])


@cat("Guardrails")
def test_input_is_never_mutated():
    inp = dict(BASE_TWO_WAY, boundary_type=TYPE[4])
    snap = dict(inp)
    run_slab_design(inp)
    assert inp == snap


# ===========================================================================
# 6. Randomised invariant sweep
# ===========================================================================
def _random_input(rng):
    kind = rng.choice(["wall2", "wall1", "edges", "column"])
    lxn = rng.choice(range(1500, 9000, 100))
    inp = dict(
        lxn=lxn, lyn=lxn + rng.choice([0, 0, 200, 600, 1000, 2500, 5000]), bs=rng.choice([115, 230, 300, 450, 700]),
        w_LL=rng.choice([0, 1.5, 3.0, 5.0, 10.0]), w_FF=rng.choice([0, 1.0, 2.0]),
        exposure=rng.choice(list(EXPOSURE_RULES)), fck=rng.choice([20, 25, 30, 35, 40]),
        fy=rng.choice([250, 415, 500]), phi=rng.choice([8, 10, 12, 16]), phi_dist=rng.choice([8, 10]),
        n_spans=rng.choice([1, 2, 3, 4]), span_diff_pct=rng.choice([0, 10, 20]), corner_restrained=rng.random() < 0.7,
    )
    if kind == "wall2":
        inp.update(support_type=SUPPORT_WALL, boundary_type=rng.choice(list(PANEL_BOUNDARIES)))
    elif kind == "wall1":
        inp.update(support_type=SUPPORT_WALL, boundary_type=rng.choice(["Simply Supported", "Cantilever"]))
    elif kind == "edges":
        inp.update(support_type=SUPPORT_TWO_EDGES, boundary_type=rng.choice(list(BOUNDARY_ONE_WAY)))
        if inp["boundary_type"] == "Continuous":
            inp["n_spans"] = max(inp["n_spans"], 2)
    else:
        inp.update(support_type=SUPPORT_COLUMN, c1=rng.choice([300, 400, 600]), c2=rng.choice([300, 400, 600]),
                   n_spans_y=rng.choice([2, 3, 4]), panel_position_x=rng.choice(list(FLAT_PANEL_POSITIONS)),
                   panel_position_y=rng.choice(list(FLAT_PANEL_POSITIONS)), lxn=rng.choice(range(4000, 9000, 100)))
        inp["lyn"] = inp["lxn"] + rng.choice([0, 500, 1500])
        if rng.random() < 0.4:
            inp.update(drop_projection=rng.choice([50, 100, 150]), xd=rng.choice([1000, 1500]))
    return inp


def _all_spacings(res):
    out = [(k, res[k]) for k in ("reinf_short", "reinf_short_top", "reinf_long", "reinf_long_top", "reinf_dist") if res.get(k)]
    if res["module"] == "B":
        out += [("edge", g) for g in res["edge_strips"].values()]
        out += [("disc", v) for v in (res["discontinuous_edge_top"] or {}).values() if v]
        out += [("torsion", v) for v in ((res["torsion_mesh"] or {}).get("details") or {}).values() if v]
    if res["module"] == "C":
        for ax in "xy":
            for strip in ("column_strip", "middle_strip"):
                out += [(f"{ax}{strip}{k}", f) for k, f in res["reinf_strips"][ax][strip].items() if isinstance(f, dict)]
    return out


@cat("Random sweep")
def test_random_inputs_never_crash_and_every_pass_obeys_the_rulebook():
    rng = random.Random(456)
    n_pass = 0
    for _ in range(2500):
        inp = _random_input(rng)
        res = run_slab_design(inp)
        assert res["status"] in ("PASS", "FAIL", "INFO", "ERROR"), inp
        if res["status"] != "PASS":
            continue
        n_pass += 1
        D = res["D"]
        assert D <= MAX_D and D % 5 == 0 and res["phi"] <= D / 8 + 1e-9, inp
        for name, f in _all_spacings(res):
            assert f["spacing"] >= MIN_BAR_SPACING and f["spacing"] % 25 == 0 and f["phi"] <= D / 8 + 1e-9, (name, inp)
        a = res["audit"]
        assert a["ld_prov"] <= MAX_UTIL * a["ld_max"] + 1e-6, inp                     # U_defl <= 0.90
        assert res["verdict"] == "PASS", inp
        if res["module"] in ("A", "B"):
            allow = min(a["k_tau_c"], a["tau_max_limit"])
            assert a["tau_v"] <= MAX_UTIL * allow + 2e-3, inp                          # U_shear <= 0.90
            for k in ("reinf_short", "reinf_short_top", "reinf_long", "reinf_long_top"):
                f = res.get(k)
                if f:
                    assert f["R"] <= MAX_UTIL * f["R_lim"] + 2e-3, (k, inp)                       # U_flex <= 0.90
                    assert f["Ast_prov"] + 1e-6 >= max(f["Ast_reqd"] / MAX_UTIL, f["Ast_min"]), (k, inp)   # U_steel
        else:
            assert a["D_provided"] >= a["D_req_C1"] - 1e-6 and a["punching_ratio"] <= 1.5 * MAX_UTIL + 1e-6, inp
    assert n_pass > 500


# ===========================================================================
# 8. Pillai & Menon (2nd Ed.) printed benchmarks
# ===========================================================================
def known_gap(reason):
    """Mark a benchmark the engine does not reproduce (strict xfail; see module docstring)."""
    def deco(fn):
        fn._gap = reason
        return pytest.mark.xfail(reason=reason, strict=True, raises=AssertionError)(fn)
    return deco


def close(got, printed, rel, what=""):
    assert got == pytest.approx(printed, rel=rel), f"{what}: engine {got} vs printed {printed} (tol {rel:.1%})"


PM52 = dict(support_type=SUPPORT_TWO_EDGES, boundary_type="Simply Supported", corner_restrained=False, n_spans=1,
            span_diff_pct=0.0, lxn=4000, lyn=12000, bs=230, w_LL=4.0, w_FF=1.0, exposure="Moderate",
            fck=25, fy=415, phi=10, phi_dist=8)
PM53 = {**PM52, "boundary_type": "Continuous", "n_spans": 4, "lxn": 3400, "bs": 300, "w_FF": 1.5, "phi": 8}
# Cover (decision of the project owner): the engine keeps the IS 456 Table 16 footnote allowance of 15 mm for
# MILD exposure with bars < 12 mm.  Pillai & Menon conservatively adopt 20 mm in Example 11.2, so the benchmark
# below reproduces the book with ``cover_override=20``; the default-cover run is tested separately.
PM112 = dict(support_type=SUPPORT_WALL, boundary_type=[k for k in PANEL_BOUNDARIES if k.startswith("Type 9")][0],
             corner_restrained=True, n_spans=1, span_diff_pct=0.0, lxn=4000, lyn=5000, bs=230, w_LL=3.0,
             w_FF=1.0, exposure="Mild", fck=20, fy=415, phi=8, phi_dist=8)
PM117 = dict(support_type=SUPPORT_COLUMN, boundary_type="Flat Slab", lxn=6300, lyn=7500, c1=500, c2=500, H=3500,
             n_spans=3, n_spans_y=3, w_LL=2.5, w_FF=2.7, fck=20, fy=415, phi=12, phi_dist=8, exposure="Mild",
             drop_projection=100, xd=1250)


@cat("Textbook benchmarks")
def test_pm_ex52_one_way_simply_supported():
    """Ex. 5.2 at the book's D = 200 mm."""
    r = run_slab_design({**PM52, "D_min": 200})
    assert r["status"] == "PASS"
    assert (r["D"], r["dx"]) == (200, 165.0)
    close(r["wu"], 15.0, 1e-3, "wu")
    close(r["moments"]["Mu_pos"], 32.4, 0.005, "Mu (book rounds lx to 4.16 m, engine uses 4.165 m)")
    a = r["audit"]
    close(a["ld_prov"], 25.2, 0.005, "(l/d) provided")
    # Printed (l/d)max = 28.0 (fs from the book's bars).  With the 10 % site reserve the engine provides
    # more steel (lower fs, higher kt), so its (l/d)max is higher; the limit is U_defl = ld_prov/ld_max <= 0.90.
    assert 28.0 <= a["ld_max"] <= 1.3 * 28.0 and a["ld_prov"] <= 0.90 * a["ld_max"]
    f = r["reinf_short"]
    # Printed Ast,reqd = 599 mm2/m; the IS 456 Annex G formula applied to the printed Mu and d gives
    # about 580, so a 4 % window is used.  Spacing is rounded to 5 mm here and to 25 mm in the book.
    close(f["Ast_reqd"], 599.0, 0.04, "Ast,reqd")
    assert f["phi"] == 10 and f["Ast_prov"] >= f["Ast_reqd"] / 0.90 and f["spacing"] == 100   # 25 mm multiple
    dist = r["reinf_dist"]
    assert dist["phi"] == 8 and dist["Ast_prov"] >= 240.0 and dist["spacing"] == 200


@cat("Textbook benchmarks")
def test_pm_ex52_engine_default_depth_is_thinner_but_valid():
    """Without D_min the rulebook trial depth (lxn/25 = 160 mm) gives D = 195 mm, 5 mm thinner than the book."""
    r = run_slab_design(PM52)
    assert r["status"] == "PASS" and r["D"] == 195
    assert r["audit"]["deflection_ok"] and r["audit"]["shear_ok"]


@cat("Textbook benchmarks")
def test_pm_ex53_one_way_continuous():
    """Ex. 5.3 at the book's D = 160 mm."""
    r = run_slab_design({**PM53, "D_min": 160})
    assert r["status"] == "PASS"
    assert (r["D"], r["dx"]) == (160, 126.0)
    close(r["wu"], 14.25, 1e-3, "wu")
    m, a = r["moments"], r["audit"]
    close(m["end_span_pos"], 15.44, 0.003, "end-span +Mu")
    close(r["reinf_short"]["Ast_reqd"], 360.0, 0.02, "Ast,reqd end span")
    close(a["ld_prov"], 27.5, 0.005, "(l/d) provided")
    # First interior support on the average span (3.431 m), interior span on the clear span (3.400 m).
    close(m["first_interior_support_neg"], 17.6, 0.005, "first interior support -Mu")
    close(m["interior_span_pos"], 11.74, 0.002, "interior-span +Mu")
    close(r["reinf_short_top"]["Ast_reqd"], 413.0, 0.02, "Ast,reqd first interior support")
    assert r["reinf_short_top"]["Ast_prov"] >= r["reinf_short_top"]["Ast_reqd"]
    # Printed (l/d)max = 40.4; the engine reads kt from fs = 0.58 fy Ast,reqd/Ast,prov of its own bars -> lower.
    assert 0.8 * 40.4 <= a["ld_max"] <= 40.4 and a["ld_prov"] <= a["ld_max"]


@cat("Textbook benchmarks")
def test_pm_ex53_engine_default_depth_is_thinner_but_valid():
    r = run_slab_design(PM53)
    assert r["status"] == "PASS" and r["D"] == 145
    assert r["audit"]["deflection_ok"] and r["audit"]["shear_ok"]


@cat("Textbook benchmarks")
def test_pm_ex112_two_way_type9():
    """Ex. 11.2 at the book's D = 160 mm and 20 mm cover (rulebook Step 1 would use 15 mm)."""
    r = run_slab_design({**PM112, "D_min": 160, "cover_override": 20})
    assert r["status"] == "PASS"
    assert (r["D"], r["dx"], r["dy"]) == (160, 136.0, 128.0)
    # Printed wu = 12.20; 1.5 (25 x 0.16 + 1.0) + 1.5 x 3.0 = 12.00 for D = 160 mm.
    close(r["wu"], 12.20, 0.02, "wu")
    m = r["moments"]
    close(m["Mux_pos"], 15.61, 0.02, "Mux")
    close(m["Muy_pos"], 11.69, 0.02, "Muy")
    close(r["reinf_short"]["Ast_reqd"], 334.0, 0.025, "Ast,x")
    close(r["reinf_long"]["Ast_reqd"], 264.0, 0.025, "Ast,y")
    assert (r["reinf_short"]["phi"], r["reinf_short"]["spacing"]) == (8, 125)
    assert (r["reinf_long"]["phi"], r["reinf_long"]["spacing"]) == (8, 150)
    t = r["torsion_mesh"]
    assert t["mesh_zone_size_mm"] == 830 and t["details"]["discontinuous"]["spacing"] == 150
    assert t["corner_counts"]["discontinuous"] == 4
    a = r["audit"]
    close(a["ld_prov"], 30.4, 0.005, "(l/d) provided")
    assert a["ld_prov"] <= 31.0 <= a["ld_max"] * 1.04      # printed (l/d)max = 31.0; engine kt differs slightly
    assert a["ld_prov"] <= 0.90 * a["ld_max"]


@cat("Textbook benchmarks")
def test_pm_ex112_engine_default_uses_15mm_cover():
    r = run_slab_design(PM112)
    assert r["status"] == "PASS" and r["cover"] == 15 and r["D"] <= 160


@cat("Textbook benchmarks")
def test_pm_ex117_flat_slab_punching_strength_and_status():
    """Ex. 11.7: tau_c2 = 0.25 sqrt(fck) = 1.118 MPa is reproduced; the engine designs a valid (deeper) slab."""
    r = run_slab_design(PM117)
    assert r["status"] == "PASS"
    close(r["punching"]["column"]["tau_c2"], 1.118, 1e-3, "tau_c2")
    a = r["audit"]
    assert a["D_provided"] >= a["D_req_C1"] and a["punching_ratio"] <= 1.5


@cat("Textbook benchmarks")
@known_gap("With a 100 mm drop projection the rulebook C1 thickness rule needs D >= 225 mm for ln = 7.5 m, and the l/d check "
           "(kc = 1.0) pushes the design to about 265 mm; the book adopts D = 200 mm.")
def test_pm_ex117_book_thickness_200():
    r = run_slab_design(PM117)
    assert r["status"] == "PASS" and r["D"] == 200


@cat("Textbook benchmarks")
@known_gap("Printed Vu2 = 914 kN / tau_v2 = 1.243 MPa use the book's own critical section and drop-panel load; "
           "the engine's D, d and bo differ, so the values are not comparable.")
def test_pm_ex117_book_punching_values():
    p = run_slab_design(PM117)["punching"]["column"]
    close(p["Vu2"], 914.0, 0.01, "Vu2")
    close(p["tau_v2"], 1.243, 0.01, "tau_v2")



# ===========================================================================
# 9. Dashboard layer (report.py and app.py)
# ===========================================================================
@cat("Dashboard")
def test_report_builders_handle_every_result_status():
    import report as R
    rng = random.Random(99)
    seen = set()
    for _ in range(600):
        inp = _random_input(rng)
        res = run_slab_design(inp)
        seen.add(res["status"])
        doc = R.build_report(res, inp)
        md, html = R.to_markdown(doc, "T", "s"), R.to_html(doc, "T", "s")
        assert "| nan |" not in md, inp
        assert html.startswith("<!doctype html>") and md.startswith("# T")
        if res["status"] == "PASS":
            R.build_summary(res, inp)
            ut = R.utilisation(res)
            assert ut and all(u["status"] == R.STATUS_OK for u in ut if u["ratio"] <= 0.90 + 1e-9)
            assert all(u["status"] != R.STATUS_FAIL for u in ut if u["ratio"] <= 1.0 + 1e-9 and "Punching" not in u["check"])
            assert not R.reinforcement_table(res).empty
    assert {"PASS", "FAIL", "INFO"} <= seen


@cat("Dashboard")
def test_streamlit_app_renders_one_consolidated_report():
    import os
    from streamlit.testing.v1 import AppTest
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    at = AppTest.from_file(path, default_timeout=60)
    at.run()
    assert not at.exception and len(at.success) == 1 and not at.error
    assert len(at.tabs) == 0 and len(at.get("download_button")) == 3         # one page flow, no tabs
    assert [h.value for h in at.header][:3] == ["1. Design summary", "2. Safety audit", "3. Step-by-step calculations"]
    assert not any("textbook" in str(getattr(w, "label", "")).lower() for w in at.selectbox)   # presets removed
    for support, key, option in ((SUPPORT_TWO_EDGES, "k_bound_two", "Continuous"),
                                 (SUPPORT_TWO_EDGES, "k_bound_two", "Cantilever"),
                                 (SUPPORT_COLUMN, None, None), (SUPPORT_FLEX_BEAM, None, None)):
        at.session_state["k_support"] = support
        if key:
            at.session_state[key] = option
        at.run()
        assert not at.exception, (support, option)


# ===========================================================================
# 10. Fixed-depth (site-restricted) design and audit
# ===========================================================================
def _fixed(inp, D):
    return run_slab_design({**inp, "D_fixed": D})


@cat("Fixed depth")
def test_fixed_depth_off_leaves_auto_design_untouched():
    """D_fixed = 0 / None / absent: same numbers as before and no fixed-depth keys in the result."""
    import slab_engine as eng
    for inp in (PM52, PM53, PM112, BASE_FLAT):
        ref = run_slab_design(inp)
        for off in ({"D_fixed": 0}, {"D_fixed": None}, {"D_fixed": ""}):
            res = run_slab_design({**inp, **off})
            assert res == ref and "fixed_depth" not in res and "mode" not in res
    assert run_slab_design(PM52)["D"] == 195 and eng._DIAG.get() is None      # diagnostic switch is never left on


@cat("Fixed depth")
def test_fixed_depth_reproduces_auto_design_at_the_auto_depth():
    """At the depth the auto-design finds, the fixed-depth solver returns the same schedule (random sweep)."""
    rng = random.Random(5150)
    compared = 0
    for _ in range(400):
        inp = _random_input(rng)
        inp.pop("D_min", None)
        auto = run_slab_design(inp)
        if auto["status"] != "PASS" or auto["D"] < 80:
            continue
        fx = _fixed(inp, auto["D"])
        assert fx["status"] == "PASS" and fx["fixed_depth"]["all_passed"], inp
        if fx["phi"] == auto["phi"]:            # (auto may carry a larger bar up from a thinner trial depth)
            for key in ("D", "dx", "dy", "wu", "moments", "reinf_short", "reinf_long", "reinf_short_top",
                        "reinf_strips", "punching", "audit"):
                assert fx.get(key) == auto.get(key), (key, inp)
            compared += 1
    assert compared > 100


@cat("Fixed depth")
def test_fixed_depth_tightens_spacing_to_pass_deflection_hand_check():
    """Ex. 5.2 slab at D = 170 mm: the auto-design needs 195 mm, but spacing 10 mm @ 75 mm c/c lifts kt enough."""
    r = _fixed(PM52, 170)
    assert r["status"] == "PASS" and r["D"] == 170 and r["fixed_depth"]["all_passed"]
    f = r["reinf_short"]
    assert f["phi"] == 10 and f["spacing"] < f["tightened_from"] and f["spacing"] >= MIN_BAR_SPACING
    # independent recomputation
    d = 170 - 30 - 5
    lx = (4000 + d) / 1000
    wu = 1.5 * (25 * 0.170 + 1.0) + 1.5 * 4.0
    _, ast_req, _, s0 = ref_flexure(wu * lx ** 2 / 8, d, 170, 25, 415, 10)
    assert f["tightened_from"] == s0 and f["Ast_reqd"] == pytest.approx(ast_req, abs=0.01)
    Ast_prov = 1000 * math.pi * 100 / 4 / f["spacing"]
    kt, _ = get_kt(100 * Ast_prov / (1000 * d), 0.58 * 415 * ast_req / Ast_prov)
    assert r["audit"]["ld_prov"] == pytest.approx(lx * 1000 / d, abs=0.01)
    assert r["audit"]["ld_max"] == pytest.approx(20 * kt, abs=0.02) and r["audit"]["ld_prov"] <= r["audit"]["ld_max"]
    # one 5 mm step wider would NOT have passed (the solver stops at the first passing spacing)
    wider = 1000 * math.pi * 100 / 4 / (f["spacing"] + 5)
    kt_w, _ = get_kt(100 * wider / (1000 * d), 0.58 * 415 * ast_req / wider)
    assert lx * 1000 / d > 20 * kt_w
    assert any("tightened" in w for w in r["warnings"])


@cat("Fixed depth")
def test_fixed_depth_failure_reports_every_check_and_suggestions():
    r = _fixed(PM52, 150)                                   # too thin for deflection even at 75 mm spacing
    assert r["status"] == "FAIL" and r["mode"] == "fixed"
    fd = r["fixed_depth"]
    names = [k["name"] for k in fd["checks"]]
    assert len(names) == len(set(names)) >= 6               # no early exit: every check is listed
    kinds = {k["kind"]: k for k in fd["checks"]}
    assert not kinds["deflection"]["ok"] and kinds["flexure"]["ok"] and kinds["shear"]["ok"]
    assert kinds["deflection"]["actual"] > kinds["deflection"]["allowable"]
    assert r["reinf_short"]["spacing"] == MIN_BAR_SPACING and r["reinf_short"]["Ast_prov"] >= r["reinf_short"]["Ast_reqd"]
    assert fd["auto_design_depth_mm"] == 195 and fd["failed"] == [kinds["deflection"]["name"]]
    text = " ".join(fd["suggestions"])
    assert "Deflection control" in text and "concrete grade" in text and "compression reinforcement" in text
    assert "Fe 415" not in text                             # only suggested when fy = 500
    assert "Fe 415" in " ".join(_fixed({**PM52, "fy": 500}, 150)["fixed_depth"]["suggestions"])


@cat("Fixed depth")
def test_fixed_depth_flexure_congestion_and_flat_slab_failures():
    # over-reinforced section: R > R_lim is reported, not hidden
    r = _fixed({**BASE_ONE_WAY, "lxn": 4500, "w_LL": 6.0, "fy": 250, "phi": 8}, 120)
    kinds = {k["kind"]: k for k in r["fixed_depth"]["checks"]}
    assert r["status"] == "FAIL" and not kinds["flexure"]["ok"] and kinds["flexure"]["actual"] > kinds["flexure"]["allowable"]
    assert kinds["flexure"]["util"] > 1.0 and kinds["flexure"]["level"] == "fail"
    assert "Flexure (R > R_lim)" in " ".join(r["fixed_depth"]["suggestions"])
    # congestion: a thin, heavily loaded slab cannot get a valid spacing with any bar <= D/8
    r = _fixed({**BASE_ONE_WAY, "lxn": 4500, "w_LL": 6.0, "fy": 250, "phi": 8}, 120)
    kinds = {k["kind"]: k for k in r["fixed_depth"]["checks"]}
    assert not kinds["spacing"]["ok"] and kinds["spacing"]["actual"] < MIN_BAR_SPACING
    assert "Bar congestion" in " ".join(r["fixed_depth"]["suggestions"])
    # flat plate: thickness, flexure, deflection and punching all reported together
    r = _fixed(BASE_FLAT, 150)
    kinds = {k["kind"]: k for k in r["fixed_depth"]["checks"]}
    assert r["status"] == "FAIL" and not kinds["thickness"]["ok"] and not kinds["punching"]["ok"]
    assert kinds["punching"]["util"] > 1.5 and kinds["punching"]["level"] == "fail"
    assert kinds["punching"]["util"] == pytest.approx(r["punching"]["column"]["tau_v2"] / r["punching"]["column"]["tau_c2"], abs=2e-3)
    assert "drop panels or column capitals" in " ".join(r["fixed_depth"]["suggestions"])
    assert _fixed(BASE_FLAT, 300)["status"] == "PASS"


@cat("Fixed depth")
def test_fixed_depth_bar_selection_and_input_validation():
    # a LOCKED bar larger than D/8 is never replaced: the check FAILS (Cl. 26.5.2.2)
    r = _fixed({**PM52, "phi": 16}, 100)
    kinds = {k["kind"]: k for k in r["fixed_depth"]["checks"]}
    assert r["status"] == "FAIL" and r["phi"] == 16 and not kinds["bar_size"]["ok"]
    assert "Cl. 26.5.2.2" in " ".join(r["fixed_depth"]["suggestions"])
    # Auto bars: sizes from 10 mm upwards (phi <= D/8) are all tried and the cheapest valid set is reported
    r = _fixed({**PM52, "phi": 0, "phi_dist": 0}, 100)
    assert r["fixed_depth"]["phi_tried"][0] == 10 and r["phi"] <= 100 / 8
    assert _fixed({**PM52, "phi": 0, "phi_dist": 0}, 200)["fixed_depth"]["phi_tried"] == [10, 12, 16]
    assert _fixed(PM52, 200)["fixed_depth"]["phi_tried"] == [10]                    # locked: only the given bar
    for bad in (83, 79, 605, -5, 70.5, "abc"):
        res = _fixed(PM52, bad)
        assert res["status"] == "ERROR" and "D_fixed" in res["message"], bad
    assert any("ignored" in w for w in run_slab_design({**PM52, "D_fixed": 200, "D_min": 250})["warnings"])


@cat("Fixed depth")
def test_fixed_depth_random_sweep_invariants():
    import slab_engine as eng
    rng = random.Random(8128)
    seen = set()
    for _ in range(1200):
        inp = _random_input(rng)
        inp["D_fixed"] = rng.choice(range(80, 605, 5))
        res = run_slab_design(inp)
        seen.add(res["status"])
        assert res["status"] in ("PASS", "FAIL", "INFO", "ERROR"), inp
        if "fixed_depth" in res:
            fd = res["fixed_depth"]
            if "D" in res:
                assert res["D"] == inp["D_fixed"]
            if res["status"] == "PASS":
                assert all(k["ok"] for k in fd["checks"]) and not fd["failed"]
                a = res["audit"]
                assert a["ld_prov"] <= a["ld_max"] + 1e-9
                if res["module"] in ("A", "B"):
                    assert a["tau_v"] <= a["k_tau_c"] + 1e-9 and a["tau_v"] <= a["tau_max_limit"] + 1e-9
                lows = [k for k in fd["checks"] if k["level"] == "low_margin"]
                assert res["verdict"] == (VERDICT_LOW_MARGIN if lows else "PASS"), inp
                assert bool(fd["low_margin"]) == bool(lows)
                for k in fd["checks"]:
                    if k["util"] is not None and k["level"] == "pass" and k["kind"] != "punching":
                        assert k["util"] <= MAX_UTIL + 1e-9
                    if k["level"] == "low_margin":
                        assert MAX_UTIL < k["util"] <= 1.0 + 1e-9
            else:
                assert fd["failed"] and fd["suggestions"] and "does not satisfy" in res["message"]
            import json
            assert '"flags"' not in json.dumps(res, default=str)          # internal markers never leak out
    assert {"PASS", "FAIL"} <= seen and eng._DIAG.get() is None


@cat("Dashboard")
def test_dashboard_fixed_depth_input_report_and_app():
    """The D_fixed input is wired through; PASS and FAIL fixed-depth results render and appear in the report."""
    import os
    import report as R
    from streamlit.testing.v1 import AppTest
    rng = random.Random(77)
    full = 0
    for _ in range(300):
        inp = _random_input(rng)
        inp["D_fixed"] = rng.choice(range(80, 605, 5))
        res = run_slab_design(inp)
        doc = R.build_report(res, inp)
        md, html = R.to_markdown(doc, "T", "s"), R.to_html(doc, "T", "s")
        assert "| nan |" not in md and html.startswith("<!doctype html>")
        if R.is_fixed_full(res):
            full += 1
            assert "Fixed-depth audit" in md and R.utilisation(res) and not R.fixed_depth_table(res).empty
            assert R.build_summary(res, inp)[0][0] == "Fixed depth D"
    assert full > 100
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    at = AppTest.from_file(path, default_timeout=60)
    at.session_state["k_support"] = SUPPORT_TWO_EDGES
    at.session_state["k_bound_two"] = "Simply Supported"
    at.session_state["k_lxn"], at.session_state["k_wLL"], at.session_state["k_Dfixed"] = 4000, 4.0, 200
    at.run()
    assert not at.exception and len(at.success) == 2 and not at.error                    # banner + fixed-depth audit
    at.session_state["k_Dfixed"] = 150
    at.run()
    assert not at.exception and len(at.error) == 2 and len(at.get("download_button")) == 3
    assert "Fixed-depth audit failed" in at.error[0].value
    at.session_state["k_Dfixed"] = 0                                                      # back to the auto-design flow
    at.run()
    assert not at.exception and len(at.success) == 1 and not at.error
    assert [h.value for h in at.header][:3] == ["1. Design summary", "2. Safety audit", "3. Step-by-step calculations"]


# ---------------------------------------------------------------------------
# Stand-alone accuracy audit
# ---------------------------------------------------------------------------
def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    rows, failed, gaps = {}, [], []
    for name, fn in tests:
        c = CATEGORY.get(name, "Other")
        gap = getattr(fn, "_gap", None)
        if gap:
            try:
                fn()
                ok, msg = False, "unexpected pass: the documented gap no longer exists - update the test"
                failed.append((name, msg))
            except AssertionError:
                ok, msg = True, ""
                gaps.append((name, gap))
            rows.setdefault("Known gaps (xfail)" if ok else c, []).append(ok)
            print(f"  [{'GAP ' if ok else 'FAIL'}] {c:22} {name}" + ("" if ok else f"\n         {msg}"))
            continue
        try:
            fn()
            ok = True
            msg = ""
        except Exception as exc:                                     # noqa: BLE001 - audit must keep going
            ok = False
            msg = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
            failed.append((name, msg))
        rows.setdefault(c, []).append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {c:22} {name}" + ("" if ok else f"\n         {msg}"))
    print("\nACCURACY AUDIT")
    print("-" * 46)
    total = good = 0
    for c, v in rows.items():
        if c.startswith("Known gaps"):
            print(f"  {c:24} {len(v):>2} documented, not counted")
            continue
        print(f"  {c:24} {sum(v):>2}/{len(v):<2}")
        total += len(v)
        good += sum(v)
    print("-" * 46)
    print(f"  TOTAL {good}/{total}  ({100.0 * good / total:.1f} %)  (+ {len(gaps)} documented gaps)")
    for n, why in gaps:
        print(f"  GAP {n}: {why}")
    return 0 if not failed else 1


# ===========================================================================
# 9. Site-reserve rule (MAX_UTIL = 0.90), locking and Auto selection
# ===========================================================================
AUTO = dict(fck="Auto", fy="Auto", phi=0, phi_bot=0, phi_top=0, phi_dist=0, s_fixed=0)


@cat("Site reserve")
def test_every_auto_pass_has_all_utilisations_at_or_below_0_90():
    rng = random.Random(2026)
    n = 0
    for _ in range(1500):
        inp = {**_random_input(rng), **AUTO}
        res = run_slab_design(inp)
        if res["status"] != "PASS":
            continue
        n += 1
        D = res["D"]
        assert res["verdict"] == "PASS", inp
        assert all(v <= MAX_UTIL + 2e-3 for k, v in res["utilisation"].items() if k != "punching"), inp
        assert res["fck_used"] >= EXPOSURE_RULES[inp["exposure"]]["min_fck"] and res["fy_used"] == 415, inp
        assert res["phi_bot"] <= D / 8 + 1e-9 and (res["phi_top"] or 0) <= D / 8 + 1e-9, inp
        for name, f in _all_spacings(res):
            assert f["spacing"] % 25 == 0 and f["spacing"] >= MIN_BAR_SPACING, (name, inp)
        if res["module"] == "C":
            pc = res["punching"]["column"]
            assert pc["util"] <= 1.5 * MAX_UTIL + 1e-9 and not pc["low_margin"], inp
    assert n > 400


@cat("Site reserve")
def test_ten_percent_reserve_in_steel_and_floor_to_25mm():
    r = one_way(lxn=4000, lyn=9000, **AUTO)
    f = r["reinf_short"]
    assert r["status"] == "PASS" and f["Ast_prov"] >= f["Ast_reqd"] / 0.90 - 1e-6
    assert f["spacing"] % 25 == 0 and r["reinf_dist"]["spacing"] % 25 == 0
    assert r["utilisation"]["steel"] <= 0.90 and r["utilisation"]["flexure"] <= 0.90


@cat("Site reserve")
def test_auto_mode_raises_depth_for_the_reserve_where_old_design_was_at_the_limit():
    # a heavily loaded span: the old rule set (U <= 1.00) accepted a thinner slab than the 0.90 rule
    thin = one_way(lxn=5500, lyn=9000, w_LL=5.0, **AUTO)
    assert thin["status"] == "PASS" and thin["D"] >= 190
    assert thin["audit"]["ld_prov"] <= 0.90 * thin["audit"]["ld_max"]


@cat("Locking")
def test_locked_inputs_are_never_changed():
    r = one_way(lxn=4000, lyn=9000, fck=30, fy=500, phi_bot=12, phi_top=12, phi_dist=10)
    assert r["status"] == "PASS" and r["fck_used"] == 30 and r["fy_used"] == 500
    assert (r["phi_bot"], r["phi_dist"]) == (12, 10) and r["reinf_short"]["phi"] == 12 and r["reinf_dist"]["phi"] == 10
    assert r["locks"]["fck"] == 30 and r["locks"]["phi_bot"] == 12
    # independent bottom / top bars in a continuous slab
    r = one_way(boundary_type="Continuous", n_spans=4, lxn=4000, phi=0, phi_bot=10, phi_top=12, phi_dist=0)
    assert r["status"] == "PASS" and (r["phi_bot"], r["phi_top"]) == (10, 12)
    assert r["reinf_short"]["phi"] == 10 and r["reinf_short_top"]["phi"] == 12
    # a fixed depth is a lock too
    assert one_way(lxn=4000, lyn=9000, D_fixed=250, **AUTO)["D"] == 250


@cat("Locking")
def test_locked_spacing_is_audited_not_changed():
    auto = one_way(lxn=4000, lyn=9000, **AUTO)
    r = one_way(lxn=4000, lyn=9000, **{**AUTO, "s_fixed": 100})
    assert r["status"] == "PASS" and r["reinf_short"]["spacing"] == 100 and r["reinf_short"]["s_locked"]
    assert r["reinf_short"]["Ast_prov"] >= r["reinf_short"]["Ast_reqd"] / 0.90 - 1e-6
    # an over-wide locked spacing cannot meet U_steel <= 0.90 / s <= min(3d, 300): the depth is raised, or FAIL
    wide = one_way(lxn=4000, lyn=9000, **{**AUTO, "s_fixed": 300})
    assert wide["status"] == "FAIL" or wide["D"] > auto["D"]
    # fixed depth + locked spacing: the audit reports it
    fx = one_way(lxn=4000, lyn=9000, D_fixed=200, **{**AUTO, "s_fixed": 300})
    kinds = {k["kind"]: k for k in fx["fixed_depth"]["checks"]}
    assert fx["reinf_short"]["spacing"] == 300 and "spacing_cap" in kinds and kinds["steel"]["util"] is not None
    assert one_way(s_fixed=60)["status"] == "ERROR" and one_way(s_fixed=310)["status"] == "ERROR"
    assert one_way(s_fixed=102)["status"] == "ERROR"


@cat("Locking")
def test_per_group_spacing_inputs_one_way():
    base = dict(lxn=4000, lyn=9000, boundary_type="Continuous", n_spans=3, **AUTO)
    r = one_way(**{**base, "s_bot_short": 125, "s_top_short": 150, "s_dist": 200})
    assert r["status"] == "PASS"
    assert (r["reinf_short"]["spacing"], r["reinf_short"]["s_locked"]) == (125, True)
    assert (r["reinf_short_top"]["spacing"], r["reinf_short_top"]["s_locked"]) == (150, True)
    assert r["reinf_dist"]["spacing"] == 200 and r["reinf_dist"]["s_locked"]
    assert r["reinf_dist"]["Ast_prov"] >= r["reinf_dist"]["Ast_reqd"] - 1e-6
    assert r["reinf_short"]["Ast_prov"] >= r["reinf_short"]["Ast_reqd"] / 0.90 - 1e-6
    assert r["locks"]["s_dist"] == 200 and r["locks"]["s_bot_long"] == "Auto"
    # only the bottom group locked: the top group stays automatic (multiple of 25)
    r2 = one_way(**{**base, "s_bot_short": 100})
    assert r2["reinf_short"]["spacing"] == 100 and not r2["reinf_short_top"].get("s_locked")
    assert r2["reinf_short_top"]["spacing"] % 25 == 0
    # the general s_fixed still locks every flexural group, an own input overrides it
    r3 = one_way(**{**base, "s_fixed": 100, "s_top_short": 125})
    assert r3["reinf_short"]["spacing"] == 100 and r3["reinf_short_top"]["spacing"] == 125
    # a locked distribution spacing larger than the area allows gets a bigger bar (never a wider spacing)
    r4 = one_way(**{**base, "s_dist": 300})
    assert r4["status"] == "PASS" and r4["reinf_dist"]["spacing"] == 300
    assert r4["reinf_dist"]["Ast_prov"] >= r4["reinf_dist"]["Ast_reqd"] - 1e-6
    # fixed depth: audit reports the locked distribution spacing
    fx = one_way(lxn=4000, lyn=9000, D_fixed=200, **{**AUTO, "s_dist": 300})
    assert fx["reinf_dist"]["spacing"] == 300
    assert "spacing_cap" in {k["kind"] for k in fx["fixed_depth"]["checks"]}
    for key in ("s_bot_short", "s_bot_long", "s_top_short", "s_top_long", "s_dist"):
        for bad in (60, 310, 102, -5, "x"):
            assert one_way(**{key: bad})["status"] == "ERROR", (key, bad)
        assert one_way(**{key: 0})["status"] == "PASS" and one_way(**{key: ""})["status"] == "PASS"
        assert one_way(**{key: "Auto"})["status"] == "PASS"


@cat("Locking")
def test_per_group_spacing_inputs_two_way():
    r = two_way(**{**AUTO, "s_bot_short": 125, "s_bot_long": 150, "s_top_short": 100, "s_top_long": 125})
    assert r["status"] == "PASS"
    assert r["reinf_short"]["spacing"] == 125 and r["reinf_long"]["spacing"] == 150
    for k in ("reinf_short", "reinf_long"):
        f = r[k]
        assert f["s_locked"] and f["Ast_prov"] >= f["Ast_reqd"] / 0.90 - 1e-6
    import report as R
    sch = R.slab_schedule(r)
    assert "@ 125 C/C" in sch["Main bottom - short span"][0] and "@ 150 C/C" in sch["Main bottom - long span"][0]
    # restrained panel with discontinuous edges: the extra-top groups follow the locked top spacings
    rr = run_slab_design(dict(BASE_ONE_WAY, support_type=SUPPORT_WALL, boundary_type=list(PANEL_BOUNDARIES)[3],
                              lxn=4000, lyn=5000, corner_restrained=True,
                              **{**AUTO, "s_top_short": 125, "s_top_long": 150}))
    assert rr["status"] == "PASS"
    d = rr["discontinuous_edge_top"]
    assert d["short_span_bars_at_long_edges"]["spacing"] == 125 and d["long_span_bars_at_short_edges"]["spacing"] == 150
    t = R.slab_schedule(rr)
    assert "@ 125 C/C" in t["Extra top - short span"][0] and "@ 150 C/C" in t["Extra top - long span"][0]
    wide = two_way(**{**AUTO, "s_bot_long": 300})
    assert wide["status"] == "FAIL" or wide["reinf_long"]["spacing"] == 300


@cat("Locking")
def test_locked_phi_above_d_over_8_fails_in_fixed_mode_never_changed():
    r = one_way(lxn=3000, phi=16, phi_dist=8, D_fixed=100)
    kinds = {k["kind"]: k for k in r["fixed_depth"]["checks"]}
    assert r["status"] == "FAIL" and r["phi"] == 16 and not kinds["bar_size"]["ok"]


@cat("Fixed depth")
def test_fixed_depth_low_margin_verdict_and_fail_thresholds():
    seen = {"PASS": 0, VERDICT_LOW_MARGIN: 0, "FAIL": 0}
    for D in range(100, 260, 5):
        r = one_way(lxn=4000, lyn=9000, D_fixed=D, **AUTO)
        v = r["verdict"]
        seen[v] += 1
        utils = [k["util"] for k in r["fixed_depth"]["checks"] if k["util"] is not None]
        if v == "PASS":
            assert r["status"] == "PASS" and max(utils) <= 0.90 + 1e-9
        elif v == VERDICT_LOW_MARGIN:
            assert r["status"] == "PASS" and 0.90 < max(utils) <= 1.0 + 1e-9
            assert any("LOW MARGIN" in w for w in r["warnings"])
        else:
            assert r["status"] == "FAIL" and max(utils) > 1.0 or r["fixed_depth"]["failed"]
            assert r["fixed_depth"]["suggestions"]
    assert seen["PASS"] and seen["FAIL"]


@cat("Fixed depth")
def test_fixed_depth_auto_grade_steps_up_only_when_needed():
    base = dict(lxn=4500, lyn=9000, w_LL=5.0, D_fixed=160, exposure="Mild", fy=415, phi=0, phi_dist=0)
    auto = run_slab_design({**BASE_ONE_WAY, **base, "fck": "Auto"})
    locked = run_slab_design({**BASE_ONE_WAY, **base, "fck": 20})
    assert locked["fck_used"] == 20                                         # locked grade is never upgraded
    assert auto["fck_used"] >= 20
    if auto["fck_used"] > 20:
        assert any("Auto concrete grade stepped" in w for w in auto["warnings"])
        # the grade below the chosen one still leaves flexure / shear above 0.90
        lower = run_slab_design({**BASE_ONE_WAY, **base, "fck": auto["fck_used"] - 5})
        assert any(k["kind"] in ("flexure", "shear") and k["level"] != "pass" for k in lower["fixed_depth"]["checks"])
    else:
        assert all(k["level"] == "pass" for k in auto["fixed_depth"]["checks"] if k["kind"] in ("flexure", "shear"))


# ===========================================================================
# 10. Report: IS 456 clause dropdowns, .txt / .pdf renderers, Auto / lock inputs in the app
# ===========================================================================
@cat("Report")
def test_clauses_attached_to_every_calculation_step_and_rendered_everywhere():
    import report as R
    from tables import IS456_CLAUSES
    cases = [
        dict(BASE_ONE_WAY, boundary_type="Continuous", n_spans=3, lxn=3500, lyn=9000, **AUTO),
        dict(BASE_ONE_WAY, boundary_type="Cantilever", lxn=1500, **AUTO),
        dict(BASE_ONE_WAY, support_type=SUPPORT_WALL, boundary_type=list(PANEL_BOUNDARIES)[3], lxn=4000, lyn=5000, **AUTO),
        dict(BASE_FLAT, **AUTO),
    ]
    for inp in cases:
        res = run_slab_design(inp)
        assert res["status"] == "PASS", inp
        doc = R.build_report(res, inp)
        keys = {k for s in doc for k in s.get("clauses", [])}
        assert {"durability_cover", "flexural_capacity", "deflection"} <= keys or res["module"] == "C"
        assert keys <= set(IS456_CLAUSES) and ("slab_shear" in keys or "flat_slab_punching" in keys)
        titles = [s["title"] for s in doc if s.get("clauses")]
        assert any("Deflection" in t for t in titles)
        md, html = R.to_markdown(doc, "T", "s"), R.to_html(doc, "T", "s")
        txt = R.to_text(doc, "T", "s")
        assert "<details><summary>" in md and "<details>" in html and "IS 456:2000 Cl. 40.2.1.1" in txt \
            or "IS 456:2000 Cl. 31.2, 31.4 & 31.6" in txt
        assert "$" not in txt and "\\frac" not in txt and "nan" not in txt.lower().split("generated")[0]


@cat("Report")
def test_pdf_report_is_a_valid_pdf_with_clauses_and_drawing():
    import report as R
    import drawing as DW
    inp = dict(BASE_ONE_WAY, boundary_type="Continuous", n_spans=3, lxn=3500, lyn=9000, **AUTO)
    res = run_slab_design(inp)
    doc = R.build_report(res, inp)
    plain = R.to_pdf(doc, "RC Slab Design - T", "status")
    with_img = R.to_pdf(doc, "RC Slab Design - T", "status", DW.detailing_image_bytes(res, inp, "png", dpi=60))
    assert plain.startswith(b"%PDF") and with_img.startswith(b"%PDF") and len(with_img) > len(plain) + 5_000
    import re as _re
    assert len(_re.findall(rb"/Type\s*/Page\b", with_img)) == len(_re.findall(rb"/Type\s*/Page\b", plain)) + 1


@cat("Report")
def test_pdf_and_txt_for_random_results_never_crash():
    import report as R
    rng = random.Random(31)
    n = 0
    for _ in range(120):
        inp = {**_random_input(rng), **AUTO}
        if rng.random() < 0.4:
            inp["D_fixed"] = rng.choice(range(100, 400, 5))
        res = run_slab_design(inp)
        doc = R.build_report(res, inp)
        assert R.to_text(doc, "T", "s") and R.to_pdf(doc, "T", "s").startswith(b"%PDF")
        n += 1
    assert n == 120


@cat("Report")
def test_utilisation_statuses_follow_the_site_reserve_rule():
    import report as R
    assert R._status(0.90) == R.STATUS_OK and R._status(0.95) == R.STATUS_LOW and R._status(1.01) == R.STATUS_FAIL
    assert R._status(1.2, True) == R.STATUS_REINF and R._status(1.45, True) == R.STATUS_LOW and R._status(1.6, True) == R.STATUS_FAIL


@cat("Dashboard")
def test_dashboard_auto_lock_inputs_clauses_downloads():
    import os
    from streamlit.testing.v1 import AppTest
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    at = AppTest.from_file(path, default_timeout=90)
    at.session_state["k_support"] = SUPPORT_TWO_EDGES
    at.session_state["k_bound_two"] = "Simply Supported"
    at.session_state["k_lxn"] = 4000
    at.run()
    assert not at.exception and not at.error and len(at.success) == 1
    labels = [b.label for b in at.get("download_button")]
    assert labels == ["Download report (PDF)", "Download report (TXT)", "Download raw results (JSON)"] or \
        [x for x in labels if "(PDF)" in x or "(TXT)" in x or "(JSON)" in x]
    assert len(at.expander) >= 4 and any("IS 456:2000 Cl." in e.label for e in at.expander)
    assert any(s.label.startswith("Concrete fck") and s.value == "Auto" for s in at.selectbox)
    # explicit grade below the exposure minimum -> locked -> FAIL banner
    at.session_state["k_exp"] = "Very Severe"
    at.session_state["k_fck"] = 20
    at.run()
    assert not at.exception and len(at.error) >= 1 and "Table 5" in at.error[0].value
    at.session_state["k_fck"] = "Auto"
    at.session_state["k_phibot"] = 12
    at.session_state["k_sbotshort"] = 100
    at.session_state["k_sdist"] = 200
    at.run()
    assert not at.exception and not at.error


# ===========================================================================
# 11. Optional utilisation ratio and the one-row site schedule
# ===========================================================================
@cat("Utilisation input")
def test_user_utilisation_ratio_governs_the_weakest_section():
    base = dict(BASE_ONE_WAY, boundary_type="Continuous", n_spans=3, lxn=3800, lyn=9000, **AUTO)
    default = run_slab_design(base)
    assert default["util_limit"] == 0.90 and default["verdict"] == "PASS"
    depths = {}
    for u in (0.60, 0.75, 0.90, 1.00):
        r = run_slab_design({**base, "util_limit": u})
        assert r["status"] == "PASS" and r["util_limit"] == u
        assert all(v <= u + 2e-3 for v in r["utilisation"].values()), (u, r["utilisation"])
        a = r["audit"]
        assert a["ld_prov"] <= u * a["ld_max"] + 1e-6 and a["tau_v"] <= u * min(a["k_tau_c"], a["tau_max_limit"]) + 2e-3
        for k in ("reinf_short", "reinf_short_top"):
            f = r[k]
            assert f["R"] <= u * f["R_lim"] + 2e-3 and f["Ast_prov"] + 1e-6 >= max(f["Ast_reqd"] / u, f["Ast_min"])
        depths[u] = r["D"]
    assert depths[1.00] <= depths[0.90] <= depths[0.75] <= depths[0.60]
    assert run_slab_design({**base, "util_limit": 0})["D"] == default["D"]               # 0 / blank = default
    assert run_slab_design({**base, "util_limit": ""})["D"] == default["D"]
    for bad in (0.3, 1.2, -1, "abc"):
        assert run_slab_design({**base, "util_limit": bad})["status"] == "ERROR"


@cat("Utilisation input")
def test_user_utilisation_ratio_in_fixed_mode_and_flat_slab():
    inp = dict(BASE_ONE_WAY, lxn=4000, lyn=9000, D_fixed=160, **AUTO)
    r1 = run_slab_design({**inp, "util_limit": 1.0})
    r2 = run_slab_design({**inp, "util_limit": 0.7})
    for r, u in ((r1, 1.0), (r2, 0.7)):
        for k in r["fixed_depth"]["checks"]:
            if k["util"] is not None and k["level"] == "pass" and k["kind"] != "punching":
                assert k["util"] <= u + 1e-9
    assert not any(k["level"] == "low_margin" for k in r1["fixed_depth"]["checks"])      # no band above 1.00
    flat = run_slab_design({**BASE_FLAT, **AUTO, "util_limit": 0.75})
    assert flat["status"] == "PASS" and flat["utilisation"]["flexure"] <= 0.75 + 2e-3 \
        and flat["punching"]["column"]["util"] <= 1.5 * 0.75 + 1e-3


@cat("Report")
def test_one_row_site_schedule_has_no_edge_or_middle_strip_split():
    import report as R
    one = run_slab_design(dict(BASE_ONE_WAY, boundary_type="Continuous", n_spans=3, lxn=3500, lyn=9000, **AUTO))
    t = R.reinforcement_table(one)
    assert len(t) == 1 and list(t.columns)[:3] == ["Sr.", "Nomenclature", "Thickness D (mm)"]
    assert t["Main bottom - short span"][0].startswith("#") and "C/C" in t["Extra top - short span"][0]
    assert t["Distribution"][0].startswith("#") and "Torsion mesh (4 layers)" not in t.columns
    two = run_slab_design(dict(BASE_ONE_WAY, support_type=SUPPORT_WALL, boundary_type=list(PANEL_BOUNDARIES)[3],
                               lxn=4000, lyn=5000, corner_restrained=True, **AUTO))
    t = R.reinforcement_table(two)
    assert len(t) == 1 and "Torsion mesh (4 layers)" in t.columns and "2-edge corners" in t["Torsion mesh (4 layers)"][0]
    assert not any("edge strip" in str(c).lower() or "middle" in str(c).lower() for c in t.columns)
    # the Nomenclature is the user's slab / project reference (default S1 only when blank)
    assert R.reinforcement_table(one, "FS-12")["Nomenclature"][0] == "FS-12"
    assert R.reinforcement_table(one, "  ")["Nomenclature"][0] == "S1"
    doc = R.build_report(one, {**dict(BASE_ONE_WAY), "slab_ref": "Roof slab RS3"})
    assert any("RS3" in str(b[1].to_string()) for sec in doc for b in sec["blocks"] if b[0] == "table")
    # a two-way slab with every edge discontinuous and corners NOT restrained has no torsion mesh
    free = run_slab_design(dict(BASE_ONE_WAY, support_type=SUPPORT_WALL, boundary_type="Simply Supported", lxn=4000,
                                lyn=5000, **AUTO))
    if free["module"] == "B":
        assert "Torsion mesh (4 layers)" not in R.reinforcement_table(free).columns


if __name__ == "__main__":
    sys.exit(main())
