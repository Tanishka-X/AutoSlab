"""
app.py -- Automated RC Slab Design Dashboard (Streamlit)
========================================================
IS 456:2000 slab design (rule set v2.0, after Pillai & Menon, Reinforced Concrete Design, 2nd Ed.)

    streamlit run app.py

Layout
------
* Sidebar : project name, then the inputs.  The inputs are dynamic: only the fields that matter for
            the chosen support system are shown.
* Main    : status banner, then one continuous design report - headline metrics, reinforcement
            schedule, safety audit, step-by-step calculations (each step with its collapsible IS 456 clause),
            the reinforcement detailing drawing, warnings and notes, and the .pdf / .txt downloads.

Inputs set to "Auto" (0) are chosen by the engine; any explicit value is LOCKED and never changed.
Every governing Demand/Capacity ratio is held at 0.90 or below (10 % site reserve).

The design is recomputed on every change (the engine takes milliseconds).  All numbers come from
``slab_engine.run_slab_design``; ``report.py`` only formats them.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

import streamlit as st

import drawing as DW
import report as R
from slab_engine import (
    FLAT_PANEL_POSITIONS, SUPPORT_COLUMN, SUPPORT_FLEX_BEAM, SUPPORT_TWO_EDGES, SUPPORT_WALL,
    BOUNDARY_ONE_WAY, run_slab_design,
)
from tables import EXPOSURE_RULES, IS456_CLAUSES, MAX_D, PANEL_BOUNDARIES, clause_label

st.set_page_config(page_title="RC Slab Design Dashboard", page_icon=":building_construction:", layout="wide")

SUPPORT_OPTIONS = [SUPPORT_WALL, SUPPORT_TWO_EDGES, SUPPORT_COLUMN, SUPPORT_FLEX_BEAM]
WALL_BOUNDARIES = list(BOUNDARY_ONE_WAY) + list(PANEL_BOUNDARIES)
TYPE9 = [k for k in PANEL_BOUNDARIES if k.startswith("Type 9")][0]
FLAT_POSITIONS = list(FLAT_PANEL_POSITIONS)

# --------------------------------------------------------------------------------------------
# Default input values (widget keys -> values)
# --------------------------------------------------------------------------------------------
DEFAULTS: Dict[str, Any] = dict(
    k_support=SUPPORT_WALL, k_bound_wall=TYPE9, k_bound_two="Simply Supported",
    k_lxn=4000, k_lyn=5000, k_bs=230, k_nsp=3, k_spdiff=0.0, k_corner=True, k_cantc=False,
    k_beamD=0, k_alphabm=0.0,
    k_c1=400, k_c2=400, k_H=3200, k_nspy=3, k_posx=FLAT_POSITIONS[0], k_posy=FLAT_POSITIONS[0],
    k_aeb=0.0, k_drop=False, k_proj=100, k_xd=1000, k_cap1=0, k_cap2=0, k_offset=0.0, k_lat=False,
    k_wLL=3.0, k_wFF=1.0, k_exp="Moderate", k_fck="Auto", k_fy="Auto", k_phibot="Auto", k_phitop="Auto",
    k_phidist="Auto", k_sfixed=0, k_sbotshort=0, k_sbotlong=0, k_stopshort=0,
    k_stoplong=0, k_sdist=0, k_util=0.0, k_Dmin=0, k_cov=0,
    k_Dfixed=0,
)

for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)
st.session_state.setdefault("k_project", "Slab S1")
# Widgets that are hidden in a run (e.g. l_yn for a cantilever) would lose their value; re-assigning
# the key keeps it, so switching the system back and forth never resets the inputs.
for _k in [*DEFAULTS, "k_project"]:
    st.session_state[_k] = st.session_state[_k]


def reset_inputs() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


# --------------------------------------------------------------------------------------------
# Sidebar inputs
# --------------------------------------------------------------------------------------------
def sidebar_inputs() -> Dict[str, Any]:
    S = st.session_state
    sb = st.sidebar
    sb.title("Slab design inputs")
    project = sb.text_input("Project / slab reference", key="k_project",
                           help="Shown as the Nomenclature in the reinforcement schedule and used in the report title and file names.")
    sb.button("Reset all inputs", on_click=reset_inputs)

    inp: Dict[str, Any] = {}

    # ---- 1. System ------------------------------------------------------------------------
    sb.subheader("1. Structural system")
    support = sb.selectbox("Slab support system", SUPPORT_OPTIONS, key="k_support")
    inp["support_type"] = support
    if support == SUPPORT_WALL:
        inp["boundary_type"] = sb.selectbox(
            "Boundary condition", WALL_BOUNDARIES, key="k_bound_wall",
            help="Simply Supported / Cantilever / Continuous are one-way cases (Continuous needs l_yn / l_xn > 2). "
                 "Types 1-9 are two-way panels from IS 456 Table 26; l_yn / l_xn > 2 is routed to one-way automatically.")
    elif support == SUPPORT_TWO_EDGES:
        inp["boundary_type"] = sb.selectbox("Boundary condition", list(BOUNDARY_ONE_WAY), key="k_bound_two")
    elif support == SUPPORT_COLUMN:
        inp["boundary_type"] = "Flat Slab"
        sb.caption("Flat plate / flat slab by the Direct Design Method (IS 456 Cl. 31).")
    else:
        inp["boundary_type"] = "Simply Supported"
        sb.caption("Flexible beams: the engine only reports that a frame analysis is needed.")
    boundary = inp["boundary_type"]

    # ---- 2. Geometry ----------------------------------------------------------------------
    sb.subheader("2. Geometry")
    col_sup = support == SUPPORT_COLUMN
    inp["lxn"] = sb.number_input("Shorter clear span l_xn (mm)" if not col_sup else "Clear span l_xn, x direction (mm)",
                                 min_value=500, max_value=20000, step=50, key="k_lxn")
    show_lyn = (support in (SUPPORT_WALL, SUPPORT_FLEX_BEAM) and boundary != "Cantilever") or col_sup
    if show_lyn:
        inp["lyn"] = sb.number_input("Longer clear span l_yn (mm)" if not col_sup else "Clear span l_yn, y direction (mm)",
                                     min_value=500, max_value=40000, step=50, key="k_lyn",
                                     help="Must be >= l_xn.")
    else:
        inp["lyn"] = 3 * inp["lxn"]          # one-way slab: second span is irrelevant
    if not col_sup:
        inp["bs"] = sb.number_input("Support width b_s (mm)", min_value=50, max_value=2000, step=10, key="k_bs",
                                    help="Wall / beam width at each support.")
    else:
        inp["bs"] = 0
    inp["n_spans"] = 1
    inp["span_diff_pct"] = 0.0
    inp["corner_restrained"] = True
    if support == SUPPORT_TWO_EDGES and boundary == "Continuous":
        inp["n_spans"] = sb.number_input("Number of spans", min_value=2, max_value=20, step=1, key="k_nsp")
        inp["span_diff_pct"] = sb.number_input("Max adjacent span difference (%)", min_value=0.0, max_value=100.0,
                                               step=1.0, key="k_spdiff",
                                               help="IS 456 Table 12 needs spans within 15 % and UDL; larger "
                                                    "differences are flagged by the engine.")
    if support == SUPPORT_WALL and boundary == "Continuous":
        inp["n_spans"] = sb.number_input("Number of spans", min_value=2, max_value=20, step=1, key="k_nsp")
        inp["span_diff_pct"] = sb.number_input("Max adjacent span difference (%)", min_value=0.0, max_value=100.0,
                                               step=1.0, key="k_spdiff")
    if boundary == "Cantilever":
        inp["cant_continuous"] = sb.checkbox("Cantilever continuous over its support (back span present)", key="k_cantc")
    if support == SUPPORT_WALL and boundary == "Simply Supported":
        inp["corner_restrained"] = sb.checkbox("Corners prevented from lifting (restrained)", key="k_corner",
                                               help="Unticked: Rankine-Grashoff coefficients (Table 27). "
                                                    "Ticked: Table 26 Type 9.")
    if support in (SUPPORT_WALL, SUPPORT_FLEX_BEAM):
        with sb.expander("Supporting beam stiffness (optional check)"):
            inp["beam_depth"] = st.number_input("Beam overall depth D_beam (mm)", min_value=0, max_value=3000, step=25, key="k_beamD",
                                                help="0 = skip the check.")
            inp["alpha_bm"] = st.number_input("Beam/slab stiffness ratio alpha_bm", min_value=0.0, max_value=50.0,
                                              step=0.1, key="k_alphabm", help="0 = not provided.")
    if col_sup:
        c1, c2 = sb.columns(2)
        inp["c1"] = c1.number_input("Column c1, along x (mm)", min_value=150, max_value=3000, step=25, key="k_c1")
        inp["c2"] = c2.number_input("Column c2, along y (mm)", min_value=150, max_value=3000, step=25, key="k_c2")
        inp["H"] = sb.number_input("Storey height H (mm)", min_value=1500, max_value=10000, step=50, key="k_H")
        n1, n2 = sb.columns(2)
        inp["n_spans"] = n1.number_input("Spans in x", min_value=1, max_value=20, step=1, key="k_nsp")
        inp["n_spans_y"] = n2.number_input("Spans in y", min_value=1, max_value=20, step=1, key="k_nspy")
        inp["panel_position_x"] = sb.selectbox("Panel position along x", FLAT_POSITIONS, key="k_posx")
        inp["panel_position_y"] = sb.selectbox("Panel position along y", FLAT_POSITIONS, key="k_posy")
        if "End Span - With Edge Beam" in (inp["panel_position_x"], inp["panel_position_y"]):
            inp["alpha_edge_beam"] = sb.number_input("Edge beam stiffness ratio alpha_b", min_value=0.0, max_value=20.0,
                                                     step=0.1, key="k_aeb")
        with sb.expander("Drop panel and column capital", expanded=bool(S.get("k_drop"))):
            has_drop = st.checkbox("Provide drop panels", key="k_drop")
            if has_drop:
                inp["drop_projection"] = st.number_input(
                    "Drop projection below the slab (mm)", min_value=25, max_value=500, step=5, key="k_proj",
                    help="Drop depth is D_d = D + projection and follows D as the design steps the slab thickness. "
                         "Pillai & Menon use 100 mm; the engine never uses less than 0.25 D.")
                inp["xd"] = st.number_input("Drop extension x_d beyond the column face (mm)", min_value=100, max_value=4000,
                                            step=50, key="k_xd", help="Each side of the column; IS 456 Cl. 31.2.2 needs "
                                                                      "at least l/6 from the column centre.")
            inp["cap_c1"] = st.number_input("Capital size along x (mm, 0 = none)", min_value=0, max_value=4000, step=50, key="k_cap1")
            inp["cap_c2"] = st.number_input("Capital size along y (mm, 0 = none)", min_value=0, max_value=4000, step=50, key="k_cap2")
        with sb.expander("DDM applicability data"):
            inp["span_diff_pct"] = st.number_input("Max successive span difference (%)", min_value=0.0, max_value=100.0,
                                                   step=1.0, key="k_spdiff")
            inp["column_offset_pct"] = st.number_input("Column offset from grid line (% of span)", min_value=0.0, max_value=50.0,
                                                       step=1.0, key="k_offset")
            inp["lateral_loads"] = st.checkbox("Lateral loads act on this frame", key="k_lat")

    inp["D_fixed"] = sb.number_input(
        "Desired Slab Thickness D_fixed (mm) \u2014 0 = Auto", min_value=0, max_value=MAX_D, step=5, key="k_Dfixed",
        help="0 = Auto: the engine finds the minimum thickness. An entered depth is LOCKED: reinforcement is "
             "designed for it and every IS 456 check is audited (U <= 0.90 PASS, 0.90-1.00 Low Margin, > 1.00 FAIL).")
    if inp["D_fixed"]:
        sb.caption(f"Fixed-depth mode: D = {inp['D_fixed']} mm is locked; every IS 456 check is audited.")

    # ---- 3. Loads and materials -----------------------------------------------------------
    sb.subheader("3. Loads (service)")
    inp["w_LL"] = sb.number_input("Live load w_LL (kN/m2)", min_value=0.0, max_value=50.0, step=0.5, key="k_wLL")
    inp["w_FF"] = sb.number_input("Floor finish / partitions w_FF (kN/m2)", min_value=0.0, max_value=50.0, step=0.1, key="k_wFF",
                                  help="Slab self-weight (25 kN/m3) is added automatically.")
    sb.subheader("4. Materials")
    inp["exposure"] = sb.selectbox("Exposure condition", list(EXPOSURE_RULES), key="k_exp",
                                   help="Sets the minimum concrete grade and nominal cover (IS 456 Tables 5 and 16). "
                                        "Auto grade = that minimum; an explicit grade below it is a FAIL (Cl. 8.2.4).")
    m1, m2 = sb.columns(2)
    inp["fck"] = m1.selectbox("Concrete fck (MPa)", ["Auto", 20, 25, 30, 35, 40], key="k_fck",
                              help="Auto = minimum grade for the exposure (stepped up only for a fixed depth when "
                                   "flexure / shear / punching need it). An explicit grade is locked.")
    inp["fy"] = m2.selectbox("Steel fy (MPa)", ["Auto", 250, 415, 500], key="k_fy",
                             help="Auto = Fe 415. An explicit grade is locked.")
    sb.caption("Bar diameters (Auto starts at 10 mm / 8 mm distribution and steps up only if spacing < 75 mm; "
               "an explicit size is locked and must satisfy phi <= D/8).")
    b1, b2, b3 = sb.columns(3)
    inp["phi_bot"] = b1.selectbox("Bottom (mm)", ["Auto", 8, 10, 12, 16], key="k_phibot")
    inp["phi_top"] = b2.selectbox("Top (mm)", ["Auto", 8, 10, 12, 16], key="k_phitop")
    inp["phi_dist"] = b3.selectbox("Distrib. (mm)", ["Auto", 8, 10, 12, 16], key="k_phidist")
    if support == SUPPORT_COLUMN:
        inp["s_fixed"] = sb.number_input(
            "Main-bar spacing (mm) \u2014 0 = Auto", min_value=0, max_value=300, step=5, key="k_sfixed",
            help="0 = Auto (rounded down to 25 mm multiples, 75-300 mm). An entered spacing is locked for every strip "
                 "and audited for steel utilisation, deflection and s <= min(3d, 300 mm).")
    else:
        with sb.expander("Bar spacing (optional) \u2014 0 = Auto"):
            st.caption("Rounded down to 25 mm multiples when Auto. An entered spacing (multiple of 5 mm, 75-300 mm) "
                       "is locked and audited for steel utilisation, deflection and s <= min(3d, 300 mm).")
            sp1, sp2 = st.columns(2)
            inp["s_bot_short"] = sp1.number_input("Bottom, short span", min_value=0, max_value=300, step=5,
                                                  key="k_sbotshort")
            inp["s_bot_long"] = sp2.number_input("Bottom, long span", min_value=0, max_value=300, step=5,
                                                 key="k_sbotlong",
                                                 help="Two-way slabs only (a one-way slab has no long-span main bars).")
            sp3, sp4 = st.columns(2)
            inp["s_top_short"] = sp3.number_input("Extra top, short span", min_value=0, max_value=300, step=5,
                                                  key="k_stopshort")
            inp["s_top_long"] = sp4.number_input("Extra top, long span", min_value=0, max_value=300, step=5,
                                                 key="k_stoplong",
                                                 help="Two-way slabs only.")
            inp["s_dist"] = st.number_input("Distribution", min_value=0, max_value=300, step=5, key="k_sdist",
                                            help="One-way slabs only (spacing limit min(5d, 450 mm) also applies; "
                                                 "300 mm absolute maximum accepted here).")
    inp["util_limit"] = sb.number_input(
        "Utilisation ratio (optional) \u2014 0 = default 0.90", min_value=0.0, max_value=1.0, step=0.05, format="%.2f",
        key="k_util",
        help="Leave 0 for the default 0.90 (10 % site reserve). Enter a ratio between 0.50 and 1.00 and every check "
             "(flexure, steel, deflection, shear, punching) is designed / audited against it, so the weakest "
             "(most utilised) section reaches that ratio. 1.00 = full IS 456 capacity, no reserve.")

    with sb.expander("Advanced overrides"):
        st.caption("Leave at 0 for a fully automatic design.")
        inp["D_min"] = st.number_input("Minimum overall depth D_min (mm)", min_value=0, max_value=MAX_D, step=5, key="k_Dmin",
                                       help="The auto-design starts at the larger of its trial depth and this value.")
        inp["cover_override"] = st.number_input("Nominal cover override (mm)", min_value=0, max_value=75, step=5, key="k_cov",
                                                help="Replaces the cover from the exposure table (for example 20 mm "
                                                     "instead of the 15 mm allowed for mild exposure with bars < 12 mm).")
    for k in ("fck", "fy", "phi_bot", "phi_top", "phi_dist"):          # "Auto" -> 0 (engine convention)
        if inp[k] == "Auto":
            inp[k] = 0
    inp = {k: (float(v) if isinstance(v, float) else (int(v) if isinstance(v, (int,)) and not isinstance(v, bool) else v))
           for k, v in inp.items()}
    inp["_project"] = project
    return inp


# --------------------------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------------------------
STATUS_COLOUR = {R.STATUS_OK: "green", R.STATUS_REINF: "orange", R.STATUS_LOW: "orange", R.STATUS_FAIL: "red"}


def render_blocks(blocks) -> None:
    for kind, content in blocks:
        if kind == "p":
            st.markdown(content)
        elif kind == "eq":
            st.code("\n".join(content), language=None)
        elif kind == "table":
            if not content.empty:
                st.dataframe(content, hide_index=True)
        elif kind == "list":
            st.markdown("\n".join(f"- {x}" for x in content if x))


def render_fixed_depth(res: Dict[str, Any]) -> None:
    """Fixed-depth (site-restricted) audit: every check with actual vs allowable value, then suggestions."""
    fd = res["fixed_depth"]
    n = len(fd["checks"])
    st.subheader(f"Fixed-depth audit at D = {fd['D_fixed']} mm")
    if fd["failed"]:
        st.error(f"{len(fd['failed'])} of {n} checks FAIL at this depth. The schedule below is the best one found.")
    elif fd.get("low_margin"):
        st.warning(f"**{res.get('verdict')}**: {len(fd['low_margin'])} of {n} checks have {R._lim(res):.2f} < U <= 1.00 "
                   f"({'; '.join(fd['low_margin'])}). They satisfy IS 456 but exceed the {R._lim(res):.2f} utilisation target.")
    else:
        st.success(f"All {n} checks PASS (U <= {R._lim(res):.2f}) at the fixed depth D = {fd['D_fixed']} mm.")
    st.dataframe(R.fixed_depth_table(res), hide_index=True)
    if fd.get("phi_selected") is not None and fd.get("phi_tried"):
        st.caption(f"Bar diameters tried (mm): {', '.join(str(b) for b in fd['phi_tried'])}; "
                   f"selected: {fd['phi_selected']} mm.")
    if fd.get("suggestions"):
        st.markdown("**Suggestions**")
        st.markdown("\n".join(f"- {x}" for x in fd["suggestions"]))


def section_summary(res: Dict[str, Any], inp: Dict[str, Any]) -> None:
    st.header("1. Design summary")
    if res.get("mode") == "fixed":
        st.caption(f"Fixed-depth design: the slab thickness is held at D = {res['D']} mm (site restriction).")
    cards = R.build_summary(res, inp)
    cols = st.columns(len(cards))
    for col, (label, value, unit) in zip(cols, cards):
        col.metric(label, value, help=None)
        col.caption(unit)
    st.subheader("Reinforcement schedule")
    st.dataframe(R.reinforcement_table(res, inp.get("slab_ref")), hide_index=True)

    extras = []
    tm = res.get("torsion_mesh")
    if tm:
        extras.append(f"**Corner torsion mesh** (zone {tm['mesh_zone_mm']} mm): {tm['discontinuous_corner']}; {tm['mixed_corner']}")
    if res.get("anchorage_Ld_mm"):
        extras.append(f"**Anchorage length** of the cantilever bars: Ld = {res['anchorage_Ld_mm']} mm into the support.")
    if res["module"] == "C":
        p = res["punching"]["column"]
        if res["punching"].get("shear_reinforcement_required"):
            extras.append(f"**Punching shear reinforcement required** at the interior column "
                          f"(tau_v2 = {R.fmt(p['tau_v2'], 3)} MPa > tau_c2 = {R.fmt(p['tau_c2'], 3)} MPa); "
                          f"Asv approx. {R.fmt(p.get('Asv_mm2'), 0)} mm2 (stirrups within the critical perimeter).")
        if res.get("Dd"):
            extras.append(f"**Drop panel**: overall depth {res['Dd']} mm = slab {res['D']} mm + projection {res['drop_projection']} mm.")
    for e in extras:
        st.markdown(e)
    if res.get("classification"):
        st.caption(f"Classification: {res['classification']}")
    lk = res.get("locks") or {}
    if lk:
        st.caption("Inputs: " + ";  ".join(f"{k} = {v}" for k, v in lk.items())
                   + f".  Used: M{res['fck_used']}, Fe {res.get('fy_used')}, bars bottom {res.get('phi_bot')} mm"
                   + (f", top {res.get('phi_top')} mm" if res.get("phi_top") else "")
                   + (f", distribution {res.get('phi_dist')} mm" if res.get("phi_dist") else "") + ".")


def section_calculations(res: Dict[str, Any], inp: Dict[str, Any]) -> None:
    st.header("3. Step-by-step calculations")
    st.caption("Every number below is taken from the engine result; the equations show how they combine. "
               "Moments are per metre width unless stated.")
    for sec in R.build_calculations(res, inp):
        st.subheader(sec["title"])
        render_blocks(sec["blocks"])
        for key in sec.get("clauses", []):
            with st.expander(clause_label(key)):
                st.markdown(IS456_CLAUSES[key]["body"])


def section_audit(res: Dict[str, Any]) -> None:
    st.header("2. Safety audit")
    if res.get("mode") == "fixed":
        render_fixed_depth(res)
        st.subheader("Utilisation ratios")
    ut = R.utilisation(res)
    n_ok = sum(u["status"] == R.STATUS_OK for u in ut)
    worst = max(ut, key=lambda u: u["ratio"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Checks satisfied", f"{n_ok} / {len(ut)}")
    c2.metric("Governing utilisation", f"{worst['ratio']:.2f}", help=worst["check"])
    defl = next(u for u in ut if u["check"].startswith("Deflection"))
    c3.metric("Deflection (l/d) margin", f"{(1 - defl['ratio']) * 100:.0f} %",
              delta=f"{defl['capacity'] - defl['demand']:.1f} to spare", help="(l/d) allowed minus (l/d) provided")
    c4.metric("Overall depth D", f"{res['D']} mm", delta=f"{MAX_D - res['D']} mm below the {MAX_D} mm cap", delta_color="off")
    for u in ut:
        a, b, c = st.columns([3, 3, 2])
        a.markdown(f"**{u['check']}**  \n<small>{u['rule']}</small>", unsafe_allow_html=True)
        b.progress(min(u["ratio"], 1.0), text=f"{u['demand']:.3f} / {u['capacity']:.3f} {u['unit']}  (ratio {u['ratio']:.2f})")
        c.markdown(f":{STATUS_COLOUR[u['status']]}[**{u['status']}**]")
    lim = R._lim(res)
    st.caption(f"Utilisation U = demand / capacity. U <= {lim:.2f} is OK; {lim:.2f} < U <= 1.00 is LOW MARGIN "
               f"(passes IS 456, above the target); U > 1.00 fails. Punching: U = tau_v2 / tau_c2 <= {lim:.2f}, "
               f"or <= {1.5 * lim:.2f} with closed stirrups.")


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "slab"


def section_notes(res: Dict[str, Any]) -> None:
    if not (res.get("warnings") or res.get("notes")):
        return
    st.header("5. Warnings and engineering notes")
    for w in res.get("warnings", []):
        st.warning(w)
    for n in res.get("notes", []) or []:
        st.markdown(f"- {n}")


@st.cache_data(show_spinner=False, max_entries=24)
def drawing_png(res: Dict[str, Any], inp: Dict[str, Any], dpi: int = 130) -> Optional[bytes]:
    """Detailing sheet as PNG bytes (cached per design); None when the case has no drawing (e.g. flat slabs)."""
    if not DW.can_draw(res):
        return None
    return DW.detailing_image_bytes(res, inp, "png", dpi)


@st.cache_data(show_spinner=False, max_entries=24)
def report_pdf(res: Dict[str, Any], inp: Dict[str, Any], title: str, status_line: str) -> bytes:
    return R.to_pdf(R.build_report(res, inp), title, status_line, drawing_png(res, inp))


def section_drawing(res: Dict[str, Any], inp: Dict[str, Any]) -> None:
    st.header("4. Reinforcement detailing drawing")
    png = drawing_png(res, inp)
    if png is None:
        st.info("A detailing drawing is produced for one-way and two-way slabs (Modules A and B). "
                "Flat plate / flat slab strip detailing is given in the reinforcement schedule.")
        return
    st.image(png,
             caption="Plan, Section 1-1 and Section 2-2 (IS 456 Cl. 26.2.3.1, 26.2.3.3, 26.2.3.4; SP 34).")
    g = DW.curtailment_geometry(res, inp)
    st.caption(f"Ld/3 into the support = {g['Ld_third']:.0f} mm;  bars extend beyond the theoretical cut-off by "
               f"max(d, 12 phi) = {g['extension_beyond_cutoff']:.0f} mm;  P/2 spacing = {g['s_alt']} mm.")


def section_downloads(res: Dict[str, Any], inp: Dict[str, Any], project: str, number: str = "6") -> None:
    st.header(f"{number}. Download the report")
    title = f"RC Slab Design - {project}"
    status_line = {"PASS": f"{res.get('classification', '')} - all checks satisfied (U <= {R._lim(res):.2f})",
                   "FAIL": "Design failed", "INFO": "Not automated for these inputs", "ERROR": "Input error"}[res["status"]]
    if res["status"] == "PASS" and res.get("verdict") not in (None, "PASS"):
        status_line = f"{res.get('classification', '')} - {res['verdict']}"
    if R.is_fixed_full(res):
        D_fx = res["fixed_depth"]["D_fixed"]
        status_line = (f"{res.get('classification', '')} - {res.get('verdict', 'PASS')} at the fixed depth D = {D_fx} mm"
                       if res["status"] == "PASS" else f"Fixed depth D = {D_fx} mm - audit FAILED")
    doc = R.build_report(res, inp)
    txt = R.to_text(doc, title, status_line)
    fname = safe_name(project)
    c1, c2, c3 = st.columns(3)
    try:
        pdf = report_pdf(res, inp, title, status_line)
    except Exception as exc:                                              # noqa: BLE001 - keep the page alive
        st.warning(f"The PDF could not be generated ({type(exc).__name__}: {exc}); the .txt report is still available.")
        pdf = b""
    c1.download_button("Download report (PDF)", pdf, file_name=f"{fname}_calc_report.pdf", mime="application/pdf",
                       disabled=not pdf)
    c2.download_button("Download report (TXT)", txt, file_name=f"{fname}_calc_report.txt", mime="text/plain")
    c3.download_button("Download raw results (JSON)", json.dumps({"inputs": {k: v for k, v in inp.items() if not k.startswith("_")},
                                                                  "result": res}, indent=2, default=str),
                       file_name=f"{fname}_results.json", mime="application/json")
    st.caption("The PDF contains the calculations, the IS 456 clauses and (for one-way / two-way slabs) the detailing drawing.")


# --------------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------------
def main() -> None:
    inp = sidebar_inputs()
    project = inp.pop("_project")
    inp["slab_ref"] = project

    st.title("Automated RC Slab Design Dashboard")
    st.caption("IS 456:2000 | rule set v2.0 after Pillai & Menon, Reinforced Concrete Design (2nd Ed.) | "
               f"auto-design in 5 mm depth steps up to {MAX_D} mm")

    try:
        res = run_slab_design(inp)
    except Exception as exc:                                             # noqa: BLE001 - never show a traceback to the user
        st.error(f"Unexpected engine error: {type(exc).__name__}: {exc}")
        st.stop()

    status = res["status"]
    show_full = status == "PASS" or R.is_fixed_full(res)      # a failed fixed-depth design still has a full schedule
    for w in ([] if show_full else res.get("warnings", [])):
        st.warning(w)

    if status == "ERROR":
        st.error("**Please correct the inputs**")
        for e in res.get("errors", [res.get("message", "")]):
            st.markdown(f"- {e}")
    elif status == "INFO":
        st.info(f"**Not automated:** {res['message']}")
        if res.get("ddm_conditions"):
            st.dataframe([{"Condition": c["condition"], "Satisfied": "yes" if c["ok"] else "NO"} for c in res["ddm_conditions"]],
                         hide_index=True)
        if res.get("D_min_C1"):
            st.metric("Indicative minimum thickness (C1 deflection rule)", f"{res['D_min_C1']} mm")
    elif status == "FAIL" and not show_full:
        st.error(f"**Design could not be completed.** {res['message']}")
    elif status == "FAIL":
        st.error(f"**Fixed-depth audit failed.** {res['message']}")
    elif res.get("verdict") not in (None, "PASS"):
        st.warning(f"**{res['classification']}** - **{res['verdict']}** at D = {res['D']} mm. Every IS 456 check passes, "
                   f"but some utilisations are between {R._lim(res):.2f} and 1.00 (see the Safety audit).")
    elif res.get("mode") == "fixed":
        st.success(f"**{res['classification']}** - every check is satisfied (U <= {R._lim(res):.2f}) at the fixed depth D = {res['D']} mm.")
    else:
        st.success(f"**{res['classification']}** - every check is satisfied (every utilisation <= {R._lim(res):.2f}).")
        if res["module"] == "C" and res["punching"].get("shear_reinforcement_required"):
            st.warning("Punching shear reinforcement is required at the interior column (see the Safety audit section).")

    if show_full:
        section_summary(res, inp)
        section_audit(res)
        section_calculations(res, inp)
        section_drawing(res, inp)
        section_notes(res)
        section_downloads(res, inp, project)
    else:
        section_downloads(res, inp, project, number="1")

    st.divider()
    st.caption(R.DISCLAIMER)


main()
