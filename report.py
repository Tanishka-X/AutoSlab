"""
report.py -- presentation layer shared by the Streamlit dashboard and the downloadable report
=============================================================================================
Pure Python (no Streamlit import) so it can be unit-tested.  It turns the dictionary returned by
``slab_engine.run_slab_design`` into

* ``build_summary``      - headline numbers for the metric cards,
* ``reinforcement_table``- the reinforcement schedule,
* ``utilisation``        - safety-audit ratios (demand / capacity) with a status each,
* ``build_calculations`` - a step-by-step calculation document (list of sections),
* ``to_markdown`` / ``to_html`` - renderers for the downloadable report.

A calculation document is ``[{"title": str, "blocks": [block, ...]}, ...]`` where a block is one of
``("p", markdown_text)``, ``("eq", [plain_text_line, ...])``, ``("table", pandas.DataFrame)`` or
``("list", [markdown_text, ...])``.  Nothing here changes a number: every value is read from the
engine result; the equations only show how those numbers combine.
"""

from __future__ import annotations

import datetime as _dt
import html as _html
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

Block = Tuple[str, Any]
Section = Dict[str, Any]

STATUS_OK, STATUS_REINF, STATUS_FAIL = "OK", "REINFORCEMENT REQUIRED", "FAIL"


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def fmt(x: Any, nd: int = 2) -> str:
    """Number -> string with ``nd`` decimals; None -> an em dash; other types unchanged."""
    if x is None:
        return "\u2014"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return str(x)


def bars(f: Optional[Dict[str, Any]]) -> str:
    """'10 mm @ 125 mm c/c' for a reinforcement dict, or an em dash."""
    if not f:
        return "\u2014"
    return f"{f['phi']} mm @ {f['spacing']} mm c/c"


def _strip(f: Optional[Dict[str, Any]], label: str) -> Optional[Dict[str, Any]]:
    return None if not f else {"Location": label, "Mu (kN.m/m)": f.get("Mu"), "d (mm)": f.get("d"),
                               "Ast,reqd (mm2/m)": f.get("Ast_design"), "Bars": bars(f),
                               "Ast,prov (mm2/m)": f.get("Ast_prov"), "pt,prov (%)": f.get("pt_prov")}


def _df(rows: List[Optional[Dict[str, Any]]]) -> pd.DataFrame:
    """Table of display strings: floats with 2 decimals (depths with 0), missing values as an em dash."""
    clean = []
    for r in rows:
        if not r:
            continue
        clean.append({k: (fmt(v, 0) if k.startswith("d (") and isinstance(v, (int, float)) else fmt(v, 2))
                      for k, v in r.items()})
    return pd.DataFrame(clean, dtype=object)


# ---------------------------------------------------------------------------
# Headline numbers, reinforcement schedule, audit ratios
# ---------------------------------------------------------------------------
def build_summary(res: Dict[str, Any], inp: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    """[(label, value, unit-or-help)] for the metric cards of a PASS result."""
    fixed = res.get("mode") == "fixed"
    out: List[Tuple[str, str, str]] = [("Fixed depth D" if fixed else "Overall depth D", fmt(res["D"]),
                                        "mm (site-restricted)" if fixed else "mm")]
    if res["module"] == "C":
        out.append(("Effective depth d (x / y)", f"{fmt(res['dx'], 0)} / {fmt(res['dy'], 0)}", "mm"))
    elif res.get("dy") is not None:
        out.append(("Effective depth d (x / y)", f"{fmt(res['dx'], 0)} / {fmt(res['dy'], 0)}", "mm"))
    else:
        out.append(("Effective depth d", fmt(res["dx"], 0), "mm"))
    out.append(("Factored load wu", fmt(res["wu"]), "kN/m\u00b2"))
    m = res.get("moments") or {}
    if res["module"] == "C":
        top = max([m[a][k] for a in ("x", "y") for k in ("neg_int", "pos", "neg_ext") if m.get(a)] or [0.0])
        out.append(("Largest panel moment", fmt(top), "kN.m (total, per panel width)"))
    else:
        vals = [v for v in m.values() if isinstance(v, (int, float))]
        out.append(("Governing design moment", fmt(max(vals) if vals else 0.0), "kN.m/m"))
    out.append(("Concrete / steel", f"M{res['fck_used']} / Fe{inp.get('fy')}", f"cover {res['cover']} mm"))
    return out


def reinforcement_table(res: Dict[str, Any]) -> pd.DataFrame:
    """Reinforcement schedule for any module (one row per layer / strip)."""
    rows: List[Optional[Dict[str, Any]]] = []
    mod = res["module"]
    if mod == "A":
        cant = "Cantilever" in res["classification"]
        if res.get("reinf_short"):
            rows.append(_strip(res["reinf_short"], "Main bars, bottom (end span)" if not cant else "Main bars, bottom"))
        if res.get("reinf_short_top"):
            rows.append(_strip(res["reinf_short_top"], "Main bars, top (support)"))
        d = res.get("reinf_dist")
        if d:
            rows.append({"Location": "Distribution bars", "Mu (kN.m/m)": None, "d (mm)": None,
                         "Ast,reqd (mm2/m)": d["Ast_reqd"], "Bars": bars(d),
                         "Ast,prov (mm2/m)": d["Ast_prov"], "pt,prov (%)": None})
    elif mod == "B":
        rows += [_strip(res.get("reinf_short"), "Short span, bottom (middle strip)"),
                 _strip(res.get("reinf_long"), "Long span, bottom (middle strip)"),
                 _strip(res.get("reinf_short_top"), "Short span, top (continuous edge)"),
                 _strip(res.get("reinf_long_top"), "Long span, top (continuous edge)")]
        for key, label in (("short_span_bars", "Short span, bottom (edge strip)"),
                           ("long_span_bars", "Long span, bottom (edge strip)")):
            g = (res.get("edge_strips") or {}).get(key)
            if g:
                rows.append(_ext(g, f"{label}, width {g['edge_strip_width_mm']} mm"))
        for key, label in (("short_span_bars_at_long_edges", "Top steel at discontinuous long edges"),
                           ("long_span_bars_at_short_edges", "Top steel at discontinuous short edges")):
            g = (res.get("discontinuous_edge_top") or {}).get(key)
            if g:
                rows.append(_ext(g, f"{label} (extent {g['extent_mm']} mm)"))
        det = (res.get("torsion_mesh") or {}).get("details") or {}
        for key, label in (("discontinuous", "Torsion mesh, corner with 2 discontinuous edges"),
                           ("mixed", "Torsion mesh, corner with 1 discontinuous edge")):
            g = det.get(key)
            if g:
                z = res["torsion_mesh"]["mesh_zone_size_mm"]
                rows.append(_ext(g, f"{label}: 4 layers over {z} x {z} mm"))
        d = res.get("reinf_dist")
        if d:
            rows.append(_ext(d, "Distribution bars"))
    else:
        names = {"neg_int": "hogging at interior support", "pos": "sagging at midspan",
                 "neg_ext": "hogging at exterior support"}
        for ax in ("x", "y"):
            block = (res.get("reinf_strips") or {}).get(ax)
            if not block:
                continue
            for strip, sname in (("column_strip", "column strip"), ("middle_strip", "middle strip")):
                s = block[strip]
                for k in ("neg_int", "pos", "neg_ext"):
                    f = s.get(k)
                    if isinstance(f, dict):
                        rows.append(_strip(f, f"{ax.upper()}-direction {sname}, {names[k]} (width {s['width_mm']} mm)"))
    return _df(rows)


def _ext(g: Dict[str, Any], label: str) -> Dict[str, Any]:
    return {"Location": label, "Mu (kN.m/m)": None, "d (mm)": None, "Ast,reqd (mm2/m)": g.get("Ast_reqd"),
            "Bars": bars(g), "Ast,prov (mm2/m)": g.get("Ast_prov"), "pt,prov (%)": None}


def _status(ratio: float, limit: float = 1.0, reinf_limit: Optional[float] = None) -> str:
    if ratio <= limit + 1e-9:
        return STATUS_OK
    if reinf_limit is not None and ratio <= reinf_limit + 1e-9:
        return STATUS_REINF
    return STATUS_FAIL


def utilisation(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Safety-audit ratios (demand / capacity); every ratio <= 1 is acceptable."""
    a = res["audit"]
    out: List[Dict[str, Any]] = []

    def add(name: str, demand: float, capacity: float, unit: str, rule: str,
            limit: float = 1.0, reinf_limit: Optional[float] = None) -> None:
        ratio = demand / capacity if capacity else float("inf")
        out.append({"check": name, "demand": demand, "capacity": capacity, "unit": unit,
                    "ratio": ratio, "status": _status(ratio, limit, reinf_limit), "rule": rule})

    # flexure: worst R / R_lim of every designed section
    worst: Optional[Tuple[float, Dict[str, Any]]] = None
    sections: List[Dict[str, Any]] = []
    if res["module"] == "C":
        for ax in ("x", "y"):
            for strip in ("column_strip", "middle_strip"):
                sections += [f for f in ((res.get("reinf_strips") or {}).get(ax, {}).get(strip) or {}).values()
                             if isinstance(f, dict)]
    else:
        sections = [res[k] for k in ("reinf_short", "reinf_short_top", "reinf_long", "reinf_long_top") if res.get(k)]
    for f in sections:
        if f.get("R_lim") and (worst is None or f["R"] / f["R_lim"] > worst[0]):
            worst = (f["R"] / f["R_lim"], f)
    if worst:
        f = worst[1]
        add("Flexure: R / R_lim (worst section)", f["R"], f["R_lim"], "MPa", "Singly reinforced limit, Xu <= Xu,max")

    add("Deflection: (l/d) provided / (l/d) allowed", a["ld_prov"], a["ld_max"], "-", "IS 456 Cl. 23.2.1")
    if res["module"] in ("A", "B"):
        add("Shear: tau_v / (k tau_c)", a["tau_v"], a["k_tau_c"], "MPa", "IS 456 Cl. 40.2 and Cl. 40.2.1.1")
        add("Shear: tau_v / tau_c,max", a["tau_v"], a["tau_max_limit"], "MPa", "IS 456 Table 20")
    else:
        add("Thickness: D required / D provided", a["D_req_C1"], a["D_provided"], "mm", "IS 456 Cl. 31.2.1")
        p = (res.get("punching") or {}).get("column")
        if p:
            add("Punching at column: tau_v2 / tau_c2", p["tau_v2"], p["tau_c2"], "MPa",
                "IS 456 Cl. 31.6 (1.0-1.5: shear reinforcement)", 1.0, 1.5)
        e = (res.get("punching") or {}).get("drop_edge")
        if e:
            add("Punching at drop-panel edge: tau_v2 / tau_c2", e["tau_v2"], e["tau_c2"], "MPa",
                "IS 456 Cl. 31.6 (1.0-1.5: shear reinforcement)", 1.0, 1.5)
    return out


# ---------------------------------------------------------------------------
# Step-by-step calculations
# ---------------------------------------------------------------------------
MOMENT_LABELS = {
    "Mu_pos": "Governing sagging moment", "Mu_neg": "Governing hogging moment",
    "end_support_neg": "Hogging at discontinuous end support", "end_span_pos": "Sagging in end span",
    "first_interior_support_neg": "Hogging at first interior support", "interior_span_pos": "Sagging in interior span",
    "other_interior_support_neg": "Hogging at other interior supports",
    "Mux_pos": "Mux, sagging (short span)", "Mux_neg": "Mux, hogging at continuous edge (short span)",
    "Muy_pos": "Muy, sagging (long span)", "Muy_neg": "Muy, hogging at continuous edge (long span)",
}

# ---------------------------------------------------------------------------
# Fixed-depth (site-restricted) audit
# ---------------------------------------------------------------------------
def is_fixed_full(res: Dict[str, Any]) -> bool:
    """True for a fixed-depth result that carries a complete design (PASS, or FAIL with a full schedule)."""
    return bool(res.get("mode") == "fixed" and res.get("module") and res.get("audit") and res.get("fixed_depth"))


def _short(x: Any) -> str:
    """Up to 3 decimals, trailing zeros removed."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return f"{x:,.3f}".rstrip("0").rstrip(".")
    return str(x)


def fixed_depth_table(res: Dict[str, Any]) -> pd.DataFrame:
    """One row per limit-state check: actual value, requirement, PASS / FAIL."""
    rows = []
    for k in (res.get("fixed_depth") or {}).get("checks", []):
        unit = f" {k['unit']}" if k.get("unit") not in (None, "", "-") else ""
        rows.append({"Check": k["name"], "Actual": f"{_short(k['actual'])}{unit}",
                     "Requirement": f"{k['relation']} {_short(k['allowable'])}{unit}",
                     "Result": "PASS" if k["ok"] else "FAIL", "Note": k.get("note", "")})
    return pd.DataFrame(rows)


def fixed_depth_blocks(res: Dict[str, Any]) -> List[Block]:
    fd = res["fixed_depth"]
    blocks: List[Block] = []
    if fd.get("checks"):
        n_fail = len(fd.get("failed", []))
        blocks.append(("p", (f"**{n_fail} of {len(fd['checks'])} checks FAIL** at the fixed depth D = {fd['D_fixed']} mm."
                             if n_fail else f"**All {len(fd['checks'])} checks PASS** at the fixed depth D = {fd['D_fixed']} mm.")))
        blocks.append(("table", fixed_depth_table(res)))
        if fd.get("phi_tried"):
            blocks.append(("p", f"Bar diameters tried (mm): {', '.join(str(b) for b in fd['phi_tried'])}; "
                                f"selected: {fd.get('phi_selected')} mm."))
    if fd.get("suggestions"):
        blocks.append(("p", "**Suggestions**"))
        blocks.append(("list", fd["suggestions"]))
    return blocks


INPUT_LABELS = [
    ("support_type", "Support system"), ("boundary_type", "Boundary condition"),
    ("lxn", "Shorter clear span l_xn (mm)"), ("lyn", "Longer clear span l_yn (mm)"),
    ("bs", "Support width b_s (mm)"), ("n_spans", "Number of spans (x)"), ("n_spans_y", "Number of spans (y)"),
    ("span_diff_pct", "Max adjacent span difference (%)"),
    ("corner_restrained", "Corners restrained against lifting"), ("cant_continuous", "Cantilever continuous over support"),
    ("c1", "Column size c1 (mm)"), ("c2", "Column size c2 (mm)"), ("H", "Storey height H (mm)"),
    ("panel_position_x", "Panel position, x direction"), ("panel_position_y", "Panel position, y direction"),
    ("drop_projection", "Drop projection below slab (mm)"), ("xd", "Drop panel extension xd (mm)"),
    ("cap_c1", "Column capital c1 (mm)"), ("cap_c2", "Column capital c2 (mm)"),
    ("alpha_edge_beam", "Edge beam stiffness alpha_b"), ("column_offset_pct", "Column offset (% of span)"),
    ("lateral_loads", "Lateral loads on the frame"), ("beam_depth", "Supporting beam depth (mm)"),
    ("alpha_bm", "Beam/slab stiffness alpha_bm"),
    ("w_LL", "Live load w_LL (kN/m2)"), ("w_FF", "Floor finish / partitions w_FF (kN/m2)"),
    ("exposure", "Exposure condition"), ("fck", "Concrete grade requested fck (MPa)"), ("fy", "Steel grade fy (MPa)"),
    ("phi", "Main bar diameter requested (mm)"), ("phi_dist", "Distributor bar diameter (mm)"),
    ("D_min", "Minimum overall depth (mm) [override]"), ("cover_override", "Cover override (mm) [override]"),
    ("D_fixed", "Desired slab thickness D_fixed (mm) [fixed-depth design]"),
]


def inputs_table(inp: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for key, label in INPUT_LABELS:
        v = inp.get(key)
        if v is None or (key in ("D_min", "D_fixed", "cover_override", "drop_projection", "xd", "cap_c1", "cap_c2", "alpha_edge_beam",
                                 "column_offset_pct", "beam_depth", "alpha_bm") and not v):
            continue
        rows.append({"Input": label, "Value": fmt(v) if not isinstance(v, str) else v})
    return pd.DataFrame(rows)


def _flexure_worked(f: Dict[str, Any], fck: int, fy: int, D: float, title: str) -> List[Block]:
    """Worked flexure example for one section (per metre width)."""
    b = 1000
    lines = [
        f"R    = Mu x 10^6 / (b d^2) = {fmt(f['Mu'])} x 10^6 / ({b} x {fmt(f['d'], 0)}^2) = {fmt(f['R'], 3)} MPa"
        f"   [limit R_lim = {fmt(f['R_lim'], 3)} MPa]",
        f"pt   = (50 fck / fy) [1 - sqrt(1 - 4.598 R / fck)] = (50 x {fck} / {fy}) "
        f"[1 - sqrt(1 - 4.598 x {fmt(f['R'], 3)} / {fck})] = {fmt(f['pt_reqd'], 3)} %",
        f"Ast  = pt b d / 100 = {fmt(f['pt_reqd'], 3)} x {b} x {fmt(f['d'], 0)} / 100 = "
        f"{fmt(f['Ast_reqd'])} mm2/m   [Ast,min = {fmt(f['Ast_min'])} mm2/m]",
        f"Provide {bars(f)}  ->  Ast,prov = {fmt(f['Ast_prov'])} mm2/m  (pt = {fmt(f['pt_prov'], 3)} %)",
    ]
    return [("p", f"**{title}**"), ("eq", lines)]


def _deflection_block(a: Dict[str, Any], span_text: str) -> List[Block]:
    kc = a.get("kc")
    kc_txt = f" x kc ({fmt(kc)})" if kc is not None else ""
    return [("eq", [
        f"fs   = 0.58 fy (Ast,reqd / Ast,prov) = {fmt(a.get('fst'), 1)} MPa  ->  kt = {fmt(a['kt'], 3)}  (IS 456 Fig. 4)",
        f"(l/d)max  = (l/d)basic x kt{kc_txt} = {fmt(a['ld_basic'], 1)} x {fmt(a['kt'], 3)}"
        f"{(' x ' + fmt(kc)) if kc is not None else ''} = {fmt(a['ld_max'])}",
        f"(l/d)prov = {span_text} = {fmt(a['ld_prov'])}   ->  "
        f"{'OK (<= (l/d)max)' if a['ld_prov'] <= a['ld_max'] + 1e-9 else 'NOT OK (> (l/d)max)'}",
    ])]


def _shear_block(res: Dict[str, Any]) -> List[Block]:
    a = res["audit"]
    d = res["dx"]
    return [
        ("p", f"Design shear: {a.get('shear_rule', 'Vu at the critical section')}."),
        ("eq", [
            f"Vu    = {fmt(res['Vu'])} kN/m",
            f"tau_v = Vu x 10^3 / (b d) = {fmt(res['Vu'])} x 10^3 / (1000 x {fmt(d, 0)}) = {fmt(a['tau_v'], 3)} MPa",
            f"tau_c = {fmt(a['tau_c'], 3)} MPa (IS 456 Table 19);  slab factor k = {fmt(a['k'], 2)}  ->  "
            f"k tau_c = {fmt(a['k_tau_c'], 3)} MPa",
            f"tau_c,max = {fmt(a['tau_max_limit'], 2)} MPa (Table 20);  "
            f"{'OK: tau_v <= k tau_c' if a['tau_v'] <= a['k_tau_c'] else 'NOT OK: tau_v > k tau_c'}",
        ]),
    ]


def _moment_table(m: Dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([{"Section": MOMENT_LABELS.get(k, k), "Mu (kN.m/m)": fmt(v)}
                         for k, v in m.items() if isinstance(v, (int, float))])


def _loads_block(res: Dict[str, Any], inp: Dict[str, Any]) -> List[Block]:
    D = res["D"]
    w_sw = res.get("w_sw", 25.0 * D / 1000.0)
    if res.get("Dd"):
        return [("eq", [f"Slab self-weight 25 x {D / 1000:.3f} = {fmt(25.0 * D / 1000.0, 3)} kN/m2 (plus the drop-panel weight spread over the panel)",
                        f"wu,DL = {fmt(res['wu_DL'])} kN/m2,  wu,LL = 1.5 x {fmt(inp.get('w_LL'))} = {fmt(res['wu_LL'])} kN/m2",
                        f"wu    = {fmt(res['wu'])} kN/m2"])]
    lines = [f"Self-weight w_sw = 25 x D = 25 x {D / 1000:.3f} = {fmt(w_sw, 3)} kN/m2"]
    if res.get("wu_DL") is not None:
        lines += [f"wu,DL = 1.5 (w_sw + w_FF) = 1.5 x ({fmt(w_sw, 3)} + {fmt(inp.get('w_FF'))}) = {fmt(res['wu_DL'])} kN/m2",
                  f"wu,LL = 1.5 w_LL = 1.5 x {fmt(inp.get('w_LL'))} = {fmt(res['wu_LL'])} kN/m2"]
        lines.append(f"wu    = wu,DL + wu,LL = {fmt(res['wu'])} kN/m2")
    else:
        lines.append(f"wu    = 1.5 (w_sw + w_FF + w_LL) = 1.5 x ({fmt(w_sw, 3)} + {fmt(inp.get('w_FF'))} + "
                     f"{fmt(inp.get('w_LL'))}) = {fmt(res['wu'])} kN/m2")
    return [("eq", lines)]


def _materials_block(res: Dict[str, Any], inp: Dict[str, Any]) -> List[Block]:
    notes = [w for w in res.get("warnings", []) if w.startswith(("Concrete grade upgraded", "Nominal cover"))]
    dx = res["dx"]
    blocks: List[Block] = [("eq", [
        f"Exposure: {inp.get('exposure')}  ->  fck used = M{res['fck_used']},  nominal cover c = {res['cover']} mm",
        f"Main bar phi = {res['phi']} mm;  d (x) = D - c - phi/2 = {fmt(res['D'], 0)} - {res['cover']} - "
        f"{res['phi']}/2 = {fmt(dx, 0)} mm"
        + (f";  d (y) = {fmt(res['dy'], 0)} mm" if res.get("dy") is not None else ""),
    ])]
    if notes:
        blocks.append(("list", notes))
    return blocks


def _calc_one_way(res: Dict[str, Any], inp: Dict[str, Any]) -> List[Section]:
    a, fck, fy = res["audit"], res["fck_used"], inp["fy"]
    cant = "Cantilever" in res["classification"]
    secs: List[Section] = [
        {"title": "1. Materials, cover and effective depth", "blocks": _materials_block(res, inp)},
        {"title": "2. Loads (per m2 of slab)", "blocks": _loads_block(res, inp)},
        {"title": "3. Effective span and design moments", "blocks": [
            ("p", f"{a.get('effective_span_rule', '')}.  Effective span **l_x = {fmt(res['lx_m'], 3)} m**."),
        ] + ([("eq", [f"End span l_end = {fmt(sp['l_end_m'], 3)} m;  interior span l_int = {fmt(sp['l_int_m'], 3)} m",
                      f"First interior support: l = (l_end + l_int) / 2 = {fmt(sp['l_first_support_m'], 3)} m"])]
             if (sp := res.get("continuous_spans")) else []) + [
            ("table", _moment_table(res["moments"])),
        ]},
    ]
    flex: List[Block] = []
    for key, title in (("reinf_short", "Sagging steel (bottom)"), ("reinf_short_top", "Hogging steel (top)")):
        if res.get(key):
            flex += _flexure_worked(res[key], fck, fy, res["D"], title)
    flex.append(("p", f"Distribution steel: Ast,min = {'0.15' if fy == 250 else '0.12'} % of b D -> "
                      f"{fmt(res['reinf_dist']['Ast_reqd'])} mm2/m; provide {bars(res['reinf_dist'])} "
                      f"(Ast,prov = {fmt(res['reinf_dist']['Ast_prov'])} mm2/m)."))
    secs.append({"title": "4. Flexural design (per metre width, b = 1000 mm)", "blocks": flex})
    secs.append({"title": "5. Deflection control (IS 456 Cl. 23.2)",
                 "blocks": _deflection_block(a, f"l_x / d = {fmt(res['lx_m'] * 1000, 0)} / {fmt(res['dx'], 0)}")})
    secs.append({"title": "6. Shear check (IS 456 Cl. 40)", "blocks": _shear_block(res)})
    if cant and res.get("anchorage_Ld_mm"):
        secs.append({"title": "7. Anchorage of cantilever bars", "blocks": [
            ("eq", [f"Ld = (Ld/phi) x phi = {fmt(res['anchorage_Ld_mm'] / res['phi'], 1)} x {res['phi']} = "
                    f"{fmt(res['anchorage_Ld_mm'], 0)} mm  (IS 456 Cl. 26.2.1; extend into the support / back span)"])]})
    return secs


def _calc_two_way(res: Dict[str, Any], inp: Dict[str, Any]) -> List[Section]:
    a, fck, fy = res["audit"], res["fck_used"], inp["fy"]
    al, m = res["alphas"], res["moments"]
    secs: List[Section] = [
        {"title": "1. Materials, cover and effective depths", "blocks": _materials_block(res, inp)},
        {"title": "2. Loads (per m2 of slab)", "blocks": _loads_block(res, inp)},
        {"title": "3. Spans, aspect ratio and moment coefficients", "blocks": [
            ("p", f"Short effective span **l_x = {fmt(res['lx_m'], 3)} m**, aspect ratio **r = l_y / l_x = {fmt(res['r'], 3)}**. "
                  f"Panel: {res['classification']}."),
            ("eq", [f"alpha_x(+) = {fmt(al['alpha_x_pos'], 4)}   alpha_x(-) = {fmt(al['alpha_x_neg'], 4)}",
                    f"alpha_y(+) = {fmt(al['alpha_y_pos'], 4)}   alpha_y(-) = {fmt(al['alpha_y_neg'], 4)}",
                    f"Mux = alpha_x wu lx^2 = {fmt(al['alpha_x_pos'], 4)} x {fmt(res['wu'])} x {fmt(res['lx_m'], 3)}^2 = "
                    f"{fmt(m['Mux_pos'])} kN.m/m (sagging)",
                    f"Muy = alpha_y wu lx^2 = {fmt(al['alpha_y_pos'], 4)} x {fmt(res['wu'])} x {fmt(res['lx_m'], 3)}^2 = "
                    f"{fmt(m['Muy_pos'])} kN.m/m (sagging)"]),
            ("table", _moment_table(m)),
        ]},
    ]
    flex: List[Block] = []
    for key, title in (("reinf_short", "Short-span sagging steel (middle strip)"),
                       ("reinf_long", "Long-span sagging steel (middle strip)"),
                       ("reinf_short_top", "Short-span hogging steel (continuous edge)"),
                       ("reinf_long_top", "Long-span hogging steel (continuous edge)")):
        if res.get(key):
            flex += _flexure_worked(res[key], fck, fy, res["D"], title)
    secs.append({"title": "4. Flexural design (per metre width)", "blocks": flex})

    det: List[Block] = []
    es = res.get("edge_strips") or {}
    if es:
        det.append(("p", "Edge strips (0.125 l_x and 0.125 l_y wide) carry the minimum steel Ast,min (rulebook B3, IS 456 Annex D)."))
        det.append(("table", _df([_ext(es[k], lbl + f" (edge {es[k]['edge_strip_width_mm']} mm / middle {es[k]['middle_strip_width_mm']} mm)")
                                  for k, lbl in (("short_span_bars", "Short span"), ("long_span_bars", "Long span")) if es.get(k)])))
    dt = res.get("discontinuous_edge_top") or {}
    if dt:
        det.append(("p", "Top steel at discontinuous edges, 0.5 x the midspan steel (rulebook B3):"))
        det.append(("table", _df([_ext(g, k.replace("_", " ") + f", extent {g['extent_mm']} mm") for k, g in dt.items() if g])))
    tm = res.get("torsion_mesh")
    if tm:
        det.append(("p", f"Torsion reinforcement at corners (IS 456 Annex D-1.8): mesh zone **{tm['mesh_zone_mm']} mm** (0.2 l_x x 0.2 l_x)."))
        det.append(("list", [tm.get("discontinuous_corner", ""), tm.get("mixed_corner", "")]))
    if det:
        secs.append({"title": "5. Detailing: edge strips, discontinuous edges and torsion", "blocks": det})
    secs.append({"title": "6. Deflection control (IS 456 Cl. 23.2)",
                 "blocks": _deflection_block(a, f"l_x / d_x = {fmt(res['lx_m'] * 1000, 0)} / {fmt(res['dx'], 0)}")})
    secs.append({"title": "7. Shear check (IS 456 Cl. 40)", "blocks": _shear_block(res)})
    return secs


def _calc_flat(res: Dict[str, Any], inp: Dict[str, Any]) -> List[Section]:
    a, fck = res["audit"], res["fck_used"]
    secs: List[Section] = [
        {"title": "1. Materials, cover and effective depths", "blocks": _materials_block(res, inp)},
        {"title": "2. Loads (per m2 of slab)", "blocks": _loads_block(res, inp)},
    ]
    drop = res.get("Dd")
    thick: List[Block] = [("eq", [
        f"D,req (IS 456 Cl. 31.2.1 / Eq. 11.25-11.26) = {fmt(a['D_req_C1'], 1)} mm   ->   D provided = {fmt(a['D_provided'], 0)} mm",
    ])]
    if drop:
        thick.append(("p", f"Drop panel: overall depth Dd = D + projection = {res['D']} + {res['drop_projection']} = {drop} mm "
                           f"(projection fixed, never below 0.25 D). "
                           "Drop-panel self-weight is spread over the panel; flexural steel uses the slab effective depth (no credit for the drop)."))
    secs.append({"title": "3. Minimum thickness", "blocks": thick})
    secs.append({"title": "4. Direct Design Method: applicability (IS 456 Cl. 31.4.1)", "blocks": [
        ("table", pd.DataFrame([{"Condition": c["condition"], "Satisfied": "yes" if c["ok"] else "NO"}
                                for c in res["ddm"]["conditions"]]))]})
    ddm: List[Block] = []
    for ax in ("x", "y"):
        s = res["reinf_strips"][ax]
        t = s["totals"]
        ddm.append(("p", f"**{ax.upper()}-direction design strip**  (l1 = {fmt(s['l1'], 0)} mm, l2 = {fmt(s['l2'], 0)} mm, ln = {fmt(s['ln'], 0)} mm)"))
        ddm.append(("eq", [
            f"Mo = wu l2 ln^2 / 8 = {fmt(res['wu'])} x {fmt(s['l2'] / 1000, 3)} x {fmt(s['ln'] / 1000, 3)}^2 / 8 = {fmt(s['Mo'])} kN.m",
            f"Total moments: interior hogging {fmt(t['neg_int'])}, sagging {fmt(t['pos'])}, exterior hogging {fmt(t['neg_ext'])} kN.m",
        ]))
    secs.append({"title": "5. Static moment and distribution (IS 456 Cl. 31.4.2 and 31.5.5)", "blocks": ddm})
    secs.append({"title": "6. Strip reinforcement", "blocks": [
        ("p", "Column / middle strip shares per IS 456 Cl. 31.5.5; steel per metre width of each strip."),
        ("table", reinforcement_table(res))]})

    p = (res.get("punching") or {}).get("column")
    pun: List[Block] = []
    if p:
        pun.append(("eq", [
            f"d = {fmt(p['d'], 0)} mm;  critical perimeter bo = {fmt(p['bo'], 0)} mm (at d/2 from the column face)",
            f"Vu2 = {fmt(p['Vu2'])} kN;  tau (direct shear) = Vu2 x 10^3 / (bo d) = {fmt(p['tau_shear'], 3)} MPa",
            f"Unbalanced moment Mx = {fmt(p['M_unbalanced_x'])}, My = {fmt(p['M_unbalanced_y'])} kN.m;  "
            f"governing direction {p['governing_moment_direction']};  gamma_f = {fmt(p['gamma_f_x'], 2)}",
            f"tau (moment transfer) = {fmt(p['tau_moment'], 3)} MPa;  tau_v2 = {fmt(p['tau_v2'], 3)} MPa",
            f"beta_c = {fmt(p['beta_c'], 2)} (short side / long side <= 1.0);  ks = min(0.5 + beta_c, 1.0) = {fmt(p['ks'], 2)}",
            f"tau_c2 = ks x 0.25 sqrt(fck) = {fmt(p['ks'], 2)} x 0.25 x sqrt({fck}) = {fmt(p['tau_c2'], 3)} MPa",
            f"tau_v2 / tau_c2 = {fmt(p['ratio'], 3)}  ->  {_punch_text(p)}",
        ]))
        if p.get("Asv_mm2"):
            pun.append(("p", f"Required shear reinforcement area Asv approx. {fmt(p['Asv_mm2'], 0)} mm2 within the critical perimeter."))
    e = (res.get("punching") or {}).get("drop_edge")
    if e:
        pun.append(("p", "**Second critical section at the drop-panel edge**"))
        pun.append(("eq", [f"d = {fmt(e['d'], 0)} mm, bo = {fmt(e['bo'], 0)} mm, Vu2 = {fmt(e['Vu2'])} kN, "
                           f"tau_v2 = {fmt(e['tau_v2'], 3)} MPa vs tau_c2 = {fmt(e['tau_c2'], 3)} MPa  ->  {_punch_text(e)}"]))
    secs.append({"title": "7. Punching shear at the interior column (IS 456 Cl. 31.6)", "blocks": pun})
    secs.append({"title": "8. Deflection control (IS 456 Cl. 31.2.1)",
                 "blocks": _deflection_block(a, "l / d of the longer span (column-strip tension steel depth)")})
    return secs


def _punch_text(p: Dict[str, Any]) -> str:
    return {"PASS": "OK, no shear reinforcement needed",
            "REINF": "tau_c2 < tau_v2 <= 1.5 tau_c2: shear reinforcement required",
            }.get(p.get("status"), "FAIL: tau_v2 > 1.5 tau_c2, increase thickness / column size")


def build_calculations(res: Dict[str, Any], inp: Dict[str, Any]) -> List[Section]:
    """Step-by-step calculation sections for a PASS result."""
    if res["module"] == "A":
        return _calc_one_way(res, inp)
    if res["module"] == "B":
        return _calc_two_way(res, inp)
    return _calc_flat(res, inp)


# ---------------------------------------------------------------------------
# Whole-report document + renderers
# ---------------------------------------------------------------------------
DISCLAIMER = ("Computer-generated preliminary design to IS 456:2000 (rule set v2.0, after Pillai & Menon, "
              "Reinforced Concrete Design, 2nd Ed.). It must be checked, detailed and approved by a "
              "qualified structural engineer before use.")


def build_report(res: Dict[str, Any], inp: Dict[str, Any], title: str = "RC Slab Design - Calculation Summary") -> List[Section]:
    """Full report document for any result status."""
    secs: List[Section] = [{"title": "Inputs", "blocks": [("table", inputs_table(inp))]}]
    status = res["status"]
    fixed_full = is_fixed_full(res)
    if status != "PASS" and not fixed_full:
        label = {"ERROR": "Input error", "FAIL": "Design failed", "INFO": "Not automated"}.get(status, status)
        blocks: List[Block] = [("p", res.get("message", ""))]
        if res.get("ddm_conditions"):
            blocks.append(("table", pd.DataFrame([{"Condition": c["condition"], "Satisfied": "yes" if c["ok"] else "NO"}
                                                   for c in res["ddm_conditions"]])))
        if res.get("warnings"):
            blocks.append(("list", res["warnings"]))
        secs.append({"title": label, "blocks": blocks})
        return secs
    if fixed_full:
        verdict = ("all checks satisfied at the fixed depth" if status == "PASS"
                   else "**FAILS the audit at the fixed depth** (best schedule found is shown; see the fixed-depth audit)")
        head = (f"**{res['classification']}** - {verdict} **D = {res['D']} mm**, "
                f"factored load **wu = {fmt(res['wu'])} kN/m2**.")
    else:
        head = (f"**{res['classification']}** - all checks satisfied. Overall depth **D = {res['D']} mm**, "
                f"factored load **wu = {fmt(res['wu'])} kN/m2**.")
    secs.append({"title": "Result", "blocks": [("p", head), ("table", reinforcement_table(res))]})
    secs += build_calculations(res, inp)
    ut = utilisation(res)
    secs.append({"title": "Safety audit", "blocks": [("table", pd.DataFrame([
        {"Check": u["check"], "Demand": fmt(u["demand"], 3), "Capacity": fmt(u["capacity"], 3),
         "Ratio": fmt(u["ratio"], 3), "Status": u["status"], "Basis": u["rule"]} for u in ut]))]})
    if fixed_full:
        secs.append({"title": "Fixed-depth audit", "blocks": fixed_depth_blocks(res)})
    extra: List[Block] = []
    if res.get("warnings"):
        extra.append(("p", "**Warnings**"))
        extra.append(("list", res["warnings"]))
    if res.get("notes"):
        extra.append(("p", "**Notes**"))
        extra.append(("list", res["notes"]))
    if extra:
        secs.append({"title": "Warnings and notes", "blocks": extra})
    return secs


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v).replace("|", "/") for v in row) + " |")
    return "\n".join(lines)


def to_markdown(sections: List[Section], title: str, status_line: str = "") -> str:
    now = _dt.datetime.now().strftime("%d %b %Y %H:%M")
    out = [f"# {title}", f"_Generated {now}_", ""]
    if status_line:
        out += [f"**{status_line}**", ""]
    for s in sections:
        out += [f"## {s['title']}", ""]
        for kind, content in s["blocks"]:
            if kind == "p":
                out += [content, ""]
            elif kind == "eq":
                out += ["```", *content, "```", ""]
            elif kind == "table":
                out += [_md_table(content), ""]
            elif kind == "list":
                out += [f"- {x}" for x in content if x] + [""]
    out += ["---", f"_{DISCLAIMER}_", ""]
    return "\n".join(out)


def _inline_html(text: str) -> str:
    t = _html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return t


_CSS = """
body{font-family:Segoe UI,Helvetica,Arial,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#1b1f24;line-height:1.45}
h1{font-size:1.6rem;margin-bottom:.2rem} h2{font-size:1.15rem;margin-top:1.8rem;border-bottom:1px solid #c9d1d9;padding-bottom:.2rem}
pre{background:#f3f5f7;padding:10px 12px;border-radius:6px;overflow-x:auto;font-size:.85rem}
table{border-collapse:collapse;width:100%;font-size:.85rem;margin:.5rem 0} th,td{border:1px solid #c9d1d9;padding:4px 8px;text-align:left}
th{background:#eef1f4} .status{font-weight:600;padding:8px 12px;border-radius:6px;background:#e7f4ea;display:inline-block}
.disc{color:#57606a;font-size:.8rem;margin-top:2rem;border-top:1px solid #c9d1d9;padding-top:.6rem}
@media print{body{max-width:none;margin:0} h2{break-after:avoid} table,pre{break-inside:avoid}}
"""


def to_html(sections: List[Section], title: str, status_line: str = "") -> str:
    now = _dt.datetime.now().strftime("%d %b %Y %H:%M")
    h = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>{_html.escape(title)}</title><style>{_CSS}</style></head><body>",
         f"<h1>{_html.escape(title)}</h1><div style='color:#57606a'>Generated {now}</div>"]
    if status_line:
        h.append(f"<p><span class='status'>{_html.escape(status_line)}</span></p>")
    for s in sections:
        h.append(f"<h2>{_html.escape(s['title'])}</h2>")
        for kind, content in s["blocks"]:
            if kind == "p":
                h.append(f"<p>{_inline_html(content)}</p>")
            elif kind == "eq":
                h.append("<pre>" + _html.escape("\n".join(content)) + "</pre>")
            elif kind == "table":
                h.append(content.to_html(index=False, escape=True, border=0))
            elif kind == "list":
                h.append("<ul>" + "".join(f"<li>{_inline_html(x)}</li>" for x in content if x) + "</ul>")
    h.append(f"<div class='disc'>{_html.escape(DISCLAIMER)}</div></body></html>")
    return "".join(h)
