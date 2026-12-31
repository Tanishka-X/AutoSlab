"""
drawing.py -- reinforcement detailing drawing for the RC slab dashboard
=======================================================================
Draws the Plan, Section 1-1 (along the main span) and Section 2-2 (across the span) of a designed slab
with matplotlib and exports .png / .jpg.  Every label (P, P/2, bar sizes, spacings, D, cover, curtailment
lengths) is read from the result of ``slab_engine.run_slab_design``; nothing is typed in by hand.

Public API
----------
    can_draw(res)                                   -> bool    (Modules A and B with status PASS)
    curtailment_geometry(res, inp=None)             -> dict    (every dimension used by the drawing)
    build_detailing_figure(res, inp=None)           -> matplotlib Figure
    save_detailing(res, inp=None, base_path=..., dpi=200)  -> {"png": path, "jpg": path}
    detailing_image_bytes(res, inp=None, fmt="png") -> bytes   (for st.image / fpdf2 / downloads)

Code basis (IS 456:2000, as instructed by the project owner)
------------------------------------------------------------
    Cl. 26.2.3.1  bars extend beyond the theoretical cut-off point by max(d, 12 phi)
    Cl. 26.2.3.3  at least 1/3 (simple) or 1/4 (continuous) of the positive-moment steel extends into the
                  support (Ld/3 into the support); anchorage check M1/V + L0 >= Ld at simple supports
    Cl. 26.2.3.4  at least 1/3 of the total negative steel at a support extends beyond the point of
                  inflection by max(d, 12 phi, ln/16)
    SP 34 / Pillai & Menon  crank and top-bar extents used for the drawing geometry (below)

Geometry rules used (project specification)
-------------------------------------------
    * 50 % of the bottom bars (alternate bars, "P/2") are cranked up at 45 degrees; the other 50 % stay
      straight and run into the support.
    * Crank starts 0.10 lx from the support face at a discontinuous edge of an unrestrained slab, 0.15 lx at a
      restrained discontinuous edge, and 0.15 lx at a continuous edge (CRANK_CONTINUOUS; SP 34 Fig. 5.5 shows
      0.25 lx - change the constant to use it).
    * Top (negative) bars over a continuous support extend 0.30 lx into the span for an end span or a heavy
      live load (w_LL > 3 kN/m2) and 0.25 lx otherwise; the cranked bars supply P/2 of the top steel and extra
      top bars supply the rest.
    * Cantilever: all top bars run the full length and are anchored Ld into the support (no curtailment is
      drawn because none is specified).
The drawing is a detailing aid; the schedule and the design checks in the report govern.
"""

from __future__ import annotations

import io
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from tables import get_ld_over_phi, get_panel_config, torsion_corner_factor  # noqa: E402

# ---------------------------------------------------------------------------
# Constants (change here, not inside the drawing code)
# ---------------------------------------------------------------------------
CRANK_DISCONTINUOUS_UNRESTRAINED = 0.10     # x lx
CRANK_DISCONTINUOUS_RESTRAINED = 0.15       # x lx
CRANK_CONTINUOUS = 0.15                     # x lx  (SP 34 Fig. 5.5 alternative: 0.25)
TOP_EXT_HEAVY = 0.30                        # x lx  end span / heavy live load
TOP_EXT_LIGHT = 0.25                        # x lx
HEAVY_LL = 3.0                              # kN/m2
DISC_TOP_EXT = 0.10                         # x lx  top steel at a discontinuous edge (Module B)

C_CONCRETE = "#e9e6df"
C_EDGE = "#3a3a3a"
C_BOT = "#1f5fa8"        # bottom (sagging) steel
C_CRANK = "#6a3fb0"      # cranked bars
C_TOP = "#c0392b"        # top (hogging) steel
C_DIST = "#2e7d4f"       # distribution / long-direction steel
C_TORS = "#d68910"       # torsion mesh
C_DIM = "#555555"


# ---------------------------------------------------------------------------
# Geometry (pure numbers - unit tested without drawing anything)
# ---------------------------------------------------------------------------
def can_draw(res: Dict[str, Any]) -> bool:
    """True for a PASS result of Module A (one-way) or Module B (two-way)."""
    return bool(res and res.get("status") == "PASS" and res.get("module") in ("A", "B")
                and (res.get("reinf_short") or res.get("reinf_short_top")))


def _edges_one_way(res: Dict[str, Any], inp: Optional[Dict[str, Any]]) -> Tuple[str, str, str]:
    """(left, right, kind) where an edge is 'D' discontinuous / 'C' continuous / 'F' free (cantilever tip)."""
    cls = res.get("classification", "")
    if "Cantilever" in cls:
        return "C", "F", "cantilever"          # fixed (support) on the left, free tip on the right
    if "Continuous" in cls:
        return "D", "C", "continuous"          # critical end span: discontinuous left, continuous right
    return "D", "D", "simple"


def _edges_two_way(res: Dict[str, Any], inp: Optional[Dict[str, Any]]) -> Tuple[str, str, Dict[str, Any], bool]:
    """Edges of the two long edges (supports of the short-span bars) + the panel config and restraint flag."""
    cfg = None
    boundary = (inp or {}).get("boundary_type")
    restrained = "Restrained" in res.get("classification", "")
    if restrained and boundary:
        try:
            cfg = get_panel_config(boundary)
        except Exception:          # unknown panel text: treat all edges as discontinuous
            cfg = None
    if cfg is None:
        cfg = {"type": 9, "nd": 4, "s1": "D", "s2": "D", "l1": "D", "l2": "D"}
    return cfg["l1"], cfg["l2"], cfg, restrained


def _crank_fraction(edge: str, restrained: bool) -> float:
    if edge == "C":
        return CRANK_CONTINUOUS
    return CRANK_DISCONTINUOUS_RESTRAINED if restrained else CRANK_DISCONTINUOUS_UNRESTRAINED


def curtailment_geometry(res: Dict[str, Any], inp: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Every dimension of the detailing along the main span (mm).  ``inp`` (the dashboard inputs) is optional;
    it supplies the clear span, the support width, the live load and the panel type when available.
    """
    if not can_draw(res):
        raise ValueError("Detailing drawings are produced for PASS results of Module A (one-way) and B (two-way).")
    inp = inp or {}
    D = float(res["D"])
    cover = float(res["cover"])
    fck, fy = int(res["fck_used"]), int(res.get("fy_used") or inp.get("fy") or 415)
    module = res["module"]
    main = res["reinf_short"] or res["reinf_short_top"]          # a cantilever has only top steel
    phi_b = int(main["phi"])
    top = res.get("reinf_short_top")
    phi_t = int(top["phi"]) if top else phi_b
    lx_eff = float(res["lx_m"]) * 1000.0
    lxn = float(inp.get("lxn") or lx_eff)
    bs = float(inp.get("bs") or 230.0)
    w_LL = float(inp.get("w_LL") or 0.0)
    d = float(res["dx"]) if res.get("dx") else D - cover - phi_b / 2.0
    Ld_b = get_ld_over_phi(fy, fck) * phi_b
    Ld_t = get_ld_over_phi(fy, fck) * phi_t

    if module == "A":
        left, right, kind = _edges_one_way(res, inp)
        restrained = False
        cfg = None
    else:
        left, right, cfg, restrained = _edges_two_way(res, inp)
        kind = "two-way"

    rise = max(D - 2.0 * cover - 0.5 * (phi_b + phi_t), 10.0)       # crank rise (45 degrees -> run = rise)
    out: Dict[str, Any] = {
        "module": module, "kind": kind, "D": D, "cover": cover, "d": d, "lx_eff": lx_eff, "lxn": lxn, "bs": bs,
        "phi_bot": phi_b, "phi_top": phi_t, "s_bot": int(main["spacing"]),
        "s_alt": 2 * int(main["spacing"]),                           # spacing of each alternate group (P/2)
        "left": left, "right": right, "restrained": restrained, "cfg": cfg,
        "Ld_bot": Ld_b, "Ld_top": Ld_t, "Ld_third": Ld_b / 3.0,
        "extension_beyond_cutoff": max(d, 12.0 * phi_b),             # Cl. 26.2.3.1
        "crank_rise": rise, "crank_run": rise,
        "fraction_straight_into_support": 0.5,                       # >= 1/3 simple, 1/4 continuous (Cl. 26.2.3.3)
        "top_ext_factor": TOP_EXT_HEAVY if (kind == "continuous" or w_LL > HEAVY_LL) else TOP_EXT_LIGHT,
    }
    if kind == "continuous":
        out["lx_clear_next"] = lxn
    out["crank_left"] = (_crank_fraction(left, restrained) * lx_eff) if left in ("D", "C") and kind != "cantilever" else None
    out["crank_right"] = (_crank_fraction(right, restrained) * lx_eff) if right in ("D", "C") and kind != "cantilever" else None
    out["top_extent"] = out["top_ext_factor"] * lx_eff
    # Cl. 26.2.3.4: bars past the point of inflection by max(d, 12 phi, ln/16)
    out["beyond_inflection"] = max(d, 12.0 * phi_t, lxn / 16.0)
    out["straight_into_support_ok"] = (bs - cover) >= out["Ld_third"] - 1e-9
    disc = res.get("discontinuous_edge_top") or {}
    out["disc_top"] = disc.get("short_span_bars_at_long_edges")
    return out


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def _arrow_dim(ax, x0, y0, x1, y1, text, off=(0, 0), fs=7.5, color=C_DIM, va="bottom", ha="center"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="<->", color=color, lw=0.8, shrinkA=0, shrinkB=0))
    ax.text((x0 + x1) / 2 + off[0], (y0 + y1) / 2 + off[1], text, fontsize=fs, color=color, ha=ha, va=va)


def _label(ax, x, y, text, color, dx=0.0, dy=0.0, fs=8.0, ha="left", va="center", weight="bold"):
    ax.annotate(text, xy=(x, y), xytext=(x + dx, y + dy), fontsize=fs, color=color, ha=ha, va=va,
                fontweight=weight,
                arrowprops=dict(arrowstyle="-", color=color, lw=0.7) if (dx or dy) else None)


def _bar_line(ax, pts, color, lw=2.3, ls="-", z=5):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=z)


def _section_1_1(ax, res: Dict[str, Any], g: Dict[str, Any]) -> None:
    """Longitudinal section along the main span (vertical scale exaggerated; bar levels are exact)."""
    L = g["lxn"]
    bs, D, cover = g["bs"], g["D"], g["cover"]
    pb, pt = g["phi_bot"], g["phi_top"]
    ve = min(6.0, max(1.0, 0.17 * L / D))
    y_bot = (cover + pb / 2.0) * ve
    y_top = (D - cover - pt / 2.0) * ve
    run = g["crank_run"]
    kind, left, right = g["kind"], g["left"], g["right"]
    H = D * ve

    # concrete: supports + slab
    ax.add_patch(Rectangle((-bs, -0.6 * H), bs, 1.6 * H, fc="#d8d4cb", ec=C_EDGE, lw=0.9, hatch="////", zorder=1))
    right_is_support = right != "F"
    if right_is_support:
        ax.add_patch(Rectangle((L, -0.6 * H), bs, 1.6 * H, fc="#d8d4cb", ec=C_EDGE, lw=0.9, hatch="////", zorder=1))
    x_end = L + (bs if right_is_support else 0.0)
    ax.add_patch(Rectangle((0, 0), L, H, fc=C_CONCRETE, ec=C_EDGE, lw=1.0, zorder=1))
    if kind == "continuous":                                       # stub of the next span
        stub = 0.28 * L
        ax.add_patch(Rectangle((L + bs, 0), stub, H, fc=C_CONCRETE, ec=C_EDGE, lw=1.0, zorder=1))
        ax.plot([L + bs + stub] * 2, [-0.05 * H, 1.05 * H], color=C_EDGE, lw=0.8, ls=(0, (5, 2)))
        x_end = L + bs + stub

    anchor = bs - cover                                             # straight bars stop at the support cover
    Ld3 = g["Ld_third"]

    # ---- bottom bars: P/2 straight (into both supports)
    xl_s = -anchor if left != "F" else 0.0
    xr_s = (L + anchor) if right_is_support else L
    _bar_line(ax, [(xl_s, y_bot), (xr_s, y_bot)], C_BOT)

    # ---- bottom bars: P/2 cranked at 45 degrees at each supported end (or at the fixed end of a cantilever)
    if kind != "cantilever":
        cl = g["crank_left"]
        # left end: bar leaves the bottom at x = cl, rises to the top over `run`, then runs over the support
        pts_left = [(-anchor, y_top), (max(cl - run, 0.0), y_top), (cl, y_bot)]
        _bar_line(ax, pts_left + [(L / 2.0, y_bot)], C_CRANK, ls="-")
        cr = g["crank_right"]
        x_right_end = (x_end - 0.02 * L) if kind == "continuous" else ((L + anchor) if right_is_support else L)
        pts_right = [(L - cr, y_bot), (L - cr + run, y_top), (x_right_end, y_top)]
        _bar_line(ax, [(L / 2.0, y_bot)] + pts_right, C_CRANK, ls="-")

    # ---- top steel
    top_ext = g["top_extent"]
    if kind == "continuous":
        # extra top bars over the continuous support: from -top_ext to the stub
        x0 = L - top_ext
        _bar_line(ax, [(x0, y_top - 0.12 * H), (L + bs + 0.26 * L, y_top - 0.12 * H)], C_TOP, lw=2.6)
        _label(ax, x0, y_top - 0.12 * H, f"Extra top bars  \u03c6{g['phi_top']} @ {g['s_bot']} (P/2)\n"
               f"extend {g['top_ext_factor']:.2f} lx = {top_ext:.0f} mm", C_TOP, dx=-0.12 * L, dy=0.75 * H, ha="right")
        _arrow_dim(ax, x0, -0.38 * H, L, -0.38 * H, f"{g['top_ext_factor']:.2f} lx = {top_ext:.0f}", va="top")
        _arrow_dim(ax, L, -0.38 * H, L + bs, -0.38 * H, "", va="top")
    # discontinuous-edge top steel of a restrained two-way slab (Module B)
    dt = g.get("disc_top")
    if dt and g["restrained"]:
        ext = dt["extent_mm"]
        for edge, xs, sgn in ((left, 0.0, 1), (right, L, -1)):
            if edge == "D":
                _bar_line(ax, [(xs - sgn * anchor, y_top - 0.12 * H), (xs + sgn * ext, y_top - 0.12 * H)], C_TOP, lw=2.6)
        _label(ax, ext, y_top - 0.12 * H, f"Edge top steel \u03c6{dt['phi']} @ {dt['spacing']}\n0.1 lx = {ext} mm",
               C_TOP, dx=0.08 * L, dy=0.65 * H)

    # ---- labels P and P/2
    p = f"\u03c6{pb} @ {g['s_bot']} c/c"
    _label(ax, 0.50 * L, y_bot, f"P : bottom main bars  {p}\n(P/2 straight  \u03c6{pb} @ {g['s_alt']}  +  P/2 cranked  \u03c6{pb} @ {g['s_alt']})",
           C_BOT, dx=0.0, dy=-0.55 * H, ha="center")
    _label(ax, 0.30 * L, y_bot, "P/2 straight", C_BOT, dx=0.0, dy=0.0, fs=7, va="bottom", weight="normal")
    if g["crank_left"] and left in ("D", "C"):
        _label(ax, g["crank_left"] - run / 2.0, (y_bot + y_top) / 2.0,
               f"P/2 cranked 45\u00b0\ncrank at {g['crank_left'] / g['lx_eff']:.2f} lx", C_CRANK,
               dx=0.06 * L, dy=0.55 * H, fs=7.5)
    if g["crank_right"] and right in ("D", "C") and kind != "cantilever":
        _label(ax, L - g["crank_right"] + run / 2.0, (y_bot + y_top) / 2.0,
               f"P/2 cranked 45\u00b0\ncrank at {g['crank_right'] / g['lx_eff']:.2f} lx", C_CRANK,
               dx=-0.06 * L, dy=0.55 * H, fs=7.5, ha="right")

    # ---- dimensions
    _arrow_dim(ax, 0, 2.05 * H, L, 2.05 * H, f"clear span l_xn = {L:.0f} mm   (effective l_x = {g['lx_eff']:.0f} mm)", va="bottom")
    _arrow_dim(ax, -bs, 2.05 * H, 0, 2.05 * H, f"{bs:.0f}", va="bottom", fs=7)
    xd = x_end + 0.03 * L
    _arrow_dim(ax, xd, 0, xd, H, "", color=C_DIM)
    ax.text(xd + 0.01 * L, H / 2, f"D = {D:.0f}", fontsize=8, rotation=90, va="center", color=C_DIM)
    _label(ax, -anchor, y_bot, f"straight bars \u2265 Ld/3 = {Ld3:.0f} mm into the support"
           + ("" if g["straight_into_support_ok"] else "  (support narrower: anchor with a bend)"),
           C_BOT, dx=0.0, dy=-1.15 * H, fs=7.5, ha="left")
    ax.text(-bs / 2, 1.2 * H, "support", fontsize=7, ha="center", color=C_DIM)
    ax.text(0.5 * L, 1.18 * H, f"clear cover {g['cover']:.0f} mm", fontsize=7, ha="right", color=C_DIM)
    ax.set_xlim(-bs * 1.6 - 0.25 * L, x_end + 0.12 * L)
    ax.set_ylim(-1.5 * H, 2.5 * H)
    ax.set_aspect("auto")
    ax.axis("off")
    ax.set_title("SECTION 1-1  (along the main span - vertical scale exaggerated)", fontsize=10, loc="left",
                 fontweight="bold")


def _section_1_1_cantilever(ax, res: Dict[str, Any], g: Dict[str, Any]) -> None:
    """Cantilever: fixed support on the left, free tip on the right, top bars anchored Ld into the support."""
    L = g["lxn"]
    bs, D, cover = g["bs"], g["D"], g["cover"]
    pt = g["phi_top"]
    ve = min(6.0, max(1.0, 0.17 * L / D))
    y_top = (D - cover - pt / 2.0) * ve
    H = D * ve
    Ld = g["Ld_top"]
    wall = max(bs, Ld * 1.05)
    ax.add_patch(Rectangle((-wall, -0.6 * H), wall, 1.6 * H, fc="#d8d4cb", ec=C_EDGE, lw=0.9, hatch="////", zorder=1))
    ax.add_patch(Rectangle((0, 0), L, H, fc=C_CONCRETE, ec=C_EDGE, lw=1.0, zorder=1))
    x_tip = L - cover
    _bar_line(ax, [(-Ld, y_top), (x_tip, y_top)], C_TOP, lw=2.8)
    dist = res.get("reinf_dist")
    if dist:
        y_d = y_top - (pt / 2.0 + dist["phi"] / 2.0) * ve
        ax.plot([0.04 * L], [y_d], "o", color=C_DIST, ms=4, zorder=6)
    _label(ax, 0.55 * L, y_top, f"P : top main bars  \u03c6{pt} @ {g['s_bot']} c/c\nfull length, anchored Ld = {Ld:.0f} mm into the support",
           C_TOP, dx=0.0, dy=-1.3 * H, ha="center")
    _arrow_dim(ax, -Ld, 1.3 * H, 0, 1.3 * H, f"Ld = {Ld:.0f}", va="bottom")
    _arrow_dim(ax, 0, 1.3 * H, L, 1.3 * H, f"cantilever l_xn = {L:.0f} mm  (l_x = {g['lx_eff']:.0f} mm)", va="bottom")
    xd = L + 0.03 * L
    _arrow_dim(ax, xd, 0, xd, H, "", color=C_DIM)
    ax.text(xd + 0.012 * L, H / 2, f"D = {D:.0f}", fontsize=8, rotation=90, va="center", color=C_DIM)
    ax.text(L, -0.35 * H, f"clear cover {cover:.0f} mm", fontsize=7, ha="right", color=C_DIM)
    ax.text(-wall / 2, -0.52 * H, "support", fontsize=7, ha="center", color=C_DIM)
    ax.set_xlim(-wall * 1.15, L * 1.12)
    ax.set_ylim(-1.0 * H, 2.4 * H)
    ax.axis("off")
    ax.set_title("SECTION 1-1  (cantilever - vertical scale exaggerated)", fontsize=10, loc="left", fontweight="bold")


def _section_2_2(ax, res: Dict[str, Any], g: Dict[str, Any]) -> None:
    """Cross-section of a 1 m strip, to scale: main bars as dots, distribution / long bars as lines."""
    D, cover = g["D"], g["cover"]
    W = 1000.0
    pb, pt = g["phi_bot"], g["phi_top"]
    ax.add_patch(Rectangle((0, 0), W, D, fc=C_CONCRETE, ec=C_EDGE, lw=1.0, zorder=1))
    cantilever = g["kind"] == "cantilever"
    main = res["reinf_short"] if not cantilever else None
    top = res.get("reinf_short_top")
    dist = res.get("reinf_dist") if g["module"] == "A" else (res.get("reinf_long") or None)
    long_phi = dist["phi"] if dist else 8

    def dots(s, phi, y, color):
        n = int(W // s)
        x0 = (W - (n - 1) * s) / 2.0 if n > 0 else W / 2.0
        for i in range(max(n, 1)):
            ax.add_patch(Circle((x0 + i * s, y), phi / 2.0, fc=color, ec="black", lw=0.5, zorder=6))
        return x0

    y_mt = D - cover - pt / 2.0
    if main:
        # layer order: main (short-span) bars at the bottom, long-direction / distribution bars above them
        y_main = cover + pb / 2.0
        dots(g["s_bot"], pb, y_main, C_BOT)
        if dist:
            y_l = cover + pb + long_phi / 2.0
            ax.plot([0.02 * W, 0.98 * W], [y_l, y_l], color=C_DIST, lw=max(1.5, long_phi * 0.45), zorder=5)
            ax.text(W * 0.5, y_l + 0.9 * long_phi + 4, "", fontsize=7)
        _label(ax, 0.20 * W, y_main, f"P  \u03c6{pb} @ {g['s_bot']}", C_BOT, dx=-0.14 * W, dy=-0.55 * D, ha="center")
        if dist:
            tag = "distribution" if g["module"] == "A" else "long-span (y) bars"
            _label(ax, 0.82 * W, cover + pb + long_phi / 2.0, f"{tag}  \u03c6{dist['phi']} @ {dist['spacing']}", C_DIST,
                   dx=0.18 * W, dy=-0.62 * D, ha="center")
    if top and not cantilever:
        dots(int(top["spacing"]), pt, y_mt, C_TOP)
        _label(ax, 0.55 * W, y_mt, f"top  \u03c6{pt} @ {int(top['spacing'])}", C_TOP, dx=0.0, dy=0.55 * D, ha="center")
    if cantilever:
        top = res.get("reinf_short_top")
        dots(int(top["spacing"]), pt, y_mt, C_TOP)
        _label(ax, 0.5 * W, y_mt, f"P  \u03c6{pt} @ {int(top['spacing'])} (top)", C_TOP, dx=0.0, dy=0.55 * D, ha="center")
        if dist:
            y_l = y_mt - pt / 2.0 - long_phi / 2.0
            ax.plot([0.02 * W, 0.98 * W], [y_l, y_l], color=C_DIST, lw=max(1.5, long_phi * 0.45), zorder=5)
            _label(ax, 0.8 * W, y_l, f"distribution \u03c6{dist['phi']} @ {dist['spacing']}", C_DIST, dx=0.1 * W,
                   dy=-0.6 * D, ha="center")
    _arrow_dim(ax, -40, 0, -40, D, "", color=C_DIM)
    ax.text(-60, D / 2, f"D = {D:.0f}", fontsize=8, rotation=90, ha="right", va="center", color=C_DIM)
    _arrow_dim(ax, 0, -0.35 * D, W, -0.35 * D, "1000 mm strip", va="top")
    ax.text(W + 25, cover / 2, f"cover {cover:.0f}", fontsize=7, color=C_DIM, va="center")
    ax.set_xlim(-0.16 * W, 1.18 * W)
    ax.set_ylim(-1.15 * D, 2.1 * D)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("SECTION 2-2  (across the span, to scale)", fontsize=10, loc="left", fontweight="bold")


def _plan(ax, res: Dict[str, Any], g: Dict[str, Any], inp: Dict[str, Any]) -> None:
    """Plan of the panel: main bars, distribution / long bars, cranked bars (dashed), torsion mesh, section cuts."""
    lx = g["lxn"]
    if g["module"] == "B":
        ly = float(inp.get("lyn") or lx * float(res.get("r") or 1.0))
    else:
        ly = float(inp.get("lyn") or 1.5 * lx)
        ly = min(ly, 1.5 * lx)
    ax.add_patch(Rectangle((0, 0), lx, ly, fc=C_CONCRETE, ec=C_EDGE, lw=1.4, zorder=1))
    kind = g["kind"]
    s = g["s_bot"]
    n_show = max(3, min(int(lx // s) + 1, 11))
    xs = [lx * (i + 0.5) / n_show for i in range(n_show)]
    for i, x in enumerate(xs):
        crank = (i % 2 == 1) and kind != "cantilever"
        ax.plot([x, x], [0.03 * ly, 0.97 * ly], color=C_CRANK if crank else (C_TOP if kind == "cantilever" else C_BOT),
                lw=1.6, ls="--" if crank else "-", zorder=3)
    # secondary direction
    if g["module"] == "B":
        yb = res["reinf_long"]
        n_y = max(3, min(int(ly // int(yb["spacing"])) + 1, 11))
        for i in range(n_y):
            y = ly * (i + 0.5) / n_y
            ax.plot([0.03 * lx, 0.97 * lx], [y, y], color=C_DIST, lw=1.2, zorder=2)
        ax.text(lx * 0.5, ly * 1.035, f"long-span bars \u03c6{yb['phi']} @ {int(yb['spacing'])}  (y)", fontsize=7.5,
                color=C_DIST, ha="center")
    else:
        d = res.get("reinf_dist")
        if d:
            n_y = 9
            for i in range(n_y):
                y = ly * (i + 0.5) / n_y
                ax.plot([0.03 * lx, 0.97 * lx], [y, y], color=C_DIST, lw=1.0, zorder=2)
            ax.text(lx * 0.5, ly * 1.035, f"distribution \u03c6{d['phi']} @ {d['spacing']}", fontsize=7.5, color=C_DIST, ha="center")
    # torsion mesh (Module B, restrained)
    tm = res.get("torsion_mesh")
    cfg = g.get("cfg")
    if g["module"] == "B" and tm and cfg:
        mesh = float(tm["mesh_zone_size_mm"])
        corners = {"s1l1": (0, 0, 1, 1), "s1l2": (lx, 0, -1, 1), "s2l1": (0, ly, 1, -1), "s2l2": (lx, ly, -1, -1)}
        for key, (cx, cy, sx, sy) in corners.items():
            f = torsion_corner_factor(cfg[key[:2]], cfg[key[2:]])
            if f == 0.0:
                continue
            col = C_TORS if f == 0.75 else "#e6b800"
            x0, y0 = (cx if sx > 0 else cx - mesh), (cy if sy > 0 else cy - mesh)
            ax.add_patch(Rectangle((x0, y0), mesh, mesh, fc=col, alpha=0.35, ec=col, lw=1.2, zorder=4, hatch="xx"))
        ax.text(lx * 0.5, -0.12 * ly, f"torsion mesh zones {tm['mesh_zone_mm']} mm (0.2 lx): "
                f"{'dark' if tm['corner_counts']['discontinuous'] else ''}"
                f"{' = 0.75 Ast,x' if tm['corner_counts']['discontinuous'] else ''}"
                f"{'; light = 0.375 Ast,x' if tm['corner_counts']['mixed'] else ''}", fontsize=7, color=C_TORS, ha="center")
    # edge condition markers (long edges = supports of the short-span bars)
    for edge, xx in ((g["left"], 0.0), (g["right"], lx)):
        if edge == "C":
            ax.plot([xx, xx], [0, ly], color="black", lw=3.2, zorder=6)
        elif edge == "F":
            ax.plot([xx, xx], [0, ly], color="#999", lw=1.2, ls=":", zorder=6)
    # section cuts
    ax.plot([-0.12 * lx, 1.12 * lx], [0.5 * ly] * 2, color="black", lw=1.0, ls="-.", zorder=7)
    ax.text(-0.13 * lx, 0.5 * ly, "1", fontsize=11, fontweight="bold", ha="right", va="center")
    ax.text(1.13 * lx, 0.5 * ly, "1", fontsize=11, fontweight="bold", ha="left", va="center")
    ax.plot([0.25 * lx] * 2, [-0.1 * ly, 1.1 * ly], color="black", lw=1.0, ls="-.", zorder=7)
    ax.text(0.25 * lx, -0.14 * ly, "2", fontsize=11, fontweight="bold", ha="center", va="top")
    ax.text(0.25 * lx, 1.14 * ly, "2", fontsize=11, fontweight="bold", ha="center", va="bottom")
    _arrow_dim(ax, 0, -0.04 * ly, lx, -0.04 * ly, f"{lx:.0f}", va="top", fs=7.5)
    _arrow_dim(ax, -0.04 * lx, 0, -0.04 * lx, ly, f"{ly:.0f}", va="center", fs=7.5, ha="right", off=(-0.09 * lx, 0))
    leg = [("solid blue", "straight bottom bars (P/2)", C_BOT, "-"), ("dashed violet", "cranked bars (P/2)", C_CRANK, "--")]
    if kind == "cantilever":
        leg = [("red", "top main bars", C_TOP, "-")]
    for i, (_, txt, col, ls) in enumerate(leg):
        ax.plot([0.02 * lx, 0.10 * lx], [-0.22 * ly - i * 0.06 * ly] * 2, color=col, ls=ls, lw=1.8)
        ax.text(0.12 * lx, -0.22 * ly - i * 0.06 * ly, txt, fontsize=7, va="center")
    ax.set_xlim(-0.28 * lx, 1.25 * lx)
    ax.set_ylim(-0.42 * ly, 1.25 * ly)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("PLAN", fontsize=10, loc="left", fontweight="bold")


def _notes_and_schedule(ax, res: Dict[str, Any], g: Dict[str, Any], inp: Dict[str, Any]) -> None:
    ax.axis("off")
    fck, fy = res["fck_used"], res.get("fy_used") or inp.get("fy") or 415
    rows: List[Tuple[str, str, str]] = []
    if g["kind"] == "cantilever":
        t = res["reinf_short_top"]
        rows.append(("P  top main", f"\u03c6{g['phi_top']} @ {int(t['spacing'])}", f"full length, anchored Ld = {g['Ld_top']:.0f} mm"))
    else:
        rows.append(("P  bottom main", f"\u03c6{g['phi_bot']} @ {g['s_bot']}",
                     f"P/2 straight (\u03c6{g['phi_bot']} @ {g['s_alt']}) + P/2 cranked 45\u00b0 (\u03c6{g['phi_bot']} @ {g['s_alt']})"))
        if res.get("reinf_short_top"):
            t = res["reinf_short_top"]
            rows.append(("Top over support", f"\u03c6{g['phi_top']} @ {int(t['spacing'])}",
                         f"P/2 from cranked bars + P/2 extra bars, {g['top_ext_factor']:.2f} lx = {g['top_extent']:.0f} mm"))
    if g["module"] == "A" and res.get("reinf_dist"):
        d = res["reinf_dist"]
        rows.append(("Distribution", f"\u03c6{d['phi']} @ {d['spacing']}", "Ast,min = 0.12 % (Fe 415/500) or 0.15 % (Fe 250) b D; s \u2264 min(5d, 450)"))
    if g["module"] == "B":
        yb = res["reinf_long"]
        rows.append(("Long-span bottom", f"\u03c6{yb['phi']} @ {int(yb['spacing'])}", "second layer, above the short-span bars"))
        dt = g.get("disc_top")
        if dt:
            rows.append(("Edge top steel", f"\u03c6{dt['phi']} @ {dt['spacing']}", f"0.1 lx = {dt['extent_mm']} mm at discontinuous edges"))
        tm = res.get("torsion_mesh") or {}
        for k in ("discontinuous", "mixed"):
            det = (tm.get("details") or {}).get(k)
            if det:
                rows.append((f"Torsion ({k})", f"\u03c6{det['phi']} @ {det['spacing']}", det["text"]))
    y = 0.98
    ax.text(0.0, y, "BAR SCHEDULE", fontsize=9.5, fontweight="bold", va="top")
    y -= 0.17
    for mark, dia, note in rows:
        ax.text(0.00, y, mark, fontsize=8, va="top", fontweight="bold")
        ax.text(0.16, y, dia, fontsize=8, va="top")
        ax.text(0.27, y, note, fontsize=7.6, va="top", color="#222")
        y -= 0.135
    cant = g["kind"] == "cantilever"
    notes = [
        f"Materials: M{fck}, Fe {fy}.  Overall depth D = {g['D']:.0f} mm, nominal cover {g['cover']:.0f} mm, d = {g['d']:.0f} mm.",
        f"IS 456 Cl. 26.2.3.1: bars extend beyond the theoretical cut-off by max(d, 12\u03c6) = {g['extension_beyond_cutoff']:.0f} mm.",
        f"IS 456 Cl. 26.2.3.1 (anchorage): top bars of the cantilever are anchored Ld = {g['Ld_top']:.0f} mm into the support; no curtailment is drawn."
        if cant else f"IS 456 Cl. 26.2.3.3: \u2265 1/3 (simple) / 1/4 (continuous) of the positive steel runs into the support (Ld/3 = {g['Ld_third']:.0f} mm; "
        f"50 % provided); anchorage check M1/V + L0 \u2265 Ld at simple supports (Ld = {g['Ld_bot']:.0f} mm).",
        None if cant else
        f"IS 456 Cl. 26.2.3.4: \u2265 1/3 of the negative steel extends beyond the point of inflection by max(d, 12\u03c6, ln/16) = {g['beyond_inflection']:.0f} mm.",
        "Detailing aid drawn from the design result; vertical scale of Section 1-1 is exaggerated. Dimensions in mm.",
    ]
    ytxt = 0.98
    for n in [n for n in notes if n]:
        ax.text(0.60, ytxt, "\u2022 " + n, fontsize=7.4, va="top", wrap=True, color="#222")
        ytxt -= 0.19 if len(n) > 105 else 0.13
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def build_detailing_figure(res: Dict[str, Any], inp: Optional[Dict[str, Any]] = None) -> Figure:
    """Compose Plan + Section 1-1 + Section 2-2 + schedule/notes on one sheet (A3-like landscape)."""
    g = curtailment_geometry(res, inp)
    inp = inp or {}
    fig = plt.figure(figsize=(16.5, 11.7))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.05, 1.0, 0.62], width_ratios=[1.0, 1.0], hspace=0.28, wspace=0.12,
                  left=0.03, right=0.985, top=0.93, bottom=0.03)
    ax_plan = fig.add_subplot(gs[0, 0])
    ax_22 = fig.add_subplot(gs[0, 1])
    ax_11 = fig.add_subplot(gs[1, :])
    ax_tx = fig.add_subplot(gs[2, :])
    _plan(ax_plan, res, g, inp)
    _section_2_2(ax_22, res, g)
    if g["kind"] == "cantilever":
        _section_1_1_cantilever(ax_11, res, g)
    else:
        _section_1_1(ax_11, res, g)
    _notes_and_schedule(ax_tx, res, g, inp)
    fig.suptitle(f"REINFORCEMENT DETAILING \u2014 {res.get('classification', '')}   |   IS 456:2000 / SP 34",
                 fontsize=12.5, fontweight="bold", x=0.03, ha="left")
    return fig


def detailing_image_bytes(res: Dict[str, Any], inp: Optional[Dict[str, Any]] = None, fmt: str = "png",
                          dpi: int = 200) -> bytes:
    """Render the sheet to PNG or JPG bytes (the figure is closed afterwards)."""
    fmt = fmt.lower().lstrip(".")
    if fmt not in ("png", "jpg", "jpeg"):
        raise ValueError("fmt must be 'png' or 'jpg'.")
    fig = build_detailing_figure(res, inp)
    buf = io.BytesIO()
    try:
        if fmt == "png":
            fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
        else:
            fig.savefig(buf, format="jpeg", dpi=dpi, facecolor="white", pil_kwargs={"quality": 92})
    finally:
        plt.close(fig)
    return buf.getvalue()


def save_detailing(res: Dict[str, Any], inp: Optional[Dict[str, Any]] = None, base_path: str = "slab_detailing",
                   dpi: int = 200) -> Dict[str, str]:
    """Write ``<base_path>.png`` and ``<base_path>.jpg``; returns the two paths."""
    base = os.path.splitext(base_path)[0]
    paths = {}
    for ext, fmt in (("png", "png"), ("jpg", "jpg")):
        path = f"{base}.{ext}"
        with open(path, "wb") as fh:
            fh.write(detailing_image_bytes(res, inp, fmt, dpi))
        paths[ext] = path
    return paths


if __name__ == "__main__":     # quick manual demo: python drawing.py
    from slab_engine import SUPPORT_TWO_EDGES, run_slab_design

    demo_in = dict(support_type=SUPPORT_TWO_EDGES, boundary_type="Continuous", n_spans=4, lxn=3500, lyn=9000, bs=230,
                   w_LL=3.0, w_FF=1.0, exposure="Moderate", fck="Auto", fy="Auto")
    demo = run_slab_design(demo_in)
    print(save_detailing(demo, demo_in, "demo_detailing"))
