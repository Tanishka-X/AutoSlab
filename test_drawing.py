"""Tests for drawing.py: curtailment geometry (pure numbers) and rendering of every supported case."""
import io
import random

import pytest

import drawing as dw
import slab_engine as e
import tables as t

BASE = dict(bs=230, w_LL=3.0, w_FF=1.0, exposure="Moderate", fck="Auto", fy="Auto")


def _case(kind):
    if kind == "ss":
        return dict(BASE, support_type=e.SUPPORT_TWO_EDGES, boundary_type="Simply Supported", lxn=4000, lyn=9000)
    if kind == "cont":
        return dict(BASE, support_type=e.SUPPORT_TWO_EDGES, boundary_type="Continuous", n_spans=4, lxn=3500, lyn=9000)
    if kind == "cant":
        return dict(BASE, support_type=e.SUPPORT_TWO_EDGES, boundary_type="Cantilever", lxn=1500, lyn=6000)
    return dict(BASE, support_type=e.SUPPORT_WALL, boundary_type=list(t.PANEL_BOUNDARIES)[kind], lxn=4000, lyn=5000,
                corner_restrained=True)


def test_geometry_simple_slab_uses_0_10_lx_cranks_and_ld_third():
    inp = _case("ss")
    res = e.run_slab_design(inp)
    g = dw.curtailment_geometry(res, inp)
    assert g["crank_left"] == pytest.approx(0.10 * g["lx_eff"]) == pytest.approx(g["crank_right"])
    assert g["Ld_third"] == pytest.approx(t.get_ld_over_phi(res["fy_used"], res["fck_used"]) * g["phi_bot"] / 3.0)
    assert g["s_alt"] == 2 * g["s_bot"] and g["extension_beyond_cutoff"] == max(g["d"], 12 * g["phi_bot"])
    assert g["beyond_inflection"] == max(g["d"], 12 * g["phi_top"], g["lxn"] / 16.0)


def test_geometry_continuous_edge_crank_and_top_extension():
    inp = _case("cont")
    res = e.run_slab_design(inp)
    g = dw.curtailment_geometry(res, inp)
    assert g["crank_right"] == pytest.approx(dw.CRANK_CONTINUOUS * g["lx_eff"])
    assert g["crank_left"] == pytest.approx(0.10 * g["lx_eff"])
    assert g["top_ext_factor"] == 0.30 and g["top_extent"] == pytest.approx(0.30 * g["lx_eff"])
    inp["boundary_type"] = "Simply Supported"
    inp["w_LL"] = 5.0
    assert dw.curtailment_geometry(e.run_slab_design(inp), inp)["top_ext_factor"] == 0.30   # heavy live load
    inp["w_LL"] = 2.0
    assert dw.curtailment_geometry(e.run_slab_design(inp), inp)["top_ext_factor"] == 0.25


def test_geometry_restrained_discontinuous_edge_uses_0_15_lx():
    inp = _case(3)                         # Type 4: two adjacent discontinuous edges, corners restrained
    res = e.run_slab_design(inp)
    g = dw.curtailment_geometry(res, inp)
    assert g["restrained"] and g["crank_left"] == pytest.approx(0.15 * g["lx_eff"])


def test_cantilever_anchorage_equals_engine_value():
    inp = _case("cant")
    res = e.run_slab_design(inp)
    g = dw.curtailment_geometry(res, inp)
    assert g["kind"] == "cantilever" and g["Ld_top"] <= res["anchorage_Ld_mm"] + 1e-9
    assert g["crank_left"] is None


@pytest.mark.parametrize("kind", ["ss", "cont", "cant", 0, 3, 5])
def test_renders_png_and_jpg(kind, tmp_path):
    inp = _case(kind)
    res = e.run_slab_design(inp)
    assert dw.can_draw(res)
    paths = dw.save_detailing(res, inp, str(tmp_path / "d"), dpi=60)
    for ext, magic in (("png", b"\x89PNG"), ("jpg", b"\xff\xd8")):
        data = open(paths[ext], "rb").read()
        assert data.startswith(magic) and len(data) > 10_000
    from PIL import Image
    assert Image.open(io.BytesIO(dw.detailing_image_bytes(res, inp, "png", dpi=60))).size[0] > 500


def test_not_drawable_results_are_rejected_and_random_sweep_renders():
    assert not dw.can_draw({"status": "FAIL"}) and not dw.can_draw({"status": "PASS", "module": "C"})
    with pytest.raises(ValueError):
        dw.curtailment_geometry({"status": "FAIL"})
    import test_validation as tv
    rng = random.Random(11)
    n = 0
    for _ in range(300):
        inp = tv._random_input(rng)
        res = e.run_slab_design(inp)
        if dw.can_draw(res):
            dw.detailing_image_bytes(res, inp, "png", dpi=30)
            n += 1
        if n >= 25:
            break
    assert n >= 15
