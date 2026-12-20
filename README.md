# Automated RC Slab Design Dashboard

IS 456:2000 slab design (rule set v2.0, after Pillai & Menon, *Reinforced Concrete Design*, 2nd Ed.).

| File | Role |
|---|---|
| `tables.py` | IS 456 lookup tables (exposure, kt, tau_c, Table 26/27, DDM data) and self-checks |
| `slab_engine.py` | Design engine: Module A (one-way), B (two-way), C (flat plate / flat slab) |
| `report.py` | Formats engine results: reinforcement table, audit ratios, step-by-step calculations, downloadable report |
| `app.py` | Streamlit dashboard |
| `test_validation.py` | Accuracy audit and textbook benchmarks (`pytest -q` or `python test_validation.py`) |

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
python -m pytest -q test_validation.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository (all files at the repository root).
2. On share.streamlit.io choose **New app**, select the repository and branch, set the main file to `app.py`, and deploy.

Preliminary design aid only: results must be checked and approved by a qualified structural engineer.
