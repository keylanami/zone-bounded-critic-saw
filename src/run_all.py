"""
Run every ZB-CRITIC-SAW experiment and write all tables and figures.

Usage
-----
    python run_all.py                 # full run: 10,000 Monte Carlo draws, 5,000 bootstrap resamples
    python run_all.py --quick         # fast check: 1,000 draws, 500 resamples
    python run_all.py --no-figures    # tables only

Outputs
-------
outputs/tables/*.csv        one CSV per table (full precision)
outputs/results_all.xlsx    the same tables, one sheet each, plus an index sheet
outputs/figures/*.png|pdf   figures (PNG 600 dpi + vector PDF)
outputs/run_log.json        versions, settings and the SHA-256 of the input data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import scipy                  # noqa: E402
import matplotlib             # noqa: E402

import experiments as E       # noqa: E402
import methods as M           # noqa: E402

TABLE_TITLES = {
    "E0_decision_matrix": "Decision matrix (9 cities x 3 criteria) with zone bounds",
    "E0_criteria_summary": "Descriptive statistics of the criteria",
    "E0_criteria_correlation": "Correlation between raw criteria",
    "E1_weights": "Weights by method and scenario",
    "E1_scores_long": "SAW scores and ranks (long format)",
    "E1_scores_wide": "SAW scores and ranks (wide format)",
    "E1_critic_components": "CRITIC components (sigma, correlations, conflict, information)",
    "E1_entropy_components": "Entropy components (e, d)",
    "E2_rank_agreement": "Rank agreement between weighting methods",
    "E3_loo_trials": "Leave-one-out trials",
    "E3_loo_summary": "Leave-one-out summary",
    "E4_sensitivity_grid": "Weight sensitivity (+-10/20/30%)",
    "E4_sensitivity_critical": "Smallest weight change that alters the ranking",
    "E5_mc_summary": "Monte Carlo summary",
    "E5_mc_rank_acceptability": "Monte Carlo rank acceptability (probability of each rank)",
    "E5_mc_weights": "Monte Carlo weight intervals",
    "E5_mc_fare_bands": "Monte Carlo F2 fare and rank bands",
    "E6_bootstrap_weights": "Bootstrap 95% intervals of the weights",
    "O3_rule_criteria": "Pre-specified stability rule (criteria)",
    "O3_rule_verdict": "Pre-specified stability rule (verdict)",
    "E7_polarity_by_city": "Ranks under both polarity scenarios",
    "E7_polarity_summary": "Polarity effect vs method effect",
    "E8_normalization": "Normalisation sensitivity",
    "E9_topsis_vs_saw": "SAW vs TOPSIS with the same weights",
    "E9_topsis_paper1": "TOPSIS reproduction of paper 1",
    "E10_ahp": "AHP weights and consistency (paper 1)",
    "E10_paper1_reproduction": "SAW reproduction of paper 1",
    "E10_paper1_fares": "Paper-1 fare tables and zone compliance",
    "E10_corrections_ablation": "Paper-1 data corrections, step by step",
    "E10_new_protocol_5cities": "New protocol on the five paper-1 cities",
    "E11_fares": "Fares by protocol (P1, F1, F2)",
    "E11_compliance": "Regulatory compliance by protocol",
    "E11_f2_loo_range": "F2 fare range under leave-one-out",
    "E12_validation": "Independent validation indicators (descriptive)",
    "E12_tomtom_context": "Density vs TomTom congestion (5 cities)",
    "E12_tomtom_values": "TomTom values for the 5 covered cities",
    "E13_palembang": "Sensitivity to the Palembang density value",
    "WE_worked_example_steps": "Worked example, Bandung, scenario A (steps)",
    "WE_worked_example_result": "Worked example, Bandung, scenario A (result)",
}


def sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def write_excel(tables: dict, path: str) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        index = pd.DataFrame({"sheet": list(tables.keys()),
                              "content": [TABLE_TITLES.get(k, k) for k in tables.keys()],
                              "rows": [len(v) for v in tables.values()]})
        index.to_excel(xw, sheet_name="Index", index=False)
        for name, df in tables.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
        wb = xw.book
        head = Font(name="Arial", bold=True, color="FFFFFF")
        fill = PatternFill("solid", fgColor="1C5CAB")
        body = Font(name="Arial", size=10)
        for ws in wb.worksheets:
            for row in ws.iter_rows():
                for cell in row:
                    cell.font = body
                    if isinstance(cell.value, float):
                        cell.number_format = "0.0000"
            for cell in ws[1]:
                cell.font = head
                cell.fill = fill
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            for col in range(1, ws.max_column + 1):
                letter = get_column_letter(col)
                width = max(len(str(c.value)) if c.value is not None else 0 for c in ws[letter][:60])
                ws.column_dimensions[letter].width = min(max(10, width + 2), 60)
            ws.freeze_panes = "A2"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(HERE, "data", "data_v3.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mc", type=int, default=10000)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    if args.quick:
        args.mc, args.boot = 1000, 500

    t0 = time.time()
    data_dir = os.path.dirname(args.data)
    ds = E.load_dataset(args.data)
    s0o = pd.read_csv(os.path.join(data_dir, "s0_paper1_original.csv"))
    s0c = pd.read_csv(os.path.join(data_dir, "s0_paper1_corrected.csv"))
    ctx = pd.read_csv(os.path.join(data_dir, "context_indicators.csv"))

    tables = {}
    tables.update(E.e0_description(ds))
    tables.update(E.e1_baseline(ds))
    tables.update(E.e2_agreement(ds))
    loo = E.e3_loo(ds)
    tables.update(loo)
    tables.update(E.e4_weight_sensitivity(ds))
    mc = E.e5_monte_carlo(ds, n_iter=args.mc, seed=args.seed)
    tables.update(mc)
    boot = E.e6_bootstrap(ds, n_boot=args.boot, seed=args.seed)
    tables.update(boot)
    tables.update(E.o3_rule(loo["E3_loo_summary"], mc["E5_mc_summary"], boot["E6_bootstrap_weights"]))
    tables.update(E.e7_polarity(ds))
    tables.update(E.e8_normalization(ds))
    tables.update(E.e9_topsis(ds, s0o))
    tables.update(E.e10_s0(ds, s0o, s0c))
    tables.update(E.e11_fares(ds))
    tables.update(E.e12_validation(ds, ctx))
    tables.update(E.e13_palembang(ds))
    tables.update(E.worked_example(ds))

    tdir = os.path.join(args.out, "tables")
    os.makedirs(tdir, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(os.path.join(tdir, f"{name}.csv"), index=False)
    write_excel(tables, os.path.join(args.out, "results_all.xlsx"))

    if not args.no_figures:
        import figures
        figures.make_all(tables, ds, os.path.join(args.out, "figures"))

    log = {
        "package_version": M.__version__,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
        "seed": args.seed, "monte_carlo_draws": args.mc, "bootstrap_resamples": args.boot,
        "monte_carlo_eps_pct": [5, 10], "primary_scenario": E.PRIMARY_SCENARIO,
        "data_file": os.path.relpath(args.data, HERE), "data_sha256": sha256(args.data),
        "tables_written": len(tables), "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "run_log.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2)
    print(json.dumps(log, indent=2))
    return tables


if __name__ == "__main__":
    main()
