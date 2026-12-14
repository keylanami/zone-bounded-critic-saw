"""
ZB-CRITIC-SAW - validation experiments E0-E13.

Each function returns pandas DataFrames; ``run_all`` (in run_all.py) writes
them to outputs/tables and outputs/results_all.xlsx.

Experiment map (same codes as the work plan):
E0  data description and criteria correlations
E1  baseline weights, scores and ranks (CRITIC, Entropy, Equal, Combined; scenarios A and B)
E2  rank agreement between weighting methods
E3  leave-one-out (weights and normalisation recomputed on n-1 cities)
E4  weight sensitivity (+-10/20/30 %) and critical perturbation
E5  Monte Carlo perturbation of the inputs (+-5 % and +-10 %)
E6  bootstrap of alternatives (weight uncertainty with n = 9)
O3  pre-specified rule to call one weighting method more stable
E7  criterion-polarity test (density as benefit vs cost)
E8  normalisation sensitivity (CRITIC and Entropy variants)
E9  cross-check with TOPSIS
E10 replication of the paper-1 AHP-SAW protocol (S0) and correction ablation
E11 score-to-fare protocols and regulatory compliance
E12 independent validation indicators (descriptive)
E13 sensitivity to the open Palembang density value
WE  worked example (Bandung, scenario A)
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import methods as M

CRITERIA = ["C1", "C2", "C3"]
CRITERIA_LABEL = {"C1": "UMK 2026", "C2": "Population density", "C3": "Poverty rate"}
DATA_COLUMNS = {"C1": "C1_umk2026_idr_month", "C2": "C2_density_persons_km2", "C3": "C3_poverty_pct"}
SCENARIOS = {"A": np.array([True, True, False]), "B": np.array([True, False, False])}
SCENARIO_LABEL = {"A": "A: density = benefit", "B": "B: density = cost"}
PRIMARY_SCENARIO = "A"
METHODS = list(M.WEIGHTING_METHODS)
COMPARED = ("CRITIC", "Entropy")
REFERENCE_CITY = "Bandung"      # paper-1 protocol reference
REFERENCE_FARE = 8000.0


@dataclass
class Dataset:
    df: pd.DataFrame
    X: np.ndarray
    codes: np.ndarray
    cities: np.ndarray
    zmin: np.ndarray
    zmax: np.ndarray
    zone: np.ndarray


def load_dataset(path: str) -> Dataset:
    df = pd.read_csv(path)
    X = df[[DATA_COLUMNS[c] for c in CRITERIA]].to_numpy(float)
    M.validate_matrix(X, SCENARIOS["A"])
    return Dataset(df=df, X=X, codes=df["code"].to_numpy(), cities=df["city"].to_numpy(),
                   zmin=df["zone_min_fare_idr"].to_numpy(float), zmax=df["zone_max_fare_idr"].to_numpy(float),
                   zone=df["zone"].to_numpy())


def _wcols(w) -> dict:
    return {f"w_{c}": float(v) for c, v in zip(CRITERIA, w)}


# ---------------------------------------------------------------------------
# E0 data description
# ---------------------------------------------------------------------------
def e0_description(ds: Dataset) -> dict:
    X = ds.X
    desc = pd.DataFrame({
        "criterion": CRITERIA,
        "label": [CRITERIA_LABEL[c] for c in CRITERIA],
        "unit": ["IDR/month", "persons/km2", "% of population"],
        "polarity_A": ["benefit", "benefit", "cost"],
        "polarity_B": ["benefit", "cost", "cost"],
        "min": X.min(axis=0), "max": X.max(axis=0), "mean": X.mean(axis=0),
        "sd_population": X.std(axis=0, ddof=0),
        "cv": X.std(axis=0, ddof=0) / X.mean(axis=0),
        "max_over_min": X.max(axis=0) / X.min(axis=0),
        "city_min": [ds.cities[i] for i in X.argmin(axis=0)],
        "city_max": [ds.cities[i] for i in X.argmax(axis=0)],
    })
    rows = []
    for a, b in combinations(range(3), 2):
        rows.append({"pair": f"{CRITERIA[a]}-{CRITERIA[b]}",
                     "pearson_raw": float(np.corrcoef(X[:, a], X[:, b])[0, 1]),
                     "spearman_raw": M.spearman(X[:, a], X[:, b])})
    corr = pd.DataFrame(rows)
    matrix = ds.df[["code", "city", "province", "zone", DATA_COLUMNS["C1"], DATA_COLUMNS["C2"],
                    DATA_COLUMNS["C3"], "C2_year", "geographic_level", "zone_min_fare_idr", "zone_max_fare_idr"]].copy()
    return {"E0_decision_matrix": matrix, "E0_criteria_summary": desc, "E0_criteria_correlation": corr}


# ---------------------------------------------------------------------------
# E1 baseline
# ---------------------------------------------------------------------------
def baseline(ds: Dataset) -> dict:
    """{scenario: {method: pipeline-result}} for the full sample."""
    return {s: {m: M.run_pipeline(ds.X, b, m) for m in METHODS} for s, b in SCENARIOS.items()}


def e1_baseline(ds: Dataset) -> dict:
    base = baseline(ds)
    w_rows, v_rows = [], []
    for s in SCENARIOS:
        for m in METHODS:
            r = base[s][m]
            w_rows.append({"scenario": s, "method": m, **_wcols(r["w"])})
            for i in range(len(ds.cities)):
                v_rows.append({"scenario": s, "method": m, "code": ds.codes[i], "city": ds.cities[i],
                               "V": float(r["V"][i]), "rank": int(r["rank"][i])})
    scores = pd.DataFrame(v_rows)
    wide = scores.pivot_table(index=["code", "city"], columns=["scenario", "method"], values=["V", "rank"])
    wide.columns = [f"{s}_{m}_{q}" for q, s, m in wide.columns]
    wide = wide.reset_index()
    order = ["code", "city"] + [f"{s}_{m}_{q}" for s in SCENARIOS for m in METHODS for q in ("V", "rank")]
    wide = wide[order]

    crit_rows, ent_rows = [], []
    for s, b in SCENARIOS.items():
        w, det = M.critic_weights(ds.X, b, details=True)
        for j, c in enumerate(CRITERIA):
            crit_rows.append({"scenario": s, "criterion": c, "mean_z": det["mean"][j], "sigma": det["sigma"][j],
                              "rho_C1": det["corr"][j, 0], "rho_C2": det["corr"][j, 1], "rho_C3": det["corr"][j, 2],
                              "D_conflict": det["D"][j], "I_information": det["I"][j], "w_CRITIC": w[j]})
        w, det = M.entropy_weights(ds.X, b, details=True)
        for j, c in enumerate(CRITERIA):
            ent_rows.append({"scenario": s, "criterion": c, "entropy_e": det["e"][j], "diversification_d": det["d"][j],
                             "w_Entropy": w[j]})
    return {"E1_weights": pd.DataFrame(w_rows), "E1_scores_long": scores, "E1_scores_wide": wide,
            "E1_critic_components": pd.DataFrame(crit_rows), "E1_entropy_components": pd.DataFrame(ent_rows)}


# ---------------------------------------------------------------------------
# E2 rank agreement
# ---------------------------------------------------------------------------
def e2_agreement(ds: Dataset) -> dict:
    base = baseline(ds)
    rows = []
    for s in SCENARIOS:
        for m1, m2 in combinations(METHODS, 2):
            r1, r2 = base[s][m1]["rank"], base[s][m2]["rank"]
            top3_1 = set(ds.cities[np.argsort(r1)[:3]])
            top3_2 = set(ds.cities[np.argsort(r2)[:3]])
            rows.append({"scenario": s, "method_1": m1, "method_2": m2,
                         "spearman": M.spearman(r1, r2), "kendall_tau_b": M.kendall(r1, r2),
                         "mean_abs_rank_diff": float(np.mean(np.abs(r1 - r2))),
                         "max_abs_rank_diff": int(np.max(np.abs(r1 - r2))),
                         "discordant_pairs_of_36": M.discordant_pairs(r1, r2),
                         "same_top": bool(np.argmin(r1) == np.argmin(r2)),
                         "top3_overlap": len(top3_1 & top3_2),
                         "weight_L1_distance": float(np.abs(base[s][m1]["w"] - base[s][m2]["w"]).sum())})
    return {"E2_rank_agreement": pd.DataFrame(rows)}


# ---------------------------------------------------------------------------
# E3 leave-one-out
# ---------------------------------------------------------------------------
def e3_loo(ds: Dataset) -> dict:
    n = len(ds.cities)
    trials = []
    for s, b in SCENARIOS.items():
        for m in METHODS:
            full = M.run_pipeline(ds.X, b, m)
            full_top = int(np.argmin(full["rank"]))
            for k in range(n):
                keep = np.arange(n) != k
                sub = M.run_pipeline(ds.X[keep], b, m)
                ref = M.rank_desc(full["V"][keep])
                shift = np.abs(sub["rank"] - ref)
                present = k != full_top
                top_sub = ds.cities[keep][int(np.argmin(sub["rank"]))]
                trials.append({
                    "scenario": s, "method": m, "excluded_city": ds.cities[k], **_wcols(sub["w"]),
                    "top_city": top_sub, "full_sample_top": ds.cities[full_top],
                    "full_top_present": present,
                    "winner_retained": (top_sub == ds.cities[full_top]) if present else np.nan,
                    "spearman_vs_full": M.spearman(sub["rank"], ref),
                    "mean_abs_rank_shift": float(shift.mean()), "max_abs_rank_shift": int(shift.max()),
                    "discordant_pairs_of_28": M.discordant_pairs(sub["rank"], ref),
                })
    tr = pd.DataFrame(trials)
    rows = []
    for (s, m), g in tr.groupby(["scenario", "method"], sort=False):
        present = g[g["full_top_present"]]
        row = {"scenario": s, "method": m,
               "full_sample_top": g["full_sample_top"].iloc[0],
               "trials_with_top_present": int(len(present)),
               "winner_retained": int(present["winner_retained"].sum()),
               "distinct_winners": int(g["top_city"].nunique()),
               "mean_spearman": float(g["spearman_vs_full"].mean()),
               "min_spearman": float(g["spearman_vs_full"].min()),
               "mean_abs_rank_shift": float(g["mean_abs_rank_shift"].mean()),
               "max_abs_rank_shift": int(g["max_abs_rank_shift"].max()),
               "total_discordant_pairs": int(g["discordant_pairs_of_28"].sum())}
        for c in CRITERIA:
            row[f"w_{c}_min"] = float(g[f"w_{c}"].min())
            row[f"w_{c}_max"] = float(g[f"w_{c}"].max())
        rows.append(row)
    return {"E3_loo_trials": tr, "E3_loo_summary": pd.DataFrame(rows)}


# ---------------------------------------------------------------------------
# E4 weight sensitivity
# ---------------------------------------------------------------------------
def _perturb(w, j, delta):
    w2 = np.array(w, float)
    w2[j] = w2[j] * (1.0 + delta)
    return w2 / w2.sum()


def e4_weight_sensitivity(ds: Dataset, deltas=(-0.30, -0.20, -0.10, 0.10, 0.20, 0.30)) -> dict:
    base = baseline(ds)
    grid_rows, crit_rows = [], []
    for s, b in SCENARIOS.items():
        R = M.saw_normalize(ds.X, b)
        for m in COMPARED:
            w0, r0 = base[s][m]["w"], base[s][m]["rank"]
            top0 = int(np.argmin(r0))
            for j, c in enumerate(CRITERIA):
                for d in deltas:
                    w = _perturb(w0, j, d)
                    r = M.rank_desc(R @ w)
                    grid_rows.append({"scenario": s, "method": m, "criterion": c, "delta_pct": round(100 * d),
                                      **_wcols(w), "max_abs_rank_shift": int(np.max(np.abs(r - r0))),
                                      "cities_moved": int(np.sum(r != r0)), "top_changed": bool(np.argmin(r) != top0),
                                      "spearman_vs_base": M.spearman(r, r0)})
                for sign, limit in ((-1, 0.995), (1, 3.0)):
                    any_change, top_change = None, None
                    for d in np.arange(0.005, limit + 1e-9, 0.005):
                        r = M.rank_desc(R @ _perturb(w0, j, sign * d))
                        if any_change is None and np.any(r != r0):
                            any_change = round(100 * sign * d, 1)
                        if top_change is None and np.argmin(r) != top0:
                            top_change = round(100 * sign * d, 1)
                        if any_change is not None and top_change is not None:
                            break
                    crit_rows.append({"scenario": s, "method": m, "criterion": c,
                                      "direction": "decrease" if sign < 0 else "increase",
                                      "searched_up_to_pct": round(100 * sign * limit, 1),
                                      "first_rank_change_pct": any_change, "first_top_change_pct": top_change})
    return {"E4_sensitivity_grid": pd.DataFrame(grid_rows), "E4_sensitivity_critical": pd.DataFrame(crit_rows)}


# ---------------------------------------------------------------------------
# E5 Monte Carlo input perturbation
# ---------------------------------------------------------------------------
def e5_monte_carlo(ds: Dataset, eps_list=(0.05, 0.10), n_iter: int = 10000, seed: int = 42) -> dict:
    n, m = ds.X.shape
    base = baseline(ds)
    rng = np.random.default_rng(seed)
    sum_rows, acc_rows, w_rows, fare_rows = [], [], [], []
    for eps in eps_list:
        U = rng.uniform(1.0 - eps, 1.0 + eps, size=(n_iter, n, m))   # common random numbers
        Xs = ds.X[None, :, :] * U
        for s, b in SCENARIOS.items():
            R = M.saw_normalize_batch(Xs, b)
            for meth in METHODS:
                W = M.weights_batch(Xs, b, meth)
                V = np.einsum("nij,nj->ni", R, W)
                Rk = M.ranks_batch(V)
                r0 = base[s][meth]["rank"]
                top0 = int(np.argmin(r0))
                d2 = ((Rk - r0[None, :]) ** 2).sum(axis=1)
                rho = 1.0 - 6.0 * d2 / (n * (n ** 2 - 1))
                F2 = ds.zmin + (ds.zmax - ds.zmin) * (V - V.min(axis=1, keepdims=True)) / (
                    V.max(axis=1, keepdims=True) - V.min(axis=1, keepdims=True))
                F1 = ds.zmin * V / V.mean(axis=1, keepdims=True)
                f1_out = ((F1 < ds.zmin - 0.5) | (F1 > ds.zmax + 0.5)).sum(axis=1)
                sum_rows.append({
                    "eps_pct": round(100 * eps), "scenario": s, "method": meth, "iterations": n_iter,
                    "top_city": ds.cities[top0], "p_top_retained": float(np.mean(Rk[:, top0] == 1)),
                    "mean_abs_rank_shift": float(np.mean(np.abs(Rk - r0[None, :]))),
                    "p_ranking_identical": float(np.mean(np.all(Rk == r0[None, :], axis=1))),
                    "spearman_mean": float(rho.mean()), "spearman_p2_5": float(np.percentile(rho, 2.5)),
                    "spearman_p97_5": float(np.percentile(rho, 97.5)),
                    "F1_mean_out_of_range": float(f1_out.mean()),
                })
                for i in range(n):
                    for k in range(1, n + 1):
                        acc_rows.append({"eps_pct": round(100 * eps), "scenario": s, "method": meth,
                                         "city": ds.cities[i], "rank": k,
                                         "probability": float(np.mean(Rk[:, i] == k))})
                    fare_rows.append({"eps_pct": round(100 * eps), "scenario": s, "method": meth,
                                      "city": ds.cities[i], "zone": ds.zone[i],
                                      "F2_p2_5": float(np.percentile(F2[:, i], 2.5)),
                                      "F2_p50": float(np.percentile(F2[:, i], 50)),
                                      "F2_p97_5": float(np.percentile(F2[:, i], 97.5)),
                                      "rank_p2_5": float(np.percentile(Rk[:, i], 2.5)),
                                      "rank_median": float(np.median(Rk[:, i])),
                                      "rank_p97_5": float(np.percentile(Rk[:, i], 97.5))})
                for j, c in enumerate(CRITERIA):
                    w_rows.append({"eps_pct": round(100 * eps), "scenario": s, "method": meth, "criterion": c,
                                   "w_base": float(base[s][meth]["w"][j]),
                                   "w_p2_5": float(np.percentile(W[:, j], 2.5)),
                                   "w_p50": float(np.percentile(W[:, j], 50)),
                                   "w_p97_5": float(np.percentile(W[:, j], 97.5))})
    return {"E5_mc_summary": pd.DataFrame(sum_rows), "E5_mc_rank_acceptability": pd.DataFrame(acc_rows),
            "E5_mc_weights": pd.DataFrame(w_rows), "E5_mc_fare_bands": pd.DataFrame(fare_rows)}


# ---------------------------------------------------------------------------
# E6 bootstrap of alternatives
# ---------------------------------------------------------------------------
def e6_bootstrap(ds: Dataset, n_boot: int = 5000, seed: int = 42) -> dict:
    n, m = ds.X.shape
    rng = np.random.default_rng([seed, 6])
    idx = rng.integers(0, n, size=(n_boot, n))
    Xs = ds.X[idx]
    valid = ~np.isclose(Xs.max(axis=1), Xs.min(axis=1)).any(axis=1)
    Xs = Xs[valid]
    base = baseline(ds)
    rows = []
    for s, b in SCENARIOS.items():
        for meth in ("CRITIC", "Entropy", "Combined"):
            W = M.weights_batch(Xs, b, meth)
            top = W.argmax(axis=1)
            for j, c in enumerate(CRITERIA):
                lo, med, hi = np.percentile(W[:, j], [2.5, 50, 97.5])
                rows.append({"scenario": s, "method": meth, "criterion": c,
                             "w_full_sample": float(base[s][meth]["w"][j]),
                             "w_p2_5": float(lo), "w_p50": float(med), "w_p97_5": float(hi),
                             "ci_width": float(hi - lo),
                             "p_largest_weight": float(np.mean(top == j)),
                             "valid_resamples": int(valid.sum()), "requested_resamples": n_boot})
    return {"E6_bootstrap_weights": pd.DataFrame(rows)}


# ---------------------------------------------------------------------------
# O3 pre-specified stability rule
# ---------------------------------------------------------------------------
def o3_rule(loo_summary: pd.DataFrame, mc_summary: pd.DataFrame, boot: pd.DataFrame, eps_pct: int = 10) -> dict:
    rows, verdicts = [], []
    for s in SCENARIOS:
        def pick(better_high, c_val, e_val, decimals):
            c, e = round(c_val, decimals), round(e_val, decimals)
            if c == e:
                return "tie"
            if better_high:
                return "CRITIC" if c > e else "Entropy"
            return "CRITIC" if c < e else "Entropy"
        ls = loo_summary[(loo_summary.scenario == s)].set_index("method")
        mc = mc_summary[(mc_summary.scenario == s) & (mc_summary.eps_pct == eps_pct)].set_index("method")
        bw = boot[boot.scenario == s].groupby("method")["ci_width"].mean()
        crit = [
            ("R1 LOO: trials in which the full-sample winner stays first (higher is better)",
             ls.loc["CRITIC", "winner_retained"], ls.loc["Entropy", "winner_retained"], True, 0),
            (f"R2 Monte Carlo +-{eps_pct}%: mean absolute rank shift (lower is better)",
             mc.loc["CRITIC", "mean_abs_rank_shift"], mc.loc["Entropy", "mean_abs_rank_shift"], False, 3),
            ("R3 Bootstrap: mean width of the 95% weight intervals (lower is better)",
             bw.loc["CRITIC"], bw.loc["Entropy"], False, 3),
        ]
        wins = {"CRITIC": 0, "Entropy": 0}
        for label, cv, ev, high, dec in crit:
            winner = pick(high, float(cv), float(ev), dec)
            if winner in wins:
                wins[winner] += 1
            rows.append({"scenario": s, "rule": label, "CRITIC": float(cv), "Entropy": float(ev), "winner": winner})
        verdict = ("CRITIC more stable" if wins["CRITIC"] >= 2 else
                   "Entropy more stable" if wins["Entropy"] >= 2 else "no method meets the 2-of-3 rule")
        verdicts.append({"scenario": s, "CRITIC_wins": wins["CRITIC"], "Entropy_wins": wins["Entropy"],
                         "verdict": verdict})
    return {"O3_rule_criteria": pd.DataFrame(rows), "O3_rule_verdict": pd.DataFrame(verdicts)}


# ---------------------------------------------------------------------------
# E7 polarity
# ---------------------------------------------------------------------------
def e7_polarity(ds: Dataset) -> dict:
    base = baseline(ds)
    by_city = pd.DataFrame({"code": ds.codes, "city": ds.cities})
    for m in COMPARED:
        for s in SCENARIOS:
            by_city[f"rank_{s}_{m}"] = base[s][m]["rank"]
        by_city[f"shift_{m}_A_to_B"] = by_city[f"rank_B_{m}"] - by_city[f"rank_A_{m}"]
    rows = []
    for m in COMPARED:
        ra, rb = base["A"][m]["rank"], base["B"][m]["rank"]
        rows.append({"comparison": f"Polarity effect ({m}: A vs B)", "spearman": M.spearman(ra, rb),
                     "kendall_tau_b": M.kendall(ra, rb), "mean_abs_rank_diff": float(np.mean(np.abs(ra - rb))),
                     "max_abs_rank_diff": int(np.max(np.abs(ra - rb))), "same_top": bool(np.argmin(ra) == np.argmin(rb))})
    for s in SCENARIOS:
        rc, re_ = base[s]["CRITIC"]["rank"], base[s]["Entropy"]["rank"]
        rows.append({"comparison": f"Method effect (scenario {s}: CRITIC vs Entropy)", "spearman": M.spearman(rc, re_),
                     "kendall_tau_b": M.kendall(rc, re_), "mean_abs_rank_diff": float(np.mean(np.abs(rc - re_))),
                     "max_abs_rank_diff": int(np.max(np.abs(rc - re_))), "same_top": bool(np.argmin(rc) == np.argmin(re_))})
    return {"E7_polarity_by_city": by_city, "E7_polarity_summary": pd.DataFrame(rows)}


# ---------------------------------------------------------------------------
# E8 normalisation sensitivity
# ---------------------------------------------------------------------------
def e8_normalization(ds: Dataset) -> dict:
    rows = []
    for s, b in SCENARIOS.items():
        R = M.saw_normalize(ds.X, b)
        variants = [("CRITIC", "min-max (baseline)", M.critic_weights(ds.X, b, "minmax")),
                    ("CRITIC", "SAW linear ratio", M.critic_weights(ds.X, b, "saw")),
                    ("CRITIC", "vector (cost mirrored)", M.critic_weights(ds.X, b, "vector")),
                    ("Entropy", "SAW linear ratio (baseline)", M.entropy_weights(ds.X, b, "saw")),
                    ("Entropy", "raw data", M.entropy_weights(ds.X, b, "raw")),
                    ("Entropy", "min-max (0 ln 0 = 0)", M.entropy_weights(ds.X, b, "minmax"))]
        ref = {"CRITIC": M.rank_desc(R @ variants[0][2]), "Entropy": M.rank_desc(R @ variants[3][2])}
        for meth, label, w in variants:
            r = M.rank_desc(R @ w)
            rows.append({"scenario": s, "method": meth, "normalisation": label, **_wcols(w),
                         "top_city": ds.cities[int(np.argmin(r))],
                         "spearman_vs_baseline": M.spearman(r, ref[meth]),
                         "mean_abs_rank_shift": float(np.mean(np.abs(r - ref[meth]))),
                         "ranking": " > ".join(ds.cities[np.argsort(r, kind="stable")])})
    return {"E8_normalization": pd.DataFrame(rows)}


# ---------------------------------------------------------------------------
# E9 TOPSIS cross-check
# ---------------------------------------------------------------------------
def e9_topsis(ds: Dataset, s0_original: pd.DataFrame) -> dict:
    base = baseline(ds)
    rows = []
    for s, b in SCENARIOS.items():
        for m in METHODS:
            w = base[s][m]["w"]
            cc = M.topsis_scores(ds.X, b, w)
            rt, rs = M.rank_desc(cc), base[s][m]["rank"]
            rows.append({"scenario": s, "method": m, "spearman_SAW_TOPSIS": M.spearman(rs, rt),
                         "kendall_SAW_TOPSIS": M.kendall(rs, rt),
                         "same_top": bool(np.argmin(rs) == np.argmin(rt)),
                         "TOPSIS_top": ds.cities[int(np.argmin(rt))],
                         "TOPSIS_ranking": " > ".join(ds.cities[np.argsort(rt, kind="stable")])})
    X1, b1, w1 = paper1_matrix(s0_original)
    cc = M.topsis_scores(X1, b1, w1)
    paper = {"Jakarta": 0.6666, "Surabaya": 0.3632, "Palembang": 0.3317, "Bandung": 0.3288, "Medan": 0.2946}
    rep = pd.DataFrame({"city": s0_original["city"], "closeness_reproduced": cc,
                        "closeness_paper": [paper[c] for c in s0_original["city"]]})
    rep["difference"] = rep["closeness_reproduced"] - rep["closeness_paper"]
    return {"E9_topsis_vs_saw": pd.DataFrame(rows), "E9_topsis_paper1": rep}


# ---------------------------------------------------------------------------
# E10 replication of paper-1 (S0)
# ---------------------------------------------------------------------------
PAPER1_WEIGHTS = np.array([0.4216, 0.3348, 0.1586, 0.0848])
PAPER1_PAIRWISE = np.array([[1, 2, 3, 3], [0.5, 1, 3, 5], [1 / 3, 1 / 3, 1, 3], [1 / 3, 0.2, 1 / 3, 1]])
PAPER1_V = {"Bandung": 0.7012, "Medan": 0.6409, "Palembang": 0.7230, "Surabaya": 0.7772, "Jakarta": 0.8661}
PAPER1_TABLE7 = {"Jakarta": 9880.56, "Medan": 7311.73, "Palembang": 8248.02, "Surabaya": 8866.99, "Bandung": 8000.00}
PAPER1_TABLE8 = {"Bandung": 8501.55, "Medan": 7770.13, "Palembang": 8765.12, "Surabaya": 9422.89, "Jakarta": 10500.00}
ZONE_BOUNDS = {"I": (8000.0, 10000.0), "II": (10200.0, 11200.0), "III": (9200.0, 11000.0)}


def paper1_matrix(s0: pd.DataFrame):
    X = s0[["C1_affordability_umk_over_minfare", "C2_travel_time_s_per_10km", "C3_online_fleet_units",
            "C4_private_vehicles_units"]].to_numpy(float)
    return X, np.array([True, False, True, False]), PAPER1_WEIGHTS


def e10_s0(ds: Dataset, s0_original: pd.DataFrame, s0_corrected: pd.DataFrame) -> dict:
    out = {}
    # (a) AHP weights and consistency
    ahp_rows = []
    for meth in ("approx", "eigen"):
        a = M.ahp_weights(PAPER1_PAIRWISE, meth)
        ahp_rows.append({"source": f"reproduced ({'column-normalised average' if meth == 'approx' else 'principal eigenvector'})",
                         **{f"w_C{j + 1}": float(a['w'][j]) for j in range(4)},
                         "lambda_max": a["lambda_max"], "CI": a["CI"], "CR": a["CR"]})
    ahp_rows.append({"source": "reported in paper 1", "w_C1": 0.4216, "w_C2": 0.3348, "w_C3": 0.1586, "w_C4": 0.0848,
                     "lambda_max": 4.2253, "CI": 0.0751, "CR": 0.0834})
    out["E10_ahp"] = pd.DataFrame(ahp_rows)

    # (b) SAW reproduction and paper-1 fare tables
    X1, b1, w1 = paper1_matrix(s0_original)
    V1 = M.saw_scores(X1, b1, w1)
    cities = s0_original["city"].to_numpy()
    zones = s0_original["zone"].to_numpy()
    zmin = np.array([ZONE_BOUNDS[z][0] for z in zones])
    zmax = np.array([ZONE_BOUNDS[z][1] for z in zones])
    rep = pd.DataFrame({"city": cities, "zone": zones, "V_reproduced": V1,
                        "V_paper": [PAPER1_V[c] for c in cities]})
    rep["V_difference"] = rep["V_reproduced"] - rep["V_paper"]
    rep["rank_reproduced"] = M.rank_desc(V1)
    out["E10_paper1_reproduction"] = rep

    fare_rows = []
    ref_b = int(np.where(cities == "Bandung")[0][0])
    ref_j = int(np.where(cities == "Jakarta")[0][0])
    t7 = M.fare_reference_scaling(V1, ref_b, 8000.0)
    t8 = M.fare_reference_scaling(V1, ref_j, 10500.0)
    for i, c in enumerate(cities):
        fare_rows.append({"city": c, "zone": zones[i], "zone_min": zmin[i], "zone_max": zmax[i],
                          "table7_reproduced": t7[i], "table7_paper": PAPER1_TABLE7[c],
                          "table7_within_zone": bool(M.within_bounds(t7[i], zmin[i], zmax[i])),
                          "table8_reproduced": t8[i], "table8_paper": PAPER1_TABLE8[c],
                          "table8_within_zone": bool(M.within_bounds(t8[i], zmin[i], zmax[i]))})
    out["E10_paper1_fares"] = pd.DataFrame(fare_rows)

    # (c) correction ablation on the paper-1 cities
    c1_corr = s0_corrected["C1_affordability_umk2024_over_zonemin"].to_numpy(float)
    c2 = X1[:, 1]
    c3 = X1[:, 2]
    c4_corr = s0_corrected["C4_private_vehicles_units"].to_numpy(float)
    steps = [
        ("S0-a paper-1 data, AHP weights", np.column_stack([X1[:, 0], c2, c3, X1[:, 3]]), np.array([1, 0, 1, 0], bool), w1),
        ("S0-b + C1 on one basis (UMK 2024 / zone floor)", np.column_stack([c1_corr, c2, c3, X1[:, 3]]), np.array([1, 0, 1, 0], bool), w1),
        ("S0-c + C4 Jakarta from BPS DKI", np.column_stack([c1_corr, c2, c3, c4_corr]), np.array([1, 0, 1, 0], bool), w1),
        ("S0-d + C3 fleet set aside (no comparable data), AHP re-normalised", np.column_stack([c1_corr, c2, c4_corr]),
         np.array([1, 0, 0], bool), np.array([w1[0], w1[1], w1[3]]) / (w1[0] + w1[1] + w1[3])),
    ]
    Xd = steps[-1][1]
    bd = steps[-1][2]
    steps.append(("S0-e corrected data, CRITIC weights", Xd, bd, M.critic_weights(Xd, bd)))
    steps.append(("S0-f corrected data, Entropy weights", Xd, bd, M.entropy_weights(Xd, bd)))
    abl = []
    for label, Xk, bk, wk in steps:
        V = M.saw_scores(Xk, bk, wk)
        r = M.rank_desc(V)
        row = {"step": label, "weights": " / ".join(f"{x:.4f}" for x in wk),
               "ranking": " > ".join(cities[np.argsort(r, kind="stable")])}
        for i, c in enumerate(cities):
            row[f"V_{c}"] = float(V[i])
            row[f"rank_{c}"] = int(r[i])
        abl.append(row)
    out["E10_corrections_ablation"] = pd.DataFrame(abl)

    # (d) the new protocol on the same five cities (paper-2 criteria, weights recomputed on the subset)
    sub = np.isin(ds.cities, cities)
    rows = []
    for s, b in SCENARIOS.items():
        for m in COMPARED:
            r = M.run_pipeline(ds.X[sub], b, m)
            f2 = M.fare_zone_interpolation(r["V"], ds.zmin[sub], ds.zmax[sub])
            p1 = M.fare_reference_scaling(r["V"], int(np.where(ds.cities[sub] == "Bandung")[0][0]), 8000.0)
            for i, c in enumerate(ds.cities[sub]):
                rows.append({"scenario": s, "method": m, "city": c, **_wcols(r["w"]), "V": float(r["V"][i]),
                             "rank": int(r["rank"][i]), "F2_fare": float(f2[i]), "P1_fare": float(p1[i]),
                             "P1_within_zone": bool(M.within_bounds(p1[i], ds.zmin[sub][i], ds.zmax[sub][i])),
                             "F2_within_zone": bool(M.within_bounds(f2[i], ds.zmin[sub][i], ds.zmax[sub][i]))})
    out["E10_new_protocol_5cities"] = pd.DataFrame(rows)
    return out


# ---------------------------------------------------------------------------
# E11 fares and compliance
# ---------------------------------------------------------------------------
def e11_fares(ds: Dataset) -> dict:
    base = baseline(ds)
    n = len(ds.cities)
    ref = int(np.where(ds.cities == REFERENCE_CITY)[0][0])
    rows, comp = [], []
    for s in SCENARIOS:
        for m in METHODS:
            V = base[s][m]["V"]
            prot = {"P1 single reference (paper 1)": M.fare_reference_scaling(V, ref, REFERENCE_FARE),
                    "F1 zone floor x V/mean(V)": M.fare_zone_mean_scaling(V, ds.zmin),
                    "F2 zone interpolation (proposed)": M.fare_zone_interpolation(V, ds.zmin, ds.zmax),
                    "F3 absolute-score interpolation (sensitivity)": M.fare_absolute_interpolation(V, ds.zmin, ds.zmax)}
            for p, T in prot.items():
                inside = M.within_bounds(T, ds.zmin, ds.zmax)
                for i in range(n):
                    status = "within" if inside[i] else ("below floor" if T[i] < ds.zmin[i] else "above ceiling")
                    rows.append({"scenario": s, "method": m, "protocol": p, "city": ds.cities[i], "zone": ds.zone[i],
                                 "zone_min": ds.zmin[i], "zone_max": ds.zmax[i], "fare": float(T[i]),
                                 "fare_rounded_10": float(M.round_fare(T[i])), "status": status})
                comp.append({"scenario": s, "method": m, "protocol": p,
                             "cities_outside_zone": int((~inside).sum()), "of": n,
                             "below_floor": int(np.sum(T < ds.zmin - 0.5)), "above_ceiling": int(np.sum(T > ds.zmax + 0.5))})
    loo_rows = []
    for s, b in SCENARIOS.items():
        for m in COMPARED:
            full2 = M.fare_zone_interpolation(base[s][m]["V"], ds.zmin, ds.zmax)
            full3 = M.fare_absolute_interpolation(base[s][m]["V"], ds.zmin, ds.zmax)
            f2 = {c: [] for c in ds.cities}
            f3 = {c: [] for c in ds.cities}
            for k in range(n):
                keep = np.arange(n) != k
                r = M.run_pipeline(ds.X[keep], b, m)
                T2 = M.fare_zone_interpolation(r["V"], ds.zmin[keep], ds.zmax[keep])
                T3 = M.fare_absolute_interpolation(r["V"], ds.zmin[keep], ds.zmax[keep])
                for c, t2, t3 in zip(ds.cities[keep], T2, T3):
                    f2[c].append(t2)
                    f3[c].append(t3)
            for i, c in enumerate(ds.cities):
                v2, v3 = np.array(f2[c]), np.array(f3[c])
                loo_rows.append({"scenario": s, "method": m, "city": c,
                                 "F2_full_sample": float(full2[i]), "F2_loo_min": float(v2.min()),
                                 "F2_loo_max": float(v2.max()), "F2_loo_range": float(v2.max() - v2.min()),
                                 "F3_full_sample": float(full3[i]), "F3_loo_min": float(v3.min()),
                                 "F3_loo_max": float(v3.max()), "F3_loo_range": float(v3.max() - v3.min())})
    return {"E11_fares": pd.DataFrame(rows), "E11_compliance": pd.DataFrame(comp),
            "E11_f2_loo_range": pd.DataFrame(loo_rows)}


# ---------------------------------------------------------------------------
# E12 independent validation indicators
# ---------------------------------------------------------------------------
def e12_validation(ds: Dataset, context: pd.DataFrame) -> dict:
    base = baseline(ds)
    ctx = context.set_index("code").loc[ds.codes]
    exp = ctx["RV07_household_expenditure_per_capita_idr_month"].to_numpy(float)
    burden = ds.zmin * 60.0 / ds.X[:, 0]
    rows = []
    for s in SCENARIOS:
        for m in METHODS:
            V = base[s][m]["V"]
            for label, ind, expect in (
                    ("Household expenditure per capita (RV07, Susenas 2024)", exp, "positive"),
                    ("Fare burden = zone floor x 60 / UMK (shares UMK with C1)", burden, "negative")):
                res = spearmanr(V, ind)
                rows.append({"scenario": s, "method": m, "indicator": label, "expected_sign": expect,
                             "spearman": float(res.statistic), "p_value": float(res.pvalue), "n": len(V)})
    tom = ctx[ctx["RV26_travel_time_10km_s"].notna()].copy()
    tom_idx = [int(np.where(ds.codes == c)[0][0]) for c in tom.index]
    dens = ds.X[tom_idx, 1]
    t_rows = []
    for label, col in (("Congestion level % (TomTom 2025)", "RV27_congestion_level_pct"),
                       ("Travel time per 10 km, s (TomTom, paper-1 C2)", "RV26_travel_time_10km_s")):
        vals = tom[col].to_numpy(float)
        res = spearmanr(dens, vals)
        t_rows.append({"indicator": label, "cities": ", ".join(tom["city"]), "n": len(vals),
                       "spearman_with_density": float(res.statistic), "p_value": float(res.pvalue)})
    tomtab = pd.DataFrame({"city": tom["city"].to_numpy(), "density": dens,
                           "congestion_pct": tom["RV27_congestion_level_pct"].to_numpy(float),
                           "travel_time_s_per_10km": tom["RV26_travel_time_10km_s"].to_numpy(float)})
    return {"E12_validation": pd.DataFrame(rows), "E12_tomtom_context": pd.DataFrame(t_rows), "E12_tomtom_values": tomtab}


# ---------------------------------------------------------------------------
# E13 Palembang density sensitivity
# ---------------------------------------------------------------------------
def e13_palembang(ds: Dataset, values=(4600, 4700, 4800, 4825, 4900, 4937, 5000, 5053, 5110)) -> dict:
    base = baseline(ds)
    p = int(np.where(ds.cities == "Palembang")[0][0])
    note = {4825: "derived: 1.78 M (BPS mid-2024) / 369.22 km2", 4937: "current value (2026 projection)",
            5053: "derived: 1.78 M (BPS mid-2024) / 352.56 km2"}
    rows = []
    for val in values:
        X = ds.X.copy()
        X[p, 1] = float(val)
        for s, b in SCENARIOS.items():
            for m in COMPARED:
                r = M.run_pipeline(X, b, m)
                r0 = base[s][m]["rank"]
                moved = [ds.cities[i] for i in range(len(r0)) if r["rank"][i] != r0[i]]
                rows.append({"palembang_density": val, "note": note.get(val, ""), "scenario": s, "method": m,
                             **_wcols(r["w"]), "palembang_rank": int(r["rank"][p]),
                             "top_city": ds.cities[int(np.argmin(r["rank"]))],
                             "cities_with_changed_rank": ", ".join(moved) if moved else "none"})
    return {"E13_palembang": pd.DataFrame(rows)}


# ---------------------------------------------------------------------------
# Worked example
# ---------------------------------------------------------------------------
def worked_example(ds: Dataset, city: str = "Bandung", scenario: str = "A") -> dict:
    b = SCENARIOS[scenario]
    i = int(np.where(ds.cities == city)[0][0])
    X = ds.X
    wc, dc = M.critic_weights(X, b, details=True)
    we, de = M.entropy_weights(X, b, details=True)
    R = M.saw_normalize(X, b)
    Vc, Ve = R @ wc, R @ we
    f2c = M.fare_zone_interpolation(Vc, ds.zmin, ds.zmax)
    f2e = M.fare_zone_interpolation(Ve, ds.zmin, ds.zmax)
    pol = ["benefit" if x else "cost" for x in b]
    steps = [
        ("0", "Polarity", "-", pol),
        ("1", f"Raw value of {city}", "x_ij", X[i]),
        ("1", "Column minimum", "min_j", X.min(axis=0)),
        ("1", "Column maximum", "max_j", X.max(axis=0)),
        ("2", f"Min-max value of {city}", "z_ij", dc["Z"][i]),
        ("2", "Mean of z", "mean(z_j)", dc["mean"]),
        ("2", "Population SD of z", "sigma_j", dc["sigma"]),
        ("2", "Correlation with C1", "rho_j1", dc["corr"][:, 0]),
        ("2", "Correlation with C2", "rho_j2", dc["corr"][:, 1]),
        ("2", "Correlation with C3", "rho_j3", dc["corr"][:, 2]),
        ("2", "Conflict", "D_j = sum_k (1 - rho_jk)", dc["D"]),
        ("2", "Information", "I_j = sigma_j D_j", dc["I"]),
        ("2", "CRITIC weight", "w_j = I_j / sum I", wc),
        ("3", f"SAW-normalised value of {city}", "r_ij", R[i]),
        ("3", "Column sum of r", "sum_i r_ij", R.sum(axis=0)),
        ("3", f"Proportion of {city}", "p_ij", de["P"][i]),
        ("3", f"Entropy contribution of {city}", "-p ln p / ln n", de["h"][i]),
        ("3", "Entropy", "e_j", de["e"]),
        ("3", "Diversification", "d_j = 1 - e_j", de["d"]),
        ("3", "Entropy weight", "w_j = d_j / sum d", we),
        ("4", f"Weighted value, CRITIC ({city})", "w_j r_ij", wc * R[i]),
        ("4", f"Weighted value, Entropy ({city})", "w_j r_ij", we * R[i]),
    ]
    rows = []
    for step, label, sym, vals in steps:
        rows.append({"step": step, "quantity": label, "symbol": sym,
                     "C1": vals[0], "C2": vals[1], "C3": vals[2]})
    summary = pd.DataFrame([
        {"quantity": f"V (CRITIC-SAW), {city}", "value": float(Vc[i])},
        {"quantity": f"V (Entropy-SAW), {city}", "value": float(Ve[i])},
        {"quantity": f"Rank (CRITIC-SAW), {city}", "value": int(M.rank_desc(Vc)[i])},
        {"quantity": f"Rank (Entropy-SAW), {city}", "value": int(M.rank_desc(Ve)[i])},
        {"quantity": "V_min / V_max across cities (CRITIC)", "value": f"{Vc.min():.6f} / {Vc.max():.6f}"},
        {"quantity": "V_min / V_max across cities (Entropy)", "value": f"{Ve.min():.6f} / {Ve.max():.6f}"},
        {"quantity": f"Zone of {city} and bounds (IDR)", "value": f"{ds.zone[i]}: {ds.zmin[i]:.0f}-{ds.zmax[i]:.0f}"},
        {"quantity": f"F2 fare (CRITIC-SAW), {city} (IDR)", "value": float(f2c[i])},
        {"quantity": f"F2 fare (Entropy-SAW), {city} (IDR)", "value": float(f2e[i])},
    ])
    return {"WE_worked_example_steps": pd.DataFrame(rows), "WE_worked_example_result": summary}
