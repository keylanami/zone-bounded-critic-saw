# ZONE-BOUNDED-CRITIC–SAW

**Zone-bounded CRITIC–SAW with Entropy–SAW benchmarking for multi-criteria minimum fare recommendation in online transportation.**

This repository contains the data, code, tests and notebook that reproduce every table and figure of the article

> *Objective weighting for multi-criteria minimum fare recommendation in online transportation: A comparative analysis of CRITIC–SAW and Entropy–SAW.* MethodsX (in preparation).

The method replaces expert pairwise weights (AHP) with objective weights computed from the data (CRITIC; Entropy as benchmark), aggregates the criteria with Simple Additive Weighting (SAW), and converts the preference score into a minimum fare that always stays inside the regulatory band of the city's tariff zone (KP 667/2022). A battery of robustness tests (leave-one-out, weight sensitivity, Monte Carlo, bootstrap, criterion polarity, normalisation, TOPSIS cross-check) is part of the method.

---

## Quick start

### Google Colab (no installation)

1. Download `zb-critic-saw.zip` (or this repository as a zip).
2. Open `notebooks/ZB_CRITIC_SAW_Colab.ipynb` in [Google Colab](https://colab.research.google.com) (*File → Upload notebook*).
3. Upload the zip to the Colab *Files* panel, then *Runtime → Run all*.

The notebook runs in under a minute and offers the outputs as a zip download at the end.

### Local Python

```bash
pip install -r requirements.txt
python tests/test_methods.py     # 8 regression tests, all must pass
python run_all.py                # all tables and figures -> outputs/
python run_all.py --quick        # faster check (1,000 draws, 500 resamples)
```

Tested with Python 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18, Matplotlib 3.11 and openpyxl 3.1 (see `outputs/run_log.json`).

---

## Repository structure

```
zb-critic-saw/
├── data/
│   ├── data_v3.csv                  decision matrix: 9 cities x 3 criteria + zone bounds
│   ├── sources_v3.csv               source, period and URL for every cell
│   ├── fare_zones_kp667_2022.csv    regulatory minimum-fare bands (first 4 km)
│   ├── context_indicators.csv       validation/context indicators (not criteria)
│   ├── s0_paper1_original.csv       data of the AHP-SAW article (replication)
│   ├── s0_paper1_corrected.csv      the same five cities with documented corrections
│   ├── metadata_level_year.csv      geographic level and reference year per criterion
│   ├── change_log.csv               every change from v1 to v3
│   ├── SHA256SUMS.txt               checksums of the data files
│   └── README_data.md               data dictionary
├── src/
│   ├── methods.py                   CRITIC, Entropy, SAW, TOPSIS, AHP, fare mappings
│   ├── experiments.py               experiments E0-E13, O3 rule, worked example
│   └── figures.py                   manuscript figures (PNG 600 dpi + vector PDF)
├── notebooks/ZB_CRITIC_SAW_Colab.ipynb
├── tests/test_methods.py            pins the code to the Excel workbook and to the AHP-SAW article
├── run_all.py                       one command for all outputs
├── outputs/                         tables (CSV + Excel), figures, run log
├── requirements.txt
├── CITATION.cff, .zenodo.json
└── LICENSE (code: MIT) · LICENSE-DATA.md (data: CC BY 4.0)
```

---

## Method in brief

Decision matrix **X** (n cities × m criteria), polarity vector **b** (benefit/cost).

| Step | Formula |
|---|---|
| CRITIC normalisation | benefit: z = (x − min)/(max − min); cost: z = (max − x)/(max − min) |
| Contrast and conflict | σⱼ = population SD of zⱼ; ρⱼₖ = Pearson correlation; Dⱼ = Σₖ(1 − ρⱼₖ) |
| CRITIC weight | Iⱼ = σⱼ·Dⱼ; wⱼ = Iⱼ / Σ I |
| SAW normalisation | benefit: r = x/max; cost: r = min/x |
| Entropy weight | pᵢⱼ = rᵢⱼ/Σᵢ rᵢⱼ; eⱼ = −(1/ln n) Σᵢ pᵢⱼ ln pᵢⱼ; wⱼ = (1 − eⱼ)/Σ(1 − e) |
| SAW score | Vᵢ = Σⱼ wⱼ rᵢⱼ |
| Fare (F2, proposed) | Tᵢ = zminᵢ + (zmaxᵢ − zminᵢ)·(Vᵢ − V_min)/(V_max − V_min) |

Criteria: **C1** UMK 2026 (benefit), **C2** population density (benefit in scenario A, cost in scenario B), **C3** poverty rate (cost). Fare bands: Zone I Rp8,000–10,000; Zone II Rp10,200–11,200; Zone III Rp9,200–11,000.

---

## Experiments → outputs

| Code | Purpose | Main tables (`outputs/tables`) | Figure |
|---|---|---|---|
| E0 | Data description | `E0_*` | – |
| E1 | Baseline weights, scores, ranks | `E1_*` | Fig. 2 (with E6) |
| E2 | Rank agreement between methods | `E2_rank_agreement` | – |
| E3 | Leave-one-out | `E3_loo_trials`, `E3_loo_summary` | Fig. S1 |
| E4 | Weight sensitivity ±10/20/30 % | `E4_*` | Fig. S2 |
| E5 | Monte Carlo ±5 %, ±10 % (10,000 draws) | `E5_*` | Fig. 3, Fig. S5 |
| E6 | Bootstrap of alternatives (5,000) | `E6_bootstrap_weights` | Fig. 2 |
| O3 | Pre-specified stability rule | `O3_rule_*` | – |
| E7 | Criterion polarity A vs B | `E7_*` | Fig. 4 |
| E8 | Normalisation sensitivity | `E8_normalization` | – |
| E9 | TOPSIS cross-check | `E9_*` | – |
| E10 | Replication of the AHP–SAW article + corrections | `E10_*` | Fig. S4 |
| E11 | Fare protocols P1/F1/F2/F3 and compliance | `E11_*` | Fig. 5, Fig. S3 |
| E12 | Independent validation indicators | `E12_*` | – |
| E13 | Open data value (Palembang density) | `E13_palembang` | – |
| WE | Worked example (Bandung) | `WE_*` | – |

Seed 42 is used for all random draws. `outputs/run_log.json` records versions, settings and the SHA-256 of `data/data_v3.csv`.

---

## Data notes

- Jakarta has no UMK; C1 is the UMP of DKI Jakarta and C2/C3 are DKI-province values.
- The Palembang density is a 2026 BPS projection (4,937 persons/km²) until the 2024 value is read from *Kota Palembang Dalam Angka 2025*; E13 shows the effect of this value.
- No missing values were imputed. Sources for every cell are listed in `data/sources_v3.csv`.

## How to cite

See `CITATION.cff`. Please cite the article and the archived version of this repository.

- Code archive (Zenodo): https://doi.org/10.5281/zenodo.25197902
- Data (Mendeley Data): https://doi.org/10.17632/wcfsx2nhsj.1
- Repository: https://github.com/keylanami/zone-bounded-critic-saw

## License

Code: MIT (see `LICENSE`). Data: CC BY 4.0 (see `LICENSE-DATA.md`). Underlying statistics are published by BPS-Statistics Indonesia and by provincial governments.
