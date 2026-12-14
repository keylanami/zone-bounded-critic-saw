# Data dictionary — ZB-CRITIC–SAW dataset (version 3)

**Status:** release candidate v3, frozen on 2026-10-18. One value is still open (Palembang population density 2024, see "Open items").
**License:** CC BY 4.0. **Checksums:** `SHA256SUMS.txt`.

## 1. `data_v3.csv` — decision matrix (9 cities × 3 criteria)

| Column | Meaning | Unit | Notes |
|---|---|---|---|
| `code` | Alternative code A1–A9 | – | Same codes as the AHP–SAW article |
| `city`, `province` | City and province | – | |
| `zone` | Tariff zone of KP 667/2022 | I, II, III | Jakarta = Zone II; Makassar = Zone III; others Zone I |
| `C1_umk2026_idr_month` | **C1** 2026 regency/city minimum wage (UMK) | IDR per month | Ability to pay. **Benefit** in both scenarios. Jakarta = UMP DKI (no UMK exists) |
| `C2_density_persons_km2` | **C2** population density | persons per km² | Demand / urban-pressure proxy. **Benefit** in scenario A, **cost** in scenario B |
| `C3_poverty_pct` | **C3** share of poor population | % of population | Economic vulnerability. **Cost** in both scenarios. Susenas, March 2024 |
| `C1_year`, `C2_year`, `C3_reference` | Reference period of each criterion | – | C2 Palembang is a 2026 projection |
| `geographic_level` | City or province | – | Jakarta values are DKI-province level |
| `zone_min_fare_idr`, `zone_max_fare_idr` | Minimum-fare band for the first 4 km | IDR | KP 667/2022 jo. KP 1001/2022 |
| `flag` | Data caveat | – | Empty when none |

Polarity convention: a higher SAW score V allows a higher minimum fare. A **benefit** criterion pushes the fare up; a **cost** criterion holds it down.

## 2. `sources_v3.csv` — one row per cell (27 rows)

`code, city, criterion, value, unit, reference_period, geographic_level, source_type, document, url, note`.
`source_type` distinguishes primary documents (JDIH decree PDFs, BPS tables) from secondary sources that cite the decree (news portals, city portals).

## 3. `fare_zones_kp667_2022.csv`

Minimum fare for the first 4 km and per-km bounds by zone. Kemenhub confirmed on 13 July 2026 that the zone amounts still refer to KP 667/2022. Perpres 27/2026 requires implementing rules by 31 December 2026; re-check the bands before submission and before revision.

## 4. `context_indicators.csv` (validation and context only — not criteria)

| Column | Meaning | Use |
|---|---|---|
| `RV07_household_expenditure_per_capita_idr_month` | Household expenditure per capita (Susenas March 2024) | Experiment E12 (convergent validity) |
| `RV26_travel_time_10km_s` | TomTom travel time per 10 km (5 cities) | Context for the polarity decision (O2) |
| `RV27_congestion_level_pct` | TomTom congestion level 2025 (5 cities) | Context for the polarity decision (O2) |
| `RV01_area_km2`, `RV02_population` | Area and population from the raw layer | Cross-check of densities |

## 5. Paper-1 replication files

- `s0_paper1_original.csv` — Table 2 of Hikmawati et al. (2026), IJTDI 10(1):130–147. C2 is labelled "min/10 km" in the article but the values are seconds per 10 km (TomTom).
- `s0_paper1_corrected.csv` — the same five cities with three documented corrections: (i) C1 on one basis (UMK 2024 ÷ zone floor; Jakarta UMP 2024 ÷ Rp10,200), (ii) C4 Jakarta from BPS DKI (12,057,335 instead of the Polda Metro Jaya scope), (iii) C3 online fleet set aside (comparable data are not available for all cities).

## 6. `metadata_level_year.csv`, `change_log.csv`

Geographic level and reference year of each criterion per city, and every change from v1 to v3 with its reason and source.

## Open items

| ID | Item | Effect | How to close |
|---|---|---|---|
| D1 | Palembang density 2024 (currently 4,937 = 2026 projection) | Only scenario B with CRITIC changes (Palembang and Surabaya swap ranks if the value is 4,825 or lower); scenario A is unchanged for any value between 4,600 and 5,110 (experiment E13) | Read the value from BPS *Kota Palembang Dalam Angka 2025*, update one cell, rerun `run_all.py` |
| D2 | Primary decree PDFs for Medan, Palembang, Yogyakarta | Citation quality only (values confirmed by two or more sources) | Download from JDIH Sumut, JDIH Sumsel, JDIH DIY and add the links to `sources_v3.csv` |

Derived cross-checks for D1 (not official): 1.78 million (BPS mid-2024 projection) ÷ 369.22 km² = 4,825; ÷ 352.56 km² = 5,053.
