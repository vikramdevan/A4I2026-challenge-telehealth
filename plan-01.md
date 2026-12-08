# Implementation Plan 01: Mississippi Post-Facility Closure Triage Assistant

**Challenge:** Agents for Impact 2026 (A4I 2026)  
**Track:** 🏥 Post-Facility Closure  
**Target State:** Mississippi (`MS`, FIPS `28`) — **Only state in scope**  
**BigQuery Project & Schema:** `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth` — **Only schema used for this project**  
**Scope:** 65 Census Tracts (`47` Rural Delta + `18` Urban Hinds County)  
**Catalyst:** 18 rural hospital and safety-net clinic closures in the last 10 years  
**Live Dashboard UI:** https://ms-telehealth-dashboard-234163403341.us-central1.run.app  
**Live Agent API:** https://a4i-telehealth-agent-234163403341.us-central1.run.app

---

## 1. Executive Summary

When a rural hospital shuts down in the Mississippi Delta, virtual care is often offered as the universal remedy. However, in the five Delta counties studied (**Leflore, Coahoma, Bolivar, Washington, and Sunflower**), **21.3%** of broadband-serviceable locations lack adequate wireline service (`<25/3 Mbps`) and **14.7%** of households have no home internet. A tablet without signal sits unused in a drawer.

This project delivers an **AI Access-Equity Planning Assistant** built with **Google Cloud ADK**, **Gemini**, **BigQuery ML**, and **FastAPI on Cloud Run**. The assistant:
1. Evaluates all **65 Mississippi census tracts** (`47` rural Delta + `18` urban Hinds comparator) and their proximity to the **18 closed facilities** (`v_closure_impact_tracts`).
2. Predicts neighborhood routine checkup gaps (`checkup_gap_pct_pts`) using empirical CDC PLACES data (`checkup_gap_model`, `checkup_gap_baseline_linear`, `checkup_gap_boosted_tree`).
3. Uses `ML.EXPLAIN_PREDICT` (`v_tract_explain_predict`, `v_tract_features_keyed`, and `tract_planning_mart`) to explain the top structural barriers per tract.
4. Triages and allocates a **$1.8M** grant budget across **Mobile Health Clinic Vans**, **Wireline Infrastructure Subsidies**, **Community Telehealth Kiosks**, and **Cellular Tablet Kits**, enforcing dead-zone guardrails.
5. Audits the demographic equity of every allocation using post-hoc `audit_*` shares and generates a board-ready grant memo.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Layer1["1. Data Layer (BigQuery: ms_a4i_telehealth)"]
        D1["cdc_tract_health_utilization<br/>(65 rows, 13 cols · Empirical CDC PLACES)"]
        D2["acs_income_and_device_ownership<br/>(65 rows, 26 cols · Census ACS + audit_*)"]
        D3["fcc_broadband_coverage_by_tract<br/>(65 rows, 14 cols · Modeled FCC BDC)"]
        D4["active_health_facilities_registry<br/>(90 rows, 14 cols · 54 Safety-Net Clinics)"]
        D5["historical_facility_closures_10yr<br/>(18 rows, 13 cols · MS Delta Closures)"]
    end

    subgraph Layer2["2. Views, BigQuery ML & Materialized Mart"]
        V1["v_tract_training_features (65 rows, 12 cols)<br/>v_tract_features_keyed (65 rows, 16 cols)"]
        V2["v_closure_impact_tracts<br/>(1,170 rows, 11 cols · ST_DISTANCE <= 25km)"]
        M1["checkup_gap_model (LINEAR_REG, R²=0.136)<br/>checkup_gap_baseline_linear (R²=0.294)<br/>checkup_gap_boosted_tree (R²=0.902)"]
        V3["v_tract_explain_predict<br/>(65 rows, 7 cols · Top-3 ML.EXPLAIN_PREDICT)"]
        MART["tract_planning_mart<br/>(65 rows, 64 cols · Master Serving Table)"]
    end

    subgraph Layer3["3. Agent Package (agent/ & agent/tools/)"]
        ADK["agent/agent.py (SYSTEM_PROMPT & handle_planning_request)"]
        TOOLS["agent/tools/*<br/>• ml_explain.py (query_ml_explain_predict, check_closure_proximity)<br/>• triage_rules.py (match_tract_intervention)<br/>• equity_audit.py (run_post_output_equity_audit)"]
    end

    subgraph Layer4["4. Web App & Cloud Run Deployment (app/)"]
        API["app/main.py & app/planner_engine.py (FastAPI)"]
        UI["app/static/ (Interactive Dashboard)<br/>• Tract Priority Table & Map<br/>• Barrier Attribution Chips<br/>• Scenario Budget Controls & Memo"]
        USER(["Mississippi Rural Health & Broadband Planner"])
    end

    D1 & D2 & D3 & D4 --> V1
    D2 & D3 & D5 --> V2
    V1 --> M1
    M1 & V1 & D2 --> V3
    D1 & D2 & D3 & D4 & D5 & V1 & M1 --> MART

    V1 & M1 --> ADK
    V1 & M1 & D5 --> TOOLS
    ADK & TOOLS & MART --> API
    API --> UI
    USER <--> UI
```

---

## 3. Complete BigQuery Schema Reference (`ms_a4i_telehealth`)

All SQL objects live in `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth`.

### 3.1 Base & Materialized Tables (6 Total)

1. **`cdc_tract_health_utilization`** (`65 rows`, `13 cols`) — 100% empirical CDC PLACES surveillance data: `census_tract_geoid`, `state_code`, `county_name`, `measurement_year`, `adults_18plus_count`, `routine_checkup_within_1yr_pct`, `state_mean_checkup_pct`, `checkup_gap_pct_pts` *(ML target)*, `uninsured_adults_pct`, `diabetes_pct`, `hypertension_pct`, `disability_pct`, `data_provenance`.
2. **`acs_income_and_device_ownership`** (`65 rows`, `26 cols`) — Empirical U.S. Census ACS 5-year estimates: `census_tract_geoid`, `state_code`, `county_fips`, `county_name`, `total_population`, `total_households`, `median_household_income`, `population_below_poverty_count`, `poverty_status_denom_count`, `hh_wireline_broadband_count`, `hh_cellular_data_only_count`, `hh_no_internet_access_count`, `hh_no_computing_device_count`, `hh_no_vehicle_count`, `poverty_rate`, `no_vehicle_rate`, `assistance_rate`, `audit_black_share`, `audit_hispanic_share`, `audit_asian_share`, `audit_indigenous_share`, `audit_white_share`, `latitude`, `longitude`, `data_provenance`, `tract_geom`.
3. **`fcc_broadband_coverage_by_tract`** (`65 rows`, `14 cols`) — Modeled BSL counts calibrated to FCC BDC and ACS baselines: `census_tract_geoid`, `state_code`, `county_fips`, `county_name`, `rural_urban_context`, `total_bsl_locations`, `unserved_bsl_under_25_3_count`, `underserved_bsl_25_3_to_100_20_count`, `fiber_bsl_count`, `cable_dsl_bsl_count`, `fixed_wireless_bsl_count`, `satellite_only_bsl_count` *(excluded from ML due to exact collinearity)*, `isp_provider_count`, `data_provenance`.
4. **`active_health_facilities_registry`** (`90 rows`, `14 cols`) — Empirical CMS NPPES Type-2 organizational facilities (54 statutory safety-net clinics) + HRSA HPSA scores: `facility_npi`, `state_code`, `county_name`, `city`, `zip_code`, `facility_name`, `taxonomy_code`, `facility_type`, `hpsa_primary_care_score`, `is_statutory_safety_net_clinic`, `latitude`, `longitude`, `data_provenance`, `facility_geom`.
5. **`historical_facility_closures_10yr`** (`18 rows`, `13 cols`) — Empirical UNC Sheps Center rural hospital closures & deactivated CMS Type-2 clinics: `closure_event_id`, `npi`, `state_code`, `county_name`, `city`, `facility_name`, `prior_facility_type`, `closure_year`, `closure_reason_or_status`, `latitude`, `longitude`, `data_provenance`, `closure_geom`.
6. **`tract_planning_mart`** (`65 rows`, `64 cols`) — Materialized master serving table created by `scripts/create_views_and_mart.py`, consolidating predictions, top-5 `ML.EXPLAIN_PREDICT` attributions, normalized ACS/FCC shares, nearest active/safety-net/closure distances, GeoJSON boundaries (`tract_geojson`), provenance tags, and `audit_*` shares.

---

### 3.2 Analytical & Explainability Views (4 Total)

1. **`v_tract_training_features`** (`65 rows`, `12 cols`) — Clean, leakage-free, collinearity-free, race-free feature view for `checkup_gap_model` and `checkup_gap_baseline_linear`.
2. **`v_tract_features_keyed`** (`65 rows`, `16 cols`) — Extended keyed feature & percentile-ranking view adding `county_name`, `km_to_nearest_clinic`, `diabetes_pct`, and `hypertension_pct` on top of `v_tract_training_features`.
3. **`v_tract_explain_predict`** (`65 rows`, `7 cols`) — Live SQL view returning `checkup_gap_model` predictions and top-3 `ML.EXPLAIN_PREDICT` feature attributions per tract alongside `county_name`.
4. **`v_closure_impact_tracts`** (`1,170 rows`, `11 cols`) — Pairwise spatial proximity view (`65 tracts × 18 closures`) with `distance_km` and `within_25km_impact_zone`.

---

### 3.3 BigQuery ML Models (3 Total)

All models predict **`checkup_gap_pct_pts`** (how many percentage points a tract's routine checkup prevalence trails the Mississippi state mean) and enable global explainability (`ENABLE_GLOBAL_EXPLAIN = TRUE`).

| Model | Algorithm | Split / Hyperparameters | Feature Count & Inputs | `ML.EVALUATE` | Role & Interpretability |
|---|---|---|---|---|---|
| **`checkup_gap_model`** *(cand_core_rural)* | `LINEAR_REG` | `l2_reg=1.0`, `ENABLE_GLOBAL_EXPLAIN=TRUE` | **Core rural barrier features**: `cellular_only_share`, `nearest_safety_net_km` (47 rural Delta tracts; 0 demographic/race features, 0 target leakage) | **R² = `0.136`**<br>MAE = `1.033`<br>Passed leave-one-county-out across all 5 Delta counties | **Production model** selected from `MODEL_CARD.md` serving `v_tract_explain_predict`, `tract_planning_mart`, and `agent/`. Additive linear attributions make per-tract barrier drivers transparent to grant boards without risk of sign inversion or overfit. |
| **`checkup_gap_baseline_linear`** | `LINEAR_REG` | `NO_SPLIT`, `l2_reg=0`, `max_iterations=20` | Same **9 features** | **R² = `0.294`**<br>MAE = `1.119`<br>MSE = `2.178` | **Full-sample linear baseline** trained without holdout split for honest residual and variance comparison across all 65 tracts. |
| **`checkup_gap_boosted_tree`** | `BOOSTED_TREE_REGRESSOR` | `NO_SPLIT`, `l2_reg=1.5`, `max_tree_depth=2`, `max_iterations=15`, `learn_rate=0.3`, `subsample=0.8` | **12 features** (the 9 linear features + `diabetes_pct`, `nearest_closure_km`, `underserved_bsl_share`) | **R² = `0.902`**<br>MAE = `0.421`<br>MSE = `0.302` | **Nonlinear challenger model** capturing interactions between chronic disease (`diabetes_pct`), closure proximity (`nearest_closure_km`), and underserved broadband tiers (`underserved_bsl_share`). |

#### Practical Usage Notes for ML Consumers
- **Target Interpretation:** `predicted_checkup_gap_pct_pts > 0` means the tract's routine checkup rate is predicted to fall *below* the Mississippi state mean (higher intervention need).
- **Required Input Sources:**
  - `checkup_gap_model` & `checkup_gap_baseline_linear` → query against **`ms_a4i_telehealth.v_tract_training_features`** (or `v_tract_features_keyed` / `tract_planning_mart`).
  - `checkup_gap_boosted_tree` → query against **`ms_a4i_telehealth.tract_planning_mart`** (supplies `diabetes_pct`, `nearest_closure_km`, `underserved_bsl_share`).
- **Model Selection Guidance:**
  - Default to **`checkup_gap_model`** (`cand_core_rural`, R² = 0.136, MAE = 1.033) for live agent allocations, board memos, and UI explainability (`cand_core_rural` passed leave-one-county-out stability across all 5 Delta counties).
  - Use **`checkup_gap_baseline_linear`** to benchmark full-sample linear error (`NO_SPLIT`, 65 rows).
  - Use **`checkup_gap_boosted_tree`** for nonlinear challenger comparisons (note `NO_SPLIT` on 65 rows reflects in-sample fit rather than holdout generalization).

```sql
-- Example: Compare top-3 drivers from the boosted tree model (using tract_planning_mart)
SELECT
  census_tract_geoid,
  county_name,
  ROUND(predicted_checkup_gap_pct_pts, 2) AS predicted_checkup_gap_pct_pts,
  top_feature_attributions
FROM ML.EXPLAIN_PREDICT(
  MODEL `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth.checkup_gap_boosted_tree`,
  (SELECT * FROM `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth.tract_planning_mart`),
  STRUCT(3 AS top_k_features)
)
ORDER BY predicted_checkup_gap_pct_pts DESC;
```

---

## 4. Application & Deployment Architecture

- **Agent Package (`agent/` on `main` and `healthcare-assistant/agent/`):**
  - `agent/agent.py` defines `SYSTEM_PROMPT` and `handle_planning_request`.
  - `agent/tools/` provides `bq_client.py`, `ml_explain.py` (`query_ml_explain_predict`, `check_closure_proximity`), `triage_rules.py` (`match_tract_intervention`), and `equity_audit.py` (`run_post_output_equity_audit`).
  - `healthcare-assistant/agent/` provides the self-contained ADK agent package ready for `adk web . --allow_origins="*" --host 0.0.0.0 --port 8000` and independent Cloud Run deployment.
- **FastAPI Backend & Interactive UI (`app/main.py`, `app/planner_engine.py`, `app/static/`):**
  - Imports and runs `main`'s `agent/` directly for `/api/chat`, `/api/triage`, and `/api/impacted-tracts` while serving the interactive map, budget controls, and board memo dashboard at `/`.
- **Cloud Run Deployment:**
  - Service `a4i-telehealth-agent` in `us-central1` (`qwiklabs-gcp-00-bf8ffd42eeb5`):
    - Live URL: https://a4i-telehealth-agent-234163403341.us-central1.run.app

---

## 5. Key Milestones & Status

- [x] **M1:** Mississippi dataset loaded and verified in `ms_a4i_telehealth` (5 base tables).
- [x] **M2:** Leakage-free `v_tract_training_features` & `v_tract_features_keyed` built; 3 BQML models trained (`checkup_gap_model`, `checkup_gap_baseline_linear`, `checkup_gap_boosted_tree`).
- [x] **M3:** Spatial closure view (`v_closure_impact_tracts`), live explainability view (`v_tract_explain_predict`), and master serving mart (`tract_planning_mart`) verified.
- [x] **M4:** `app/` web UI wired directly to `main`'s `agent/` package with zero conflicting changes to `agent/`.
- [x] **M5:** FastAPI dashboard & ADK agent deployed to Google Cloud Run.
- [x] **M6:** Documentation (`README.md`, `plan-01.md`) aligned 1:1 with `ms_a4i_telehealth` and pushed to PR #4.
