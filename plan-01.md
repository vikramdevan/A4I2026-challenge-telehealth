# Implementation Plan 01: Mississippi Post-Facility Closure Triage Assistant

**Challenge:** Agents for Impact 2026 (A4I 2026)  
**Track:** 🏥 Post-Facility Closure  
**Target State:** Mississippi (`MS`, FIPS `28`) — **Only state in scope**  
**BigQuery Project & Schema:** `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth` — **Only schema used for this project**  
**Scope:** 65 Census Tracts (`47` Rural Delta + `18` Urban Hinds County)  
**Catalyst:** 18 rural hospital and safety-net clinic closures in the last 10 years  
**Live Deployment:** https://a4i-telehealth-agent-234163403341.us-central1.run.app

---

## 1. Executive Summary

When a rural hospital shuts down in the Mississippi Delta, virtual care is often offered as the universal remedy. However, in the five Delta counties studied (**Leflore, Coahoma, Bolivar, Washington, and Sunflower**), **21.3%** of broadband-serviceable locations lack adequate wireline service (`<25/3 Mbps`) and **14.7%** of households have no home internet. A tablet without signal sits unused in a drawer.

This project delivers an **AI Access-Equity Planning Assistant** built with **Google Cloud ADK**, **Gemini**, **BigQuery ML**, and **FastAPI on Cloud Run**. The assistant:
1. Evaluates all **65 Mississippi census tracts** (`47` rural Delta + `18` urban Hinds comparator) and their proximity to the **18 closed facilities** (`v_closure_impact_tracts`).
2. Predicts neighborhood routine checkup gaps (`checkup_gap_pct_pts`) using empirical CDC PLACES data (`checkup_gap_model`, `checkup_gap_baseline_linear`, `checkup_gap_boosted_tree`).
3. Uses `ML.EXPLAIN_PREDICT` (`v_tract_explain_predict` and `tract_planning_mart`) to explain the top structural barriers per tract.
4. Triages and allocates a **$1.8M** grant budget across **Mobile Health Clinic Vans** (`$95k`), **Wireline Infrastructure Subsidies** (`$85k`), **Community Telehealth Kiosks** (`$45k`), and **Cellular Tablet Kits** (`$35k`), enforcing dead-zone guardrails.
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
        V1["v_tract_training_features<br/>(65 rows, 12 cols · Leakage/Bias-Free)"]
        V2["v_closure_impact_tracts<br/>(1,170 rows, 11 cols · ST_DISTANCE <= 25km)"]
        M1["checkup_gap_model (LINEAR_REG, R²=0.778)<br/>checkup_gap_baseline_linear (R²=0.294)<br/>checkup_gap_boosted_tree (R²=0.902)"]
        V3["v_tract_explain_predict<br/>(65 rows, 7 cols · Top-3 ML.EXPLAIN_PREDICT)"]
        MART["tract_planning_mart<br/>(65 rows, 64 cols · Master Serving Table)"]
    end

    subgraph Layer3["3. Agent & Triage Engine (ADK + Gemini + MCP)"]
        ENG["agent/planner_engine.py<br/>• Dead-Zone Guardrails<br/>• Budget Optimization ($1.8M)<br/>• Post-Hoc Equity Audit"]
        ADK["agent/agent.py<br/>Google ADK + Gemini + BigQuery MCP"]
    end

    subgraph Layer4["4. Web App & Cloud Run Deployment"]
        API["app/main.py (FastAPI)"]
        UI["app/static/ (Interactive Dashboard)<br/>• Tract Priority Table & Map<br/>• Barrier Attribution Chips<br/>• Scenario Budget Controls & Memo"]
        USER(["Mississippi Rural Health & Broadband Planner"])
    end

    D1 & D2 & D3 & D4 --> V1
    D2 & D3 & D5 --> V2
    V1 --> M1
    M1 & V1 & D2 --> V3
    D1 & D2 & D3 & D4 & D5 & V1 & M1 --> MART

    MART & V2 & V3 --> ENG
    ENG --> ADK
    ADK --> API
    ENG --> API
    API --> UI
    USER <--> UI
```

---

## 3. Complete BigQuery Schema Reference (`ms_a4i_telehealth`)

All SQL objects live in `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth`.

### 3.1 Base & Materialized Tables (6 Total)

#### 1. `cdc_tract_health_utilization` (`65 rows`, `13 cols`)
- **Provenance:** 100% empirical CDC PLACES surveillance data.
- **Columns:** `census_tract_geoid`, `state_code`, `county_name`, `measurement_year`, `adults_18plus_count`, `routine_checkup_within_1yr_pct`, `state_mean_checkup_pct`, `checkup_gap_pct_pts` *(ML target)*, `uninsured_adults_pct`, `diabetes_pct`, `hypertension_pct`, `disability_pct`, `data_provenance`.

#### 2. `acs_income_and_device_ownership` (`65 rows`, `26 cols`)
- **Provenance:** Empirical U.S. Census ACS 5-year estimates.
- **Columns:** `census_tract_geoid`, `state_code`, `county_fips`, `county_name`, `total_population`, `total_households`, `median_household_income`, `population_below_poverty_count`, `poverty_status_denom_count`, `hh_wireline_broadband_count`, `hh_cellular_data_only_count`, `hh_no_internet_access_count`, `hh_no_computing_device_count`, `hh_no_vehicle_count`, `poverty_rate`, `no_vehicle_rate`, `assistance_rate`, `audit_black_share`, `audit_hispanic_share`, `audit_asian_share`, `audit_indigenous_share`, `audit_white_share`, `latitude`, `longitude`, `data_provenance`, `tract_geom`.

#### 3. `fcc_broadband_coverage_by_tract` (`65 rows`, `14 cols`)
- **Provenance:** Modeled Broadband Serviceable Location (BSL) counts calibrated to FCC BDC and ACS baselines.
- **Columns:** `census_tract_geoid`, `state_code`, `county_fips`, `county_name`, `rural_urban_context`, `total_bsl_locations`, `unserved_bsl_under_25_3_count`, `underserved_bsl_25_3_to_100_20_count`, `fiber_bsl_count`, `cable_dsl_bsl_count`, `fixed_wireless_bsl_count`, `satellite_only_bsl_count` *(excluded from ML due to exact collinearity with `unserved_bsl_under_25_3_count`)*, `isp_provider_count`, `data_provenance`.

#### 4. `active_health_facilities_registry` (`90 rows`, `14 cols`)
- **Provenance:** Empirical CMS NPPES Type-2 organizational facilities (54 statutory safety-net clinics) + HRSA HPSA scores.
- **Columns:** `facility_npi`, `state_code`, `county_name`, `city`, `zip_code`, `facility_name`, `taxonomy_code`, `facility_type`, `hpsa_primary_care_score`, `is_statutory_safety_net_clinic`, `latitude`, `longitude`, `data_provenance`, `facility_geom`.

#### 5. `historical_facility_closures_10yr` (`18 rows`, `13 cols`)
- **Provenance:** Empirical UNC Sheps Center rural hospital closures & deactivated CMS Type-2 clinic records.
- **Columns:** `closure_event_id`, `npi`, `state_code`, `county_name`, `city`, `facility_name`, `prior_facility_type`, `closure_year`, `closure_reason_or_status`, `latitude`, `longitude`, `data_provenance`, `closure_geom`.

#### 6. `tract_planning_mart` (`65 rows`, `64 cols`)
- **Provenance:** Materialized serving mart created by `scripts/create_views_and_mart.py`.
- **Purpose:** Consolidates every attribute needed for fast agent reasoning, budget optimization, dashboard rendering, and Equity Audits:
  - **Identifiers & Context:** `census_tract_geoid`, `state_code`, `county_name`, `county_fips`, `rural_urban_context`, `total_population`, `total_households`, `adults_18plus_count`, `median_household_income`, `latitude`, `longitude`, `tract_geojson`.
  - **Health & ML Outputs:** `routine_checkup_pct`, `state_mean_checkup_pct`, `actual_checkup_gap_pct_pts`, `predicted_checkup_gap_pct_pts`, `model_baseline_value`, `top_attributions` (top 5 `ML.EXPLAIN_PREDICT` drivers), `uninsured_adults_pct`, `diabetes_pct`, `hypertension_pct`, `disability_pct`.
  - **Connectivity & Device Barriers:** `total_bsl_locations`, `unserved_bsl_under_25_3_count`, `underserved_bsl_25_3_to_100_20_count`, `fiber_bsl_count`, `fixed_wireless_bsl_count`, `isp_provider_count`, `unserved_bsl_share`, `underserved_bsl_share`, `hh_wireline_broadband_count`, `hh_cellular_data_only_count`, `hh_no_internet_access_count`, `hh_no_computing_device_count`, `hh_no_vehicle_count`, `no_internet_share`, `cellular_only_share`, `no_device_share`, `no_vehicle_share`, `poverty_rate`.
  - **Spatial Proximity (Active Clinics & Closures):** `safety_net_within_5km`, `nearest_active_clinic_km`, `nearest_active_clinic_name`, `nearest_active_clinic_type`, `nearest_safety_net_km`, `nearest_safety_net_name`, `nearest_safety_net_type`, `nearest_safety_net_hpsa`, `nearest_closure_id`, `nearest_closure_km`, `nearest_closure_name`, `nearest_closure_type`, `nearest_closure_year`, `closures_within_25km`, `within_25km_closure_zone`, `closures_within_40km`.
  - **Provenance & Post-Hoc Equity Audit:** `cdc_provenance`, `acs_provenance`, `fcc_provenance`, `audit_black_share`, `audit_hispanic_share`, `audit_asian_share`, `audit_indigenous_share`, `audit_white_share`.

---

### 3.2 Analytical & Explainability Views (3 Total)

#### 1. `v_tract_training_features` (`65 rows`, `12 cols`)
- **Purpose:** Provides the clean, leakage-free, collinearity-free, race-free feature set for BigQuery ML training and inference.
- **Columns:** `census_tract_geoid`, `state_code`, `rural_urban_context`, `checkup_gap_pct_pts`, `unserved_bsl_share`, `no_internet_share`, `cellular_only_share`, `no_device_share`, `no_vehicle_share`, `poverty_rate`, `uninsured_adults_pct`, `nearest_safety_net_km`.
- **Guardrails Enforced:** Excludes `routine_checkup_within_1yr_pct`, `state_mean_checkup_pct`, `satellite_only_bsl_count`, and all `audit_*` demographic columns.

#### 2. `v_tract_explain_predict` (`65 rows`, `7 cols`)
- **Purpose:** Live SQL interface returning `checkup_gap_model` predictions alongside the **top 3 local feature attributions** (`ML.EXPLAIN_PREDICT`) per tract, joined with `county_name` from `acs_income_and_device_ownership`.
- **Live Definition:**
```sql
CREATE OR REPLACE VIEW `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth.v_tract_explain_predict` AS
SELECT
  ep.census_tract_geoid,
  acs.county_name,
  ep.rural_urban_context,
  ROUND(ep.checkup_gap_pct_pts, 2) AS actual_checkup_gap_pct_pts,
  ROUND(ep.predicted_checkup_gap_pct_pts, 2) AS predicted_checkup_gap_pct_pts,
  ROUND(ep.baseline_prediction_value, 2) AS baseline_prediction_value,
  ep.top_feature_attributions
FROM ML.EXPLAIN_PREDICT(
  MODEL `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth.checkup_gap_model`,
  (SELECT * FROM `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth.v_tract_training_features`),
  STRUCT(3 AS top_k_features)
) AS ep
INNER JOIN `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth.acs_income_and_device_ownership` AS acs
  USING (census_tract_geoid);
```

#### 3. `v_closure_impact_tracts` (`1,170 rows`, `11 cols`)
- **Purpose:** Pairwise spatial proximity view (`65 tracts × 18 historical closures`) computing straight-line distance (`distance_km`) and flagging `within_25km_impact_zone` (`ST_DISTANCE <= 25000` meters) for post-closure triage.
- **Columns:** `census_tract_geoid`, `county_name`, `rural_urban_context`, `closure_event_id`, `closed_facility`, `prior_facility_type`, `closed_facility_city`, `closed_facility_county`, `closure_year`, `distance_km`, `within_25km_impact_zone`.

---

### 3.3 BigQuery ML Models (3 Total)

All models predict **`checkup_gap_pct_pts`** (how many percentage points a tract's routine checkup prevalence trails the Mississippi state mean) and enable global explainability (`ENABLE_GLOBAL_EXPLAIN = TRUE`).

| Model | Algorithm | Split / Hyperparameters | Feature Count & Inputs | `ML.EVALUATE` | Role & Interpretability |
|---|---|---|---|---|---|
| **`checkup_gap_model`** | `LINEAR_REG` | `AUTO_SPLIT`, `l2_reg=0`, `max_iterations=20` | **9 features** (`rural_urban_context`, `unserved_bsl_share`, `no_internet_share`, `cellular_only_share`, `no_device_share`, `no_vehicle_share`, `poverty_rate`, `uninsured_adults_pct`, `nearest_safety_net_km`) | **R² = `0.778`**<br>MAE = `0.614`<br>MSE = `0.686` | **Production model** serving `v_tract_explain_predict`, `tract_planning_mart`, and the ADK planner. Additive linear attributions make per-tract barrier drivers directly transparent to grant boards. |
| **`checkup_gap_baseline_linear`** | `LINEAR_REG` | `NO_SPLIT`, `l2_reg=0`, `max_iterations=20` | Same **9 features** | **R² = `0.294`**<br>MAE = `1.119`<br>MSE = `2.178` | **Full-sample linear baseline** trained without holdout split for honest residual and variance comparison across all 65 tracts. |
| **`checkup_gap_boosted_tree`** | `BOOSTED_TREE_REGRESSOR` | `NO_SPLIT`, `l2_reg=1.5`, `max_tree_depth=2`, `max_iterations=15`, `learn_rate=0.3`, `subsample=0.8` | **12 features** (the 9 linear features + `diabetes_pct`, `nearest_closure_km`, `underserved_bsl_share`) | **R² = `0.902`**<br>MAE = `0.421`<br>MSE = `0.302` | **Nonlinear challenger model** capturing interactions between chronic disease (`diabetes_pct`), closure proximity (`nearest_closure_km`), and underserved broadband tiers (`underserved_bsl_share`). |

#### Practical Usage Notes for ML Consumers
- **Target Interpretation:** `predicted_checkup_gap_pct_pts > 0` means the tract's routine checkup rate is predicted to fall *below* the Mississippi state mean (higher intervention need).
- **Required Input Sources:**
  - `checkup_gap_model` & `checkup_gap_baseline_linear` → query against **`ms_a4i_telehealth.v_tract_training_features`** (9 features) or **`ms_a4i_telehealth.tract_planning_mart`**.
  - `checkup_gap_boosted_tree` → query against **`ms_a4i_telehealth.tract_planning_mart`** (supplies the 3 extra features: `diabetes_pct`, `nearest_closure_km`, `underserved_bsl_share`).
- **Model Selection Guidance:**
  - Default to **`checkup_gap_model`** (or precomputed `v_tract_explain_predict` / `tract_planning_mart`) for live agent allocations because it uses `AUTO_SPLIT` holdout evaluation and produces clean linear attributions.
  - Use **`checkup_gap_baseline_linear`** to benchmark full-sample linear error (`NO_SPLIT`, 65 rows) without holdout variance.
  - Use **`checkup_gap_boosted_tree`** for nonlinear challenger comparisons (note its `NO_SPLIT` training on 65 rows reflects in-sample fit rather than holdout generalization).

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

- **Agent & Planner Engine (`agent/agent.py`, `agent/planner_engine.py`):**
  - Connects to `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth` (via BigQuery client / MCP tools).
  - Applies deterministic intervention matching with strict dead-zone rules (`unserved_bsl_share >= 0.27` or `no_internet_share >= 0.19` blocks Cellular Tablet Kits).
  - Supports dynamic budget caps (default `$1.8M`), county filters, and tablet/kiosk/van constraints, followed by a post-hoc Equity Audit comparing prioritized tracts against the Mississippi baseline.
- **FastAPI Backend & Interactive UI (`app/main.py`, `app/static/`):**
  - Serves the interactive Mississippi Delta allocation dashboard, live chat with the ADK agent, barrier attribution breakdown, and board-ready memo export.
- **Cloud Run Deployment:**
  - Deployed via root `Dockerfile` to `us-central1` in project `qwiklabs-gcp-00-bf8ffd42eeb5`:
    - Service: `a4i-telehealth-agent`
    - URL: https://a4i-telehealth-agent-234163403341.us-central1.run.app

---

## 5. Key Milestones & Status

- [x] **M1:** Mississippi dataset loaded and verified in `ms_a4i_telehealth` (5 base tables).
- [x] **M2:** Leakage-free `v_tract_training_features` built and 3 BQML models trained (`checkup_gap_model`, `checkup_gap_baseline_linear`, `checkup_gap_boosted_tree`).
- [x] **M3:** Spatial closure view (`v_closure_impact_tracts`), live explainability view (`v_tract_explain_predict`), and master serving mart (`tract_planning_mart`) verified.
- [x] **M4:** Python ADK agent + planner engine built and verified end-to-end (`scripts/verify_e2e.py`).
- [x] **M5:** FastAPI dashboard & ADK agent deployed to Google Cloud Run.
- [x] **M6:** Documentation (`README.md`, `plan-01.md`) aligned 1:1 with `ms_a4i_telehealth` and pushed to PR #5.
