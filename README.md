# Digital Connectivity & Telehealth Access Equity — Mississippi Delta ("The Offline Community")

> **Agents for Impact 2026 (A4I 2026)** — Mississippi Post-Facility Closure Triage & Allocation Assistant  
> **Target State:** Mississippi (`MS`, FIPS `28`) — **Only state in scope**  
> **BigQuery Schema:** `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth` — **Only schema used for this project**  
> **Live Cloud Run App:** https://a4i-telehealth-agent-l2k7yfjn7q-uc.a.run.app (alias: https://a4i-telehealth-agent-234163403341.us-central1.run.app)

---

## 1. Executive Summary & Problem Context

Mississippi's Delta has lost **18 rural hospitals and safety-net clinics** over the past decade. After every closure, virtual care is routinely promised as the universal replacement. Yet across the five rural Delta counties studied (**Leflore, Coahoma, Bolivar, Washington, and Sunflower**, paired with urban comparator **Hinds County**), **21.3%** of broadband-serviceable locations lack adequate wireline service (`<25/3 Mbps`) and **14.7%** of households have no home internet at all.

In those communities, telehealth only works when households have:
1. Reliable wireline broadband or cellular reception,
2. An internet-enabled computing device, and
3. Transportation when in-person follow-up care is required.

This project delivers an **AI Access-Equity Planning Assistant** built on **BigQuery**, **BigQuery ML**, **Google ADK + Gemini + MCP**, and **FastAPI / Cloud Run**. It helps a regional rural-health and digital-equity planner allocate a fixed **$1.8M** grant budget across **65 Mississippi census tracts** (`47` rural Delta + `18` urban Hinds County) between:
- **Wireline Infrastructure Subsidies** — for tracts with high unserved broadband serviceable locations (`unserved_bsl_share`),
- **Cellular-Enabled Tablet Kits** — strictly for connected/LTE-capable tracts with high device poverty (`cellular_only_share` + `no_device_share`); never sent to offline dead zones,
- **Community Telehealth Kiosks** — for tracts with nearby active statutory safety-net anchor clinics (`nearest_safety_net_km` / `km_to_nearest_clinic`), and
- **Mobile Health Clinic Vans** — for double-jeopardy offline deserts near closed facilities with severe broadband, device, and vehicle barriers.

---

## 2. Mississippi Scope Snapshot (`ms_a4i_telehealth`)

| Metric | Mississippi (`MS`, FIPS `28`) |
|---|---:|
| **Rural Delta Counties (5)** | Leflore, Coahoma, Bolivar, Washington, Sunflower |
| **Urban Comparator County (1)** | Hinds County |
| **Total Census Tracts** | **65** (`47` Rural + `18` Urban) |
| **Unserved BSLs (`<25/3 Mbps`)** | **21.3%** |
| **Households Without Home Internet** | **14.7%** |
| **Active Health Facilities (Safety-Net)** | **90** (`54` statutory safety-net clinics) |
| **10-Year Historical Facility Closures** | **18** |

---

## 3. BigQuery Schema Documentation (`ms_a4i_telehealth`)

All data, feature engineering, spatial proximity calculations, ML training, and explainability live exclusively in:
```text
qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth
```

- **Full Column-by-Column Data Dictionary (types, units/scales, provenance, guardrails):** [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md)
- **Agent Context Reference:** [`AGENTS.md`](AGENTS.md)
- **Apply Native BigQuery Column Descriptions:** [`sql/02_apply_column_descriptions.sql`](sql/02_apply_column_descriptions.sql)

### 3.1 Tables (6 Total)

| Table Name | Rows | Cols | Grain | Provenance | Purpose & Key Columns Available |
|---|---:|---:|---|---|---|
| **`cdc_tract_health_utilization`** | 65 | 13 | 1 row / tract | **100% Empirical** (CDC PLACES) | Holds the ML target (`checkup_gap_pct_pts`) plus empirical routine checkup rate (`routine_checkup_within_1yr_pct`), state mean (`state_mean_checkup_pct`), adult population (`adults_18plus_count`), and health burden indicators (`uninsured_adults_pct`, `diabetes_pct`, `hypertension_pct`, `disability_pct`, `measurement_year`, `data_provenance`). |
| **`acs_income_and_device_ownership`** | 65 | 26 | 1 row / tract | **Empirical Public Record** (U.S. Census ACS) | Socioeconomic, connectivity, device, and transit barriers: `total_population`, `total_households`, `median_household_income`, `poverty_rate`, `no_vehicle_rate`, `assistance_rate`, household counts (`hh_wireline_broadband_count`, `hh_cellular_data_only_count`, `hh_no_internet_access_count`, `hh_no_computing_device_count`, `hh_no_vehicle_count`), geometry (`latitude`, `longitude`, `tract_geom`), and post-hoc Equity Audit shares (`audit_black_share`, `audit_hispanic_share`, `audit_asian_share`, `audit_indigenous_share`, `audit_white_share`). |
| **`fcc_broadband_coverage_by_tract`** | 65 | 14 | 1 row / tract | **Modeled** (Calibrated to FCC BDC & ACS) | Broadband infrastructure counts per tract: `rural_urban_context`, `total_bsl_locations`, `unserved_bsl_under_25_3_count`, `underserved_bsl_25_3_to_100_20_count`, `fiber_bsl_count`, `cable_dsl_bsl_count`, `fixed_wireless_bsl_count`, `satellite_only_bsl_count`, `isp_provider_count`, `data_provenance`. |
| **`active_health_facilities_registry`** | 90 | 14 | 1 row / organization | **Empirical Public Record** (CMS NPPES Type-2 & HRSA) | Active organizational clinics/hospitals (zero individual clinicians): `facility_npi`, `facility_name`, `facility_type`, `taxonomy_code`, `county_name`, `city`, `zip_code`, `hpsa_primary_care_score`, `is_statutory_safety_net_clinic`, `latitude`, `longitude`, `facility_geom`. |
| **`historical_facility_closures_10yr`** | 18 | 13 | 1 row / closure | **Empirical Public Record** (UNC Sheps Center & CMS) | Documented 10-year rural hospital and clinic closures in Mississippi: `closure_event_id`, `npi`, `facility_name`, `prior_facility_type`, `closure_year`, `closure_reason_or_status`, `county_name`, `city`, `latitude`, `longitude`, `closure_geom`. |
| **`tract_planning_mart`** | 65 | 64 | 1 row / tract | **Derived Materialized Mart** | Single serving table powering the interactive web dashboard and nonlinear model evaluation. Joins all 5 base tables with `checkup_gap_model` predictions (`predicted_checkup_gap_pct_pts`, `model_baseline_value`, `top_attributions`), computed ACS/FCC shares (`unserved_bsl_share`, `underserved_bsl_share`, `no_internet_share`, `cellular_only_share`, `no_device_share`, `no_vehicle_share`), spatial proximity to nearest active clinic, nearest safety-net clinic, and nearest closure (`nearest_safety_net_km`, `safety_net_within_5km`, `nearest_closure_km`, `closures_within_25km`, `within_25km_closure_zone`, `closures_within_40km`), `tract_geojson`, provenance tags, and `audit_*` demographic columns. |

---

### 3.2 Views (4 Total)

| View Name | Rows | Cols | Purpose & Logic |
|---|---:|---:|---|
| **`v_tract_training_features`** | 65 | 13 | **Leakage-free, collinearity-free, race-free ML feature view.** Joins `cdc_tract_health_utilization`, `acs_income_and_device_ownership`, `fcc_broadband_coverage_by_tract`, and `nearest_safety_net_km` via `ST_DISTANCE(ST_CENTROID(tract_geom), facility_geom)`. Exposes `census_tract_geoid`, `state_code`, `rural_urban_context`, `is_rural`, target `checkup_gap_pct_pts`, and 8 numeric features (`unserved_bsl_share`, `no_internet_share`, `cellular_only_share`, `no_device_share`, `no_vehicle_share`, `poverty_rate`, `uninsured_adults_pct`, `nearest_safety_net_km`). |
| **`v_tract_features_keyed`** | 65 | 16 | **Extended keyed feature & percentile-triage view** adding `county_name`, `km_to_nearest_clinic`, `diabetes_pct`, and `hypertension_pct` on top of `v_tract_training_features` (100% leakage-free and `audit_*`-free) for tract-level barrier inspection and ranking. |
| **`v_tract_explain_predict`** | 65 | 7 | **Live per-tract barrier attribution view.** Wraps `ML.EXPLAIN_PREDICT(MODEL ms_a4i_telehealth.checkup_gap_model, ..., STRUCT(3 AS top_k_features))` over `v_tract_training_features` joined with `county_name` from `acs_income_and_device_ownership`. Returns `census_tract_geoid`, `county_name`, `rural_urban_context`, `actual_checkup_gap_pct_pts`, `predicted_checkup_gap_pct_pts`, `baseline_prediction_value`, and `top_feature_attributions`. |
| **`v_closure_impact_tracts`** | 1,170 | 11 | **Spatial closure-impact lookup view** (`65 tracts × 18 closures`). Cross-joins `acs_income_and_device_ownership` and `fcc_broadband_coverage_by_tract` against `historical_facility_closures_10yr`, computing `distance_km` via `ST_DISTANCE(tract_geom, closure_geom) / 1000.0` and flagging `within_25km_impact_zone` (`<= 25 km`). |

---

### 3.3 BigQuery ML Models (3 Total)

All three models predict **`checkup_gap_pct_pts`** (percentage points a census tract's annual routine checkup rate falls below the Mississippi state mean; `> 0` means worse preventive care utilization) and have `ENABLE_GLOBAL_EXPLAIN = TRUE`.

| Model Name | Type | Split / Training Config | Input Features | `ML.EVALUATE` Metrics | What It Predicts & Role |
|---|---|---|---|---|---|
| **`checkup_gap_model`** *(Primary Production Model)* | `LINEAR_REG` | `L2 = 0.5`, `ENABLE_GLOBAL_EXPLAIN = TRUE` (all 65 MS tracts) | **9 structural features** from `v_tract_training_features`: `rural_urban_context`, `unserved_bsl_share`, `no_internet_share`, `cellular_only_share`, `no_device_share`, `no_vehicle_share`, `poverty_rate`, `uninsured_adults_pct`, `nearest_safety_net_km` | **R² = `0.294`**<br>MAE = `1.119`<br>MSE = `2.178` | Predicts `predicted_checkup_gap_pct_pts` and powers live `ML.EXPLAIN_PREDICT` attributions in `v_tract_explain_predict`, `tract_planning_mart`, the dashboard, and the ADK agent (`agent/`). Realistic non-leaked empirical fit. |
| **`cand_core_rural`** *(Rural Stability Validation — see [`MODEL_CARD.md`](MODEL_CARD.md))* | `LINEAR_REG` | `NO_SPLIT`, `l2_reg = 1.0`, `WHERE is_rural = 1.0` (`n = 47` rural Delta tracts) | **2 core rural barriers**: `cellular_only_share`, `nearest_safety_net_km` | **R² = `0.136`**<br>MAE = `1.033`<br>MSE = `1.753` | Leave-one-county-out stability benchmark across all 5 Delta counties (`Leflore, Coahoma, Bolivar, Washington, Sunflower`); confirms positive directional stability for cellular reliance and clinic distance under every county holdout. |
| **`checkup_gap_baseline_linear`** | `LINEAR_REG` | `NO_SPLIT` (full 65-tract unadjusted fit) | Same **9 features** as `checkup_gap_model` | **R² = `0.294`**<br>MAE = `1.119`<br>MSE = `2.178` | Unadjusted Section 13 linear benchmark confirming linear fit stability across all 65 MS tracts. |
| **`checkup_gap_boosted_tree`** *(Deprecated Challenger)* | `BOOSTED_TREE_REGRESSOR` | `NO_SPLIT`, `l2_reg = 1.5`, `max_tree_depth = 2`, `max_iterations = 15`, `subsample = 0.8` | **12 features** (9 linear features + `diabetes_pct`, `nearest_closure_km`, `underserved_bsl_share`) | **R² = `0.902`** *(in-sample, `NO_SPLIT`)*<br>MAE = `0.421` | **Deprecated for production** (see [`MODEL_CARD.md`](MODEL_CARD.md)): retained only as a diagnostic comparison showing how `NO_SPLIT` on 65 rows plus chronic-outcome confounder `diabetes_pct` inflates in-sample R². |

#### Consumer Guide: How to Call & Interpret Each Model

- **Output Meaning (`predicted_checkup_gap_pct_pts`):** Predicted percentage points by which a tract's annual routine checkup rate falls *below* the Mississippi state mean. Positive (`> 0`) = worse preventive-care utilization (higher priority); negative (`< 0`) = better than state average.
- **Attribution Meaning (`top_feature_attributions`):** Each feature's `attribution` is its additive contribution (in percentage points) relative to `baseline_prediction_value`. Positive values push the predicted checkup gap *worse*; negative values reduce the gap.
- **Important Input Table Requirement:**
  - `checkup_gap_model` and `checkup_gap_baseline_linear` expect the **9 features** in **`ms_a4i_telehealth.v_tract_training_features`** (also present in `v_tract_features_keyed` and `tract_planning_mart`).
  - `checkup_gap_boosted_tree` expects **12 features** (adding `diabetes_pct`, `nearest_closure_km`, and `underserved_bsl_share`). Pass **`ms_a4i_telehealth.tract_planning_mart`** — querying it against `v_tract_training_features` will fail for missing those 3 columns.
- **When to Use Which Model:**
  - Use **`checkup_gap_model`** (or pre-joined `v_tract_explain_predict` / `tract_planning_mart`) for **production planning, agent reasoning, and board memos** — honest empirical linear fit (`R² = 0.294`, `MAE = 1.119`) with transparent per-tract barrier weights.
  - Cite **`cand_core_rural`** (`R² = 0.136`, `MAE = 1.033`, [`MODEL_CARD.md`](MODEL_CARD.md)) for **leave-one-county-out stability proof** across the 5 rural Delta counties.
  - Do **not** use **`checkup_gap_boosted_tree`** for production allocation — it is retained strictly as a diagnostic challenger demonstrating why in-sample `NO_SPLIT` on 65 tracts with `diabetes_pct` overfits (`R² = 0.902`).

```sql
-- 1. Production predictions + top-3 local attributions (linear model)
SELECT *
FROM `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth.v_tract_explain_predict`
ORDER BY predicted_checkup_gap_pct_pts DESC;

-- 2. Nonlinear challenger predictions + top-3 attributions (boosted tree — requires tract_planning_mart)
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

-- 3. Global feature importance or evaluation metrics for any of the 3 models
SELECT * FROM ML.GLOBAL_EXPLAIN(MODEL `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth.checkup_gap_model`);
SELECT * FROM ML.EVALUATE(MODEL `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth.checkup_gap_model`);
```

---

## 4. Critical Methodological Guardrails

1. **Zero Target Leakage:** `routine_checkup_within_1yr_pct` and `state_mean_checkup_pct` are excluded from all training views and models (since `checkup_gap_pct_pts = state_mean_checkup_pct - routine_checkup_within_1yr_pct`, including them causes trivial `R² = 1.0` leakage).
2. **Zero Collinearity:** `satellite_only_bsl_count` is dropped because it equals `unserved_bsl_under_25_3_count` on every row of the modeled FCC table; keeping both splits `ML.EXPLAIN_PREDICT` weights arbitrarily.
3. **Zero Algorithmic Bias (Post-Hoc Equity Audit):** All `audit_*` race/ethnicity columns (`audit_black_share`, `audit_hispanic_share`, `audit_asian_share`, `audit_indigenous_share`, `audit_white_share`) are strictly excluded from model training and joined **only after** triage/allocation to audit demographic reach against the Mississippi baseline.
4. **Dead-Zone Safety Rule:** Cellular Tablet Kits are never recommended in connectivity dead zones; double-jeopardy tracts receive Mobile Clinic Vans or Wireline Subsidies.
5. **String FIPS Preservation:** `census_tract_geoid` (11 chars) and `county_fips` (5 chars) are stored as `STRING` throughout.

---

## 5. Repository Structure & Technology Stack

- **`agent/`**: Team ADK & BigQuery ML triage agent package (`agent/agent.py` + `agent/tools/` modules: `bq_client.py`, `ml_explain.py`, `triage_rules.py`, `equity_audit.py`).
- **`healthcare-assistant/`**: Dedicated healthcare assistant package with nested `agent/` directory, full setup instructions, and Cloud Run deployment scripts (see [`healthcare-assistant/README.md`](healthcare-assistant/README.md)).
- **`app/`**: Interactive FastAPI web UI (`app/main.py`, `app/planner_engine.py`, `app/static/*`) wired directly to `agent/` for conversational ADK triage alongside live budget scenario simulation, spatial map rendering, and board memo generation.
- **`sql/` & `scripts/`**: BigQuery ML & view DDL (`sql/01_bqml_pipeline.sql`), model training (`scripts/build_bqml.py`), view & mart materialization (`scripts/create_views_and_mart.py`), SQL reference queries (`scripts/01..05_*.sql`), and data loader (`scripts/load.sh`).
- **`Dockerfile` & `requirements.txt`**: Containerized deployment for **Google Cloud Run** (`us-central1`, project `qwiklabs-gcp-00-bf8ffd42eeb5`).

### Quick Start: Launching ADK Web UI
To launch the interactive ADK Web UI locally or in Cloud Shell:
```bash
# In healthcare-assistant/agent or agent/
cd healthcare-assistant/agent
pip install -r requirements.txt

# For Cloud Shell / remote proxy environments (prevents 403 Forbidden on chunk JS files):
adk web . --allow_origins="*" --host 0.0.0.0 --port 8000
```

---

## 6. Automated Testing & Cloud Run Deployment

### 6.1 Running the Automated Test Suite
The standalone test suite validates frontend assets, BigQuery ML model diagnostics ($R^2$ honesty & zero target leakage), spatial and budget constraints, dead-zone safety guardrails, and conversational ADK agent endpoints.

```bash
# Run against the default live Cloud Run deployment (zero external pip dependencies):
python3 tests/test_live_app.py

# Or target a local/staging instance:
TARGET_URL="http://localhost:8080" python3 tests/test_live_app.py
```

### 6.2 Safe Deploy Script (`deploy.sh`)
`deploy.sh` executes pre-flight checks, runs pre-deploy regression tests, deploys container source to Google Cloud Run (`us-central1`), and verifies live health via the automated test suite before exiting:

```bash
chmod +x deploy.sh
./deploy.sh
```

See [plan.md](plan.md) for the full architecture diagram, live BigQuery SQL definitions, and implementation checklist.
