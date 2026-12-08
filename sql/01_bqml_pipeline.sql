-- =============================================================================
-- Implementation Plan 01 · BigQuery Views & BigQuery ML Models
-- Target Dataset: `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth`
-- State: Mississippi (`MS`, FIPS `28` — 47 Rural Delta + 18 Urban Hinds Tracts)
--
-- STRICT MODELING HYGIENE:
--   1. Leakage Prevention: Excludes `routine_checkup_within_1yr_pct` & `state_mean_checkup_pct`.
--   2. Collinearity Fix: Excludes `satellite_only_bsl_count` (identical to `unserved_bsl_under_25_3_count`).
--   3. Bias Guardrail: Excludes all five `audit_*` demographic columns from `v_tract_training_features`
--      and `CREATE MODEL` (joined strictly post-output in `run_equity_audit`).
-- =============================================================================

-- Phase 2.1: Leakage-Free, Collinearity-Free, Bias-Free Training Feature View
CREATE OR REPLACE VIEW `ms_a4i_telehealth.v_tract_training_features` AS
WITH clinic_dist AS (
  SELECT
    t.census_tract_geoid,
    ROUND(MIN(ST_DISTANCE(t.tract_geom, f.facility_geom)) / 1000.0, 2)
      AS nearest_active_clinic_km,
    ROUND(MIN(IF(f.is_statutory_safety_net_clinic,
                 ST_DISTANCE(t.tract_geom, f.facility_geom), NULL)) / 1000.0, 2)
      AS nearest_safety_net_km
  FROM `ms_a4i_telehealth.acs_income_and_device_ownership` AS t
  INNER JOIN `ms_a4i_telehealth.active_health_facilities_registry` AS f
    ON t.state_code = f.state_code
  GROUP BY 1
),
closure_dist AS (
  SELECT
    t.census_tract_geoid,
    ROUND(MIN(ST_DISTANCE(t.tract_geom, c.closure_geom)) / 1000.0, 2)
      AS nearest_closure_km,
    COUNTIF(ST_DISTANCE(t.tract_geom, c.closure_geom) <= 25000)
      AS closures_within_25km
  FROM `ms_a4i_telehealth.acs_income_and_device_ownership` AS t
  LEFT JOIN `ms_a4i_telehealth.historical_facility_closures_10yr` AS c
    ON t.state_code = c.state_code
  GROUP BY 1
)
SELECT
  u.census_tract_geoid,
  u.state_code,
  b.county_name,
  b.rural_urban_context,
  -- Prediction target: percentage points below MS state baseline (+ = worse checkup utilization)
  u.checkup_gap_pct_pts,
  -- Connectivity & device features (normalized shares; satellite_only_bsl_count dropped)
  ROUND(SAFE_DIVIDE(b.unserved_bsl_under_25_3_count, b.total_bsl_locations), 4) AS unserved_bsl_share,
  ROUND(SAFE_DIVIDE(b.underserved_bsl_25_3_to_100_20_count, b.total_bsl_locations), 4) AS underserved_bsl_share,
  ROUND(SAFE_DIVIDE(a.hh_no_internet_access_count, a.total_households), 4) AS no_internet_share,
  ROUND(SAFE_DIVIDE(a.hh_cellular_data_only_count, a.total_households), 4) AS cellular_only_share,
  ROUND(SAFE_DIVIDE(a.hh_no_computing_device_count, a.total_households), 4) AS no_device_share,
  -- Mobility, economic, insurance & chronic-care context
  ROUND(SAFE_DIVIDE(a.hh_no_vehicle_count, a.total_households), 4) AS no_vehicle_share,
  ROUND(a.poverty_rate, 4) AS poverty_rate,
  ROUND(u.uninsured_adults_pct, 4) AS uninsured_adults_pct,
  ROUND(u.diabetes_pct, 4) AS diabetes_pct,
  -- Spatial GIS access & post-closure shock features
  d.nearest_safety_net_km,
  cl.nearest_closure_km
FROM `ms_a4i_telehealth.cdc_tract_health_utilization` AS u
INNER JOIN `ms_a4i_telehealth.acs_income_and_device_ownership` AS a USING (census_tract_geoid)
INNER JOIN `ms_a4i_telehealth.fcc_broadband_coverage_by_tract` AS b USING (census_tract_geoid)
INNER JOIN clinic_dist AS d USING (census_tract_geoid)
LEFT JOIN closure_dist AS cl USING (census_tract_geoid);


-- Phase 2.2: Primary Explainable BigQuery ML Model (LINEAR_REG + TRANSFORM pass-through)
-- Using TRANSFORM(* EXCEPT(census_tract_geoid, state_code, county_name)) allows
-- `SELECT * FROM v_tract_training_features` without ID memorization while preserving IDs in ML.EXPLAIN_PREDICT!
CREATE OR REPLACE MODEL `ms_a4i_telehealth.checkup_gap_model`
TRANSFORM(
  * EXCEPT (census_tract_geoid, state_code, county_name)
)
OPTIONS(
  model_type = 'LINEAR_REG',
  input_label_cols = ['checkup_gap_pct_pts'],
  l2_reg = 0.5,
  data_split_method = 'NO_SPLIT',
  enable_global_explain = TRUE
) AS
SELECT * FROM `ms_a4i_telehealth.v_tract_training_features`;


-- Phase 2.3: Tree-Based Benchmark Model (`BOOSTED_TREE_REGRESSOR` for honest family comparison)
CREATE OR REPLACE MODEL `ms_a4i_telehealth.checkup_gap_boosted_tree`
TRANSFORM(
  * EXCEPT (census_tract_geoid, state_code, county_name)
)
OPTIONS(
  model_type = 'BOOSTED_TREE_REGRESSOR',
  input_label_cols = ['checkup_gap_pct_pts'],
  max_tree_depth = 2,
  subsample = 0.8,
  l2_reg = 1.5,
  max_iterations = 15,
  data_split_method = 'NO_SPLIT',
  enable_global_explain = TRUE
) AS
SELECT * FROM `ms_a4i_telehealth.v_tract_training_features`;


-- Phase 2.4: Live Per-Tract Attribution View (`top_k_features = 3`)
CREATE OR REPLACE VIEW `ms_a4i_telehealth.v_tract_explain_predict` AS
SELECT
  census_tract_geoid,
  county_name,
  rural_urban_context,
  ROUND(checkup_gap_pct_pts, 2) AS actual_checkup_gap_pct_pts,
  ROUND(predicted_checkup_gap_pct_pts, 2) AS predicted_checkup_gap_pct_pts,
  ROUND(baseline_prediction_value, 2) AS baseline_prediction_value,
  top_feature_attributions
FROM ML.EXPLAIN_PREDICT(
  MODEL `ms_a4i_telehealth.checkup_gap_model`,
  (SELECT * FROM `ms_a4i_telehealth.v_tract_training_features`),
  STRUCT(3 AS top_k_features)
);


-- Phase 3.1: Spatial GIS Closure Impact View (25 km impact zone + full closure pairs)
CREATE OR REPLACE VIEW `ms_a4i_telehealth.v_closure_impact_tracts` AS
SELECT
  t.census_tract_geoid,
  t.county_name,
  b.rural_urban_context,
  c.closure_event_id,
  c.facility_name AS closed_facility,
  c.prior_facility_type,
  c.city AS closed_facility_city,
  c.county_name AS closed_facility_county,
  c.closure_year,
  ROUND(ST_DISTANCE(t.tract_geom, c.closure_geom) / 1000.0, 2) AS distance_km,
  ST_DISTANCE(t.tract_geom, c.closure_geom) <= 25000 AS within_25km_impact_zone
FROM `ms_a4i_telehealth.acs_income_and_device_ownership` AS t
INNER JOIN `ms_a4i_telehealth.fcc_broadband_coverage_by_tract` AS b USING (census_tract_geoid)
CROSS JOIN `ms_a4i_telehealth.historical_facility_closures_10yr` AS c;
