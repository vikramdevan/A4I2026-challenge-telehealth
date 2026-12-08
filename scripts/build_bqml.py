#!/usr/bin/env python3
"""Executes Implementation Plan 01 BigQuery views, BigQuery ML models, and planning mart
against `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth`.
"""

import os
from pathlib import Path
import socket
import time

socket.getaddrinfo("bigquery.googleapis.com", 443)
from google.cloud import bigquery

_LOCAL_ADC = Path("/Users/boconnor/opt/anaconda3/envs/gcp-hackathon/gcloud/application_default_credentials.json")
if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") and _LOCAL_ADC.is_file():
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(_LOCAL_ADC)

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "qwiklabs-gcp-00-bf8ffd42eeb5")
DATASET = os.environ.get("A4I_DATASET", "ms_a4i_telehealth")
LOCATION = os.environ.get("A4I_LOCATION", "US")

bq = bigquery.Client(project=PROJECT, location=LOCATION)
S = f"{PROJECT}.{DATASET}"


def run_sql(label: str, sql: str):
    t0 = time.time()
    print(f"[{label}] running...")
    job = bq.query(sql)
    res = job.result()
    print(f"[{label}] done in {time.time() - t0:.1f}s")
    return res


def main():
    # 1. Phase 2.1: Leakage-free, collinearity-free, race-free feature view
    #    Note: Uses polygon-to-point ST_DISTANCE(t.tract_geom, ...) per Implementation Plan 01!
    run_sql(
        "VIEW v_tract_training_features",
        f"""
        CREATE OR REPLACE VIEW `{S}.v_tract_training_features` AS
        WITH clinic_dist AS (
          SELECT
            t.census_tract_geoid,
            ROUND(MIN(ST_DISTANCE(t.tract_geom, f.facility_geom)) / 1000.0, 2)
              AS nearest_active_clinic_km,
            ROUND(MIN(IF(f.is_statutory_safety_net_clinic,
                         ST_DISTANCE(t.tract_geom, f.facility_geom), NULL)) / 1000.0, 2)
              AS nearest_safety_net_km
          FROM `{S}.acs_income_and_device_ownership` AS t
          INNER JOIN `{S}.active_health_facilities_registry` AS f
            ON t.state_code = f.state_code
          GROUP BY 1
        ),
        closure_dist AS (
          SELECT
            t.census_tract_geoid,
            ROUND(MIN(ST_DISTANCE(t.tract_geom, c.closure_geom)) / 1000.0, 2)
              AS nearest_closure_km
          FROM `{S}.acs_income_and_device_ownership` AS t
          LEFT JOIN `{S}.historical_facility_closures_10yr` AS c
            ON t.state_code = c.state_code
          GROUP BY 1
        )
        SELECT
          u.census_tract_geoid,
          u.state_code,
          b.county_name,
          b.rural_urban_context,
          u.checkup_gap_pct_pts,
          ROUND(SAFE_DIVIDE(b.unserved_bsl_under_25_3_count, b.total_bsl_locations), 4) AS unserved_bsl_share,
          ROUND(SAFE_DIVIDE(b.underserved_bsl_25_3_to_100_20_count, b.total_bsl_locations), 4) AS underserved_bsl_share,
          ROUND(SAFE_DIVIDE(a.hh_no_internet_access_count, a.total_households), 4) AS no_internet_share,
          ROUND(SAFE_DIVIDE(a.hh_cellular_data_only_count, a.total_households), 4) AS cellular_only_share,
          ROUND(SAFE_DIVIDE(a.hh_no_computing_device_count, a.total_households), 4) AS no_device_share,
          ROUND(SAFE_DIVIDE(a.hh_no_vehicle_count, a.total_households), 4) AS no_vehicle_share,
          ROUND(a.poverty_rate, 4) AS poverty_rate,
          ROUND(u.uninsured_adults_pct, 4) AS uninsured_adults_pct,
          ROUND(u.diabetes_pct, 4) AS diabetes_pct,
          d.nearest_safety_net_km,
          cl.nearest_closure_km
        FROM `{S}.cdc_tract_health_utilization` AS u
        INNER JOIN `{S}.acs_income_and_device_ownership` AS a USING (census_tract_geoid)
        INNER JOIN `{S}.fcc_broadband_coverage_by_tract` AS b USING (census_tract_geoid)
        INNER JOIN clinic_dist AS d USING (census_tract_geoid)
        LEFT JOIN closure_dist AS cl USING (census_tract_geoid)
        """,
    )

    # 2. Phase 2.2: Primary Explainable Model (LINEAR_REG with TRANSFORM pass-through)
    run_sql(
        "MODEL checkup_gap_model (LINEAR_REG)",
        f"""
        CREATE OR REPLACE MODEL `{S}.checkup_gap_model`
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
        SELECT * FROM `{S}.v_tract_training_features`
        """,
    )

    # 3. Phase 2.3: Boosted Tree Regressor Benchmark Model (Layer 2 diagram: LINEAR_REG / BOOSTED_TREE)
    run_sql(
        "MODEL checkup_gap_boosted_tree (BOOSTED_TREE_REGRESSOR)",
        f"""
        CREATE OR REPLACE MODEL `{S}.checkup_gap_boosted_tree`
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
        SELECT * FROM `{S}.v_tract_training_features`
        """,
    )

    # 4. Phase 2.4: Live ML.EXPLAIN_PREDICT view (top_k_features = 3)
    run_sql(
        "VIEW v_tract_explain_predict",
        f"""
        CREATE OR REPLACE VIEW `{S}.v_tract_explain_predict` AS
        SELECT
          census_tract_geoid,
          county_name,
          rural_urban_context,
          ROUND(checkup_gap_pct_pts, 2) AS actual_checkup_gap_pct_pts,
          ROUND(predicted_checkup_gap_pct_pts, 2) AS predicted_checkup_gap_pct_pts,
          ROUND(baseline_prediction_value, 2) AS baseline_prediction_value,
          top_feature_attributions
        FROM ML.EXPLAIN_PREDICT(
          MODEL `{S}.checkup_gap_model`,
          (SELECT * FROM `{S}.v_tract_training_features`),
          STRUCT(3 AS top_k_features)
        )
        """,
    )

    # 5. Phase 3.1: Spatial GIS 25 km Closure Impact View
    run_sql(
        "VIEW v_closure_impact_tracts",
        f"""
        CREATE OR REPLACE VIEW `{S}.v_closure_impact_tracts` AS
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
        FROM `{S}.acs_income_and_device_ownership` AS t
        INNER JOIN `{S}.fcc_broadband_coverage_by_tract` AS b USING (census_tract_geoid)
        CROSS JOIN `{S}.historical_facility_closures_10yr` AS c
        """,
    )

    # 6. Materialize enriched planning mart for instant UI + ADK triage engine
    run_sql(
        "TABLE tract_planning_mart",
        f"""
        CREATE OR REPLACE TABLE `{S}.tract_planning_mart` AS
        WITH explained AS (
          SELECT
            census_tract_geoid,
            ROUND(predicted_checkup_gap_pct_pts, 3) AS predicted_checkup_gap_pct_pts,
            ROUND(baseline_prediction_value, 3) AS model_baseline_value,
            ARRAY(
              SELECT AS STRUCT
                attr.feature AS feature,
                ROUND(attr.attribution, 4) AS attribution
              FROM UNNEST(top_feature_attributions) AS attr
              ORDER BY ABS(attr.attribution) DESC
            ) AS top_attributions
          FROM ML.EXPLAIN_PREDICT(
            MODEL `{S}.checkup_gap_model`,
            (SELECT * FROM `{S}.v_tract_training_features`),
            STRUCT(5 AS top_k_features)
          )
        ),
        nearest_fac AS (
          SELECT
            t.census_tract_geoid,
            COUNTIF(f.is_statutory_safety_net_clinic AND ST_DISTANCE(t.tract_geom, f.facility_geom) <= 5000)
              AS safety_net_within_5km,
            ARRAY_AGG(
              STRUCT(
                f.facility_name,
                f.facility_type,
                f.city,
                f.hpsa_primary_care_score,
                ROUND(ST_DISTANCE(t.tract_geom, f.facility_geom) / 1000.0, 2) AS dist_km
              )
              ORDER BY ST_DISTANCE(t.tract_geom, f.facility_geom) ASC
              LIMIT 1
            )[OFFSET(0)] AS closest_active_facility,
            ARRAY_AGG(
              IF(f.is_statutory_safety_net_clinic,
                STRUCT(
                  f.facility_name,
                  f.facility_type,
                  f.city,
                  f.hpsa_primary_care_score,
                  ROUND(ST_DISTANCE(t.tract_geom, f.facility_geom) / 1000.0, 2) AS dist_km
                ),
                NULL
              ) IGNORE NULLS
              ORDER BY ST_DISTANCE(t.tract_geom, f.facility_geom) ASC
              LIMIT 1
            )[OFFSET(0)] AS closest_safety_net
          FROM `{S}.acs_income_and_device_ownership` t
          JOIN `{S}.active_health_facilities_registry` f
            ON t.state_code = f.state_code
          GROUP BY 1
        ),
        nearest_clos AS (
          SELECT
            t.census_tract_geoid,
            COUNTIF(ST_DISTANCE(t.tract_geom, c.closure_geom) <= 25000) AS closures_within_25km,
            COUNTIF(ST_DISTANCE(t.tract_geom, c.closure_geom) <= 40000) AS closures_within_40km,
            ARRAY_AGG(
              STRUCT(
                c.closure_event_id,
                c.facility_name,
                c.prior_facility_type,
                c.city,
                c.closure_year,
                ROUND(ST_DISTANCE(t.tract_geom, c.closure_geom) / 1000.0, 2) AS dist_km
              )
              ORDER BY ST_DISTANCE(t.tract_geom, c.closure_geom) ASC
              LIMIT 1
            )[OFFSET(0)] AS closest_closure
          FROM `{S}.acs_income_and_device_ownership` t
          JOIN `{S}.historical_facility_closures_10yr` c
            ON t.state_code = c.state_code
          GROUP BY 1
        )
        SELECT
          v.census_tract_geoid,
          v.state_code,
          v.county_name,
          a.county_fips,
          v.rural_urban_context,
          a.total_population,
          a.total_households,
          u.adults_18plus_count,
          ROUND(a.median_household_income, 0) AS median_household_income,
          ROUND(u.routine_checkup_within_1yr_pct * 100, 2) AS routine_checkup_pct,
          ROUND(u.state_mean_checkup_pct * 100, 2) AS state_mean_checkup_pct,
          ROUND(v.checkup_gap_pct_pts, 2) AS actual_checkup_gap_pct_pts,
          e.predicted_checkup_gap_pct_pts,
          e.model_baseline_value,
          e.top_attributions,
          b.total_bsl_locations,
          b.unserved_bsl_under_25_3_count,
          b.underserved_bsl_25_3_to_100_20_count,
          b.fiber_bsl_count,
          b.fixed_wireless_bsl_count,
          b.isp_provider_count,
          v.unserved_bsl_share,
          v.underserved_bsl_share,
          a.hh_wireline_broadband_count,
          a.hh_cellular_data_only_count,
          a.hh_no_internet_access_count,
          a.hh_no_computing_device_count,
          a.hh_no_vehicle_count,
          v.no_internet_share,
          v.cellular_only_share,
          v.no_device_share,
          v.no_vehicle_share,
          v.poverty_rate,
          v.uninsured_adults_pct,
          ROUND(u.diabetes_pct, 4) AS diabetes_pct,
          ROUND(u.hypertension_pct, 4) AS hypertension_pct,
          ROUND(u.disability_pct, 4) AS disability_pct,
          nf.safety_net_within_5km,
          nf.closest_active_facility.dist_km AS nearest_active_clinic_km,
          nf.closest_active_facility.facility_name AS nearest_active_clinic_name,
          nf.closest_active_facility.facility_type AS nearest_active_clinic_type,
          nf.closest_safety_net.dist_km AS nearest_safety_net_km,
          nf.closest_safety_net.facility_name AS nearest_safety_net_name,
          nf.closest_safety_net.facility_type AS nearest_safety_net_type,
          nf.closest_safety_net.hpsa_primary_care_score AS nearest_safety_net_hpsa,
          nc.closest_closure.closure_event_id AS nearest_closure_id,
          nc.closest_closure.dist_km AS nearest_closure_km,
          nc.closest_closure.facility_name AS nearest_closure_name,
          nc.closest_closure.prior_facility_type AS nearest_closure_type,
          nc.closest_closure.closure_year AS nearest_closure_year,
          nc.closures_within_25km,
          nc.closures_within_25km > 0 AS within_25km_closure_zone,
          nc.closures_within_40km,
          a.latitude,
          a.longitude,
          ST_ASGEOJSON(a.tract_geom) AS tract_geojson,
          u.data_provenance AS cdc_provenance,
          a.data_provenance AS acs_provenance,
          b.data_provenance AS fcc_provenance,
          -- STRICTLY POST-OUTPUT EQUITY AUDIT COLUMNS (NEVER IN TRAINING VIEW)
          a.audit_black_share,
          a.audit_hispanic_share,
          a.audit_asian_share,
          a.audit_indigenous_share,
          a.audit_white_share
        FROM `{S}.v_tract_training_features` v
        JOIN `{S}.cdc_tract_health_utilization` u USING (census_tract_geoid)
        JOIN `{S}.acs_income_and_device_ownership` a USING (census_tract_geoid)
        JOIN `{S}.fcc_broadband_coverage_by_tract` b USING (census_tract_geoid)
        JOIN explained e USING (census_tract_geoid)
        JOIN nearest_fac nf USING (census_tract_geoid)
        JOIN nearest_clos nc USING (census_tract_geoid)
        """,
    )

    # Print evaluation summary
    for m in ["checkup_gap_model", "checkup_gap_boosted_tree", "checkup_gap_baseline_linear"]:
        rows = list(bq.query(f"SELECT * FROM ML.EVALUATE(MODEL `{S}.{m}`)").result())
        print(f"EVAL {m}:", {k: round(float(v), 4) for k, v in dict(rows[0].items()).items()})

    impact_cnt = list(
        bq.query(
            f"""
            SELECT
              COUNT(DISTINCT census_tract_geoid) AS tracts_25km,
              COUNT(DISTINCT IF(rural_urban_context='Rural', census_tract_geoid, NULL)) AS rural_25km
            FROM `{S}.v_closure_impact_tracts`
            WHERE within_25km_impact_zone
            """
        ).result()
    )[0]
    print(f"25 km closure impact zone: {impact_cnt.tracts_25km} total tracts ({impact_cnt.rural_25km} Rural Delta)")


if __name__ == "__main__":
    main()
