#!/usr/bin/env python3
"""Creates analytical & agent views (`v_tract_features_keyed`, `v_tract_explain_predict`,
`v_closure_impact_tracts`) and materializes `tract_planning_mart` in `ms_a4i_telehealth`.
"""

import os
from pathlib import Path
import time

from google.cloud import bigquery


PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "qwiklabs-gcp-00-bf8ffd42eeb5")
DATASET = os.environ.get("A4I_DATASET", "ms_a4i_telehealth")
LOCATION = os.environ.get("A4I_LOCATION", "US")

bq = bigquery.Client(project=PROJECT, location=LOCATION)
S = f"{PROJECT}.{DATASET}"


def run_sql(label: str, sql: str):
    t0 = time.time()
    print(f"[{label}] running...")
    res = bq.query(sql).result()
    print(f"[{label}] done in {time.time() - t0:.1f}s")
    return res


def main():
    run_sql(
        "VIEW v_tract_features_keyed",
        f"""
        CREATE OR REPLACE VIEW `{S}.v_tract_features_keyed` AS
        WITH clinic_dist AS (
          SELECT
            a.census_tract_geoid,
            ROUND(MIN(ST_DISTANCE(ST_CENTROID(a.tract_geom), f.facility_geom)) / 1000.0, 2)
              AS km_to_nearest_clinic,
            ROUND(MIN(IF(f.is_statutory_safety_net_clinic,
                         ST_DISTANCE(ST_CENTROID(a.tract_geom), f.facility_geom), NULL)) / 1000.0, 2)
              AS nearest_safety_net_km
          FROM `{S}.acs_income_and_device_ownership` AS a
          INNER JOIN `{S}.active_health_facilities_registry` AS f
            ON a.state_code = f.state_code
          GROUP BY 1
        )
        SELECT
          v.census_tract_geoid,
          v.state_code,
          a.county_name,
          v.rural_urban_context,
          v.checkup_gap_pct_pts,
          v.unserved_bsl_share,
          v.no_internet_share,
          v.cellular_only_share,
          v.no_device_share,
          v.no_vehicle_share,
          v.poverty_rate,
          v.uninsured_adults_pct,
          v.nearest_safety_net_km,
          d.km_to_nearest_clinic,
          u.diabetes_pct,
          u.hypertension_pct
        FROM `{S}.v_tract_training_features` AS v
        INNER JOIN `{S}.cdc_tract_health_utilization` AS u USING (census_tract_geoid)
        INNER JOIN `{S}.acs_income_and_device_ownership` AS a USING (census_tract_geoid)
        INNER JOIN clinic_dist AS d USING (census_tract_geoid)
        """,
    )

    run_sql(
        "VIEW v_tract_explain_predict",
        f"""
        CREATE OR REPLACE VIEW `{S}.v_tract_explain_predict` AS
        SELECT
          ep.census_tract_geoid,
          acs.county_name,
          ep.rural_urban_context,
          ROUND(ep.checkup_gap_pct_pts, 2) AS actual_checkup_gap_pct_pts,
          ROUND(ep.predicted_checkup_gap_pct_pts, 2) AS predicted_checkup_gap_pct_pts,
          ROUND(ep.baseline_prediction_value, 2) AS baseline_prediction_value,
          ep.top_feature_attributions
        FROM ML.EXPLAIN_PREDICT(
          MODEL `{S}.checkup_gap_model`,
          (SELECT * FROM `{S}.v_tract_training_features`),
          STRUCT(3 AS top_k_features)
        ) AS ep
        INNER JOIN `{S}.acs_income_and_device_ownership` AS acs
          USING (census_tract_geoid)
        """,
    )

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
            )[SAFE_OFFSET(0)] AS closest_active_facility,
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
            )[SAFE_OFFSET(0)] AS closest_safety_net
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
            )[SAFE_OFFSET(0)] AS closest_closure
          FROM `{S}.acs_income_and_device_ownership` t
          JOIN `{S}.historical_facility_closures_10yr` c
            ON t.state_code = c.state_code
          GROUP BY 1
        )
        SELECT
          v.census_tract_geoid,
          v.state_code,
          a.county_name,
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
          ROUND(SAFE_DIVIDE(b.underserved_bsl_25_3_to_100_20_count, b.total_bsl_locations), 4) AS underserved_bsl_share,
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


if __name__ == "__main__":
    main()
