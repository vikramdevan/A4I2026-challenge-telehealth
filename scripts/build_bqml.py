#!/usr/bin/env python3
"""Builds the Mississippi BigQuery feature views (`v_tract_training_features`,
`v_tract_features_keyed`) and trains the three BigQuery ML models (`checkup_gap_model`,
`checkup_gap_baseline_linear`, `checkup_gap_boosted_tree`) in `ms_a4i_telehealth`.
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
        "VIEW v_tract_training_features",
        f"""
        CREATE OR REPLACE VIEW `{S}.v_tract_training_features` AS
        WITH clinic_dist AS (
          SELECT
            a.census_tract_geoid,
            ROUND(MIN(ST_DISTANCE(ST_CENTROID(a.tract_geom), f.facility_geom)) / 1000.0, 2)
              AS nearest_active_clinic_km,
            ROUND(MIN(IF(f.is_statutory_safety_net_clinic,
                         ST_DISTANCE(ST_CENTROID(a.tract_geom), f.facility_geom), NULL)) / 1000.0, 2)
              AS nearest_safety_net_km
          FROM `{S}.acs_income_and_device_ownership` AS a
          INNER JOIN `{S}.active_health_facilities_registry` AS f
            ON a.state_code = f.state_code
          GROUP BY 1
        )
        SELECT
          u.census_tract_geoid,
          u.state_code,
          b.rural_urban_context,
          u.checkup_gap_pct_pts,
          ROUND(SAFE_DIVIDE(b.unserved_bsl_under_25_3_count, b.total_bsl_locations), 4) AS unserved_bsl_share,
          ROUND(SAFE_DIVIDE(a.hh_no_internet_access_count, a.total_households), 4) AS no_internet_share,
          ROUND(SAFE_DIVIDE(a.hh_cellular_data_only_count, a.total_households), 4) AS cellular_only_share,
          ROUND(SAFE_DIVIDE(a.hh_no_computing_device_count, a.total_households), 4) AS no_device_share,
          ROUND(SAFE_DIVIDE(a.hh_no_vehicle_count, a.total_households), 4) AS no_vehicle_share,
          a.poverty_rate,
          u.uninsured_adults_pct,
          d.nearest_safety_net_km
        FROM `{S}.cdc_tract_health_utilization` AS u
        INNER JOIN `{S}.acs_income_and_device_ownership` AS a USING (census_tract_geoid)
        INNER JOIN `{S}.fcc_broadband_coverage_by_tract` AS b USING (census_tract_geoid)
        INNER JOIN clinic_dist AS d USING (census_tract_geoid)
        """,
    )

    run_sql(
        "MODEL checkup_gap_model (LINEAR_REG, AUTO_SPLIT)",
        f"""
        CREATE OR REPLACE MODEL `{S}.checkup_gap_model`
        OPTIONS(
          model_type = 'LINEAR_REG',
          input_label_cols = ['checkup_gap_pct_pts'],
          data_split_method = 'AUTO_SPLIT',
          enable_global_explain = TRUE
        ) AS
        SELECT * EXCEPT (census_tract_geoid, state_code)
        FROM `{S}.v_tract_training_features`
        """,
    )

    run_sql(
        "MODEL checkup_gap_baseline_linear (LINEAR_REG, NO_SPLIT)",
        f"""
        CREATE OR REPLACE MODEL `{S}.checkup_gap_baseline_linear`
        OPTIONS(
          model_type = 'LINEAR_REG',
          input_label_cols = ['checkup_gap_pct_pts'],
          data_split_method = 'NO_SPLIT',
          enable_global_explain = TRUE
        ) AS
        SELECT * EXCEPT (census_tract_geoid, state_code)
        FROM `{S}.v_tract_training_features`
        """,
    )

    run_sql(
        "MODEL checkup_gap_boosted_tree (BOOSTED_TREE_REGRESSOR, 12 features)",
        f"""
        CREATE OR REPLACE MODEL `{S}.checkup_gap_boosted_tree`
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
        WITH closure_dist AS (
          SELECT
            t.census_tract_geoid,
            ROUND(MIN(ST_DISTANCE(t.tract_geom, c.closure_geom)) / 1000.0, 2) AS nearest_closure_km
          FROM `{S}.acs_income_and_device_ownership` AS t
          LEFT JOIN `{S}.historical_facility_closures_10yr` AS c
            ON t.state_code = c.state_code
          GROUP BY 1
        )
        SELECT
          v.rural_urban_context,
          v.checkup_gap_pct_pts,
          v.unserved_bsl_share,
          ROUND(SAFE_DIVIDE(b.underserved_bsl_25_3_to_100_20_count, b.total_bsl_locations), 4) AS underserved_bsl_share,
          v.no_internet_share,
          v.cellular_only_share,
          v.no_device_share,
          v.no_vehicle_share,
          v.poverty_rate,
          v.uninsured_adults_pct,
          ROUND(u.diabetes_pct, 4) AS diabetes_pct,
          v.nearest_safety_net_km,
          cl.nearest_closure_km
        FROM `{S}.v_tract_training_features` AS v
        INNER JOIN `{S}.fcc_broadband_coverage_by_tract` AS b USING (census_tract_geoid)
        INNER JOIN `{S}.cdc_tract_health_utilization` AS u USING (census_tract_geoid)
        LEFT JOIN closure_dist AS cl USING (census_tract_geoid)
        """,
    )

    for m in ["checkup_gap_model", "checkup_gap_baseline_linear", "checkup_gap_boosted_tree"]:
        rows = list(bq.query(f"SELECT * FROM ML.EVALUATE(MODEL `{S}.{m}`)").result())
        print(f"EVAL {m}:", {k: round(float(v), 4) for k, v in dict(rows[0].items()).items()})


if __name__ == "__main__":
    main()
