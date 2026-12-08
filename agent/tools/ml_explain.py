"""
ml_explain.py - ML.EXPLAIN_PREDICT BigQuery ML Wrapper
Agents for Impact 2026: Digital Connectivity & Telehealth Access Equity

Executes ML.EXPLAIN_PREDICT against checkup_gap_model to obtain:
- Predicted checkup gap (percentage points below state mean)
- Top 3 local barrier attributions per census tract
- Structural features driving access disparity
"""

from __future__ import annotations
import math
from typing import Dict, Any, List, Optional
try:
    import pandas as pd
except ImportError:
    pd = None
try:
    from agent.tools.bq_client import get_bq_client
    from agent.config import GOOGLE_CLOUD_PROJECT, BIGQUERY_DATASET
except ImportError:
    try:
        from .bq_client import get_bq_client
        from ..config import GOOGLE_CLOUD_PROJECT, BIGQUERY_DATASET
    except ImportError:
        from bq_client import get_bq_client
        from config import GOOGLE_CLOUD_PROJECT, BIGQUERY_DATASET

def query_ml_explain_predict(
    project_id: Optional[str] = None,
    dataset_id: Optional[str] = None,
    top_k: int = 3,
    county_filter: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """
    Queries ML.EXPLAIN_PREDICT against the checkup_gap_model and joins tract metadata.
    Excludes Hinds (non-rural), keeps tracts with actual gap > 0 OR in a Delta closure zone,
    and orders by actual checkup_gap_pct_pts + IF(is_closure, 1.0, 0) DESC.
    """
    proj = project_id or GOOGLE_CLOUD_PROJECT
    ds = dataset_id or BIGQUERY_DATASET
    client = get_bq_client(proj)

    k_val = max(int(top_k), 3)

    query = f"""
    WITH closure_flags AS (
      SELECT
        census_tract_geoid,
        LOGICAL_OR(within_25km_impact_zone) AS is_closure
      FROM `{proj}.{ds}.v_closure_impact_tracts`
      GROUP BY census_tract_geoid
    )
    SELECT
      f.census_tract_geoid,
      f.rural_urban_context,
      f.checkup_gap_pct_pts AS actual_gap_pct_pts,
      ROUND(predicted_checkup_gap_pct_pts, 2) AS predicted_gap_pct_pts,
      top_feature_attributions[SAFE_OFFSET(0)].feature AS top_barrier_1,
      ROUND(top_feature_attributions[SAFE_OFFSET(0)].attribution, 3) AS barrier_1_weight,
      top_feature_attributions[SAFE_OFFSET(1)].feature AS top_barrier_2,
      ROUND(top_feature_attributions[SAFE_OFFSET(1)].attribution, 3) AS barrier_2_weight,
      top_feature_attributions[SAFE_OFFSET(2)].feature AS top_barrier_3,
      ROUND(top_feature_attributions[SAFE_OFFSET(2)].attribution, 3) AS barrier_3_weight,
      f.unserved_bsl_share,
      f.no_internet_share,
      f.cellular_only_share,
      f.no_device_share,
      f.no_vehicle_share,
      f.poverty_rate,
      f.uninsured_adults_pct,
      f.nearest_safety_net_km,
      COALESCE(c.is_closure, FALSE) AS is_closure
    FROM ML.EXPLAIN_PREDICT(
      MODEL `{proj}.{ds}.checkup_gap_model`,
      (SELECT * FROM `{proj}.{ds}.v_tract_training_features` WHERE rural_urban_context = 'Rural'),
      STRUCT({k_val} AS top_k_features)
    ) f
    LEFT JOIN closure_flags c
      ON f.census_tract_geoid = c.census_tract_geoid
    WHERE f.checkup_gap_pct_pts > 0 OR COALESCE(c.is_closure, FALSE)
    ORDER BY (f.checkup_gap_pct_pts + IF(COALESCE(c.is_closure, FALSE), 1.0, 0.0)) DESC;
    """
    preds_df = client.query(query).to_dataframe(create_bqstorage_client=False)

    # Join county metadata and counts from acs_income_and_device_ownership and fcc_broadband_coverage_by_tract
    meta_query = f"""
    SELECT 
      a.census_tract_geoid, 
      a.county_name, 
      a.county_fips,
      a.hh_no_computing_device_count,
      b.unserved_bsl_under_25_3_count
    FROM `{proj}.{ds}.acs_income_and_device_ownership` a
    LEFT JOIN `{proj}.{ds}.fcc_broadband_coverage_by_tract` b
      ON a.census_tract_geoid = b.census_tract_geoid
    """
    meta_df = client.query(meta_query).to_dataframe(create_bqstorage_client=False)
    merged = preds_df.merge(meta_df, on="census_tract_geoid", how="left")

    if county_filter:
        merged = merged[merged["county_name"].isin(county_filter)]

    records = merged.to_dict(orient="records")
    for r in records:
        for k, v in list(r.items()):
            if pd is not None and pd.isna(v):
                r[k] = None
            elif isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                r[k] = None
    return records


def check_closure_proximity(
    project_id: Optional[str] = None,
    dataset_id: Optional[str] = None,
    radius_km: float = 25.0
) -> Dict[str, bool]:
    """
    Returns a dictionary mapping census_tract_geoid -> boolean indicating
    whether the tract is within radius_km of the 2 Delta-relevant closures (CLS-MS-01, CLS-MS-02).
    """
    proj = project_id or GOOGLE_CLOUD_PROJECT
    ds = dataset_id or BIGQUERY_DATASET
    client = get_bq_client(proj)
    meters = radius_km * 1000.0

    query = f"""
    SELECT DISTINCT a.census_tract_geoid
    FROM `{proj}.{ds}.acs_income_and_device_ownership` a
    CROSS JOIN `{proj}.{ds}.historical_facility_closures_10yr` c
    WHERE c.closure_event_id IN ('CLS-MS-01', 'CLS-MS-02')
      AND ST_DISTANCE(ST_CENTROID(a.tract_geom), c.closure_geom) <= {meters}
    """
    df = client.query(query).to_dataframe(create_bqstorage_client=False)
    closure_set = set(df["census_tract_geoid"].tolist())
    return {geoid: True for geoid in closure_set}
