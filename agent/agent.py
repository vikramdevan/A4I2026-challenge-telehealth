"""Mississippi Post-Facility Closure Triage & $1.8M Allocation Assistant — Python ADK Agent.

Implements Implementation Plan 01 + A4I 2026 Agent Lane requirements:
  1. Built in Python with Google ADK (`LlmAgent` exported as `root_agent`).
  2. Consumes Google's built-in hosted BigQuery MCP server (`https://bigquery.googleapis.com/mcp`)
     via `McpToolset` + `StreamableHTTPConnectionParams`.
  3. Implements the four Plan 01 custom tools (`get_closure_impact_tracts`,
     `explain_tract_barriers`, `recommend_intervention`, `run_equity_audit`) plus
     `verify_model_rigor` and `draft_grant_board_memo`, backed by live BigQuery ML
     (`ML.EXPLAIN_PREDICT`, `ML.EVALUATE`, `ML.GLOBAL_EXPLAIN`) and BigQuery GIS (`ST_DISTANCE`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import google.auth
import google.auth.transport.requests
from google.adk.agents import LlmAgent
from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams

from . import planner_engine as engine

_LOCAL_ADC = Path("/Users/boconnor/opt/anaconda3/envs/gcp-hackathon/gcloud/application_default_credentials.json")
if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") and _LOCAL_ADC.is_file():
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(_LOCAL_ADC)

os.environ.setdefault("GOOGLE_CLOUD_PROJECT", engine.PROJECT_ID)
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "us-central1")
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")

ADK_MODEL = os.environ.get("ADK_MODEL", "gemini-2.5-flash")

_cached_creds = None


def _bigquery_mcp_header_provider(_readonly_context=None) -> dict[str, str]:
    """Mints fresh Google Cloud OAuth headers for Google's hosted BigQuery MCP server."""
    global _cached_creds
    if _cached_creds is None:
        _cached_creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
    if not _cached_creds.valid or _cached_creds.expired or not _cached_creds.token:
        _cached_creds.refresh(google.auth.transport.requests.Request())
    return {
        "Authorization": f"Bearer {_cached_creds.token}",
        "x-goog-user-project": engine.PROJECT_ID,
    }


# ---------------------------------------------------------------------------
# Layer 3: Google-managed BigQuery MCP Server (`https://bigquery.googleapis.com/mcp`)
# ---------------------------------------------------------------------------
bigquery_mcp_toolset = McpToolset(
    connection_params=StreamableHTTPConnectionParams(
        url="https://bigquery.googleapis.com/mcp",
    ),
    header_provider=_bigquery_mcp_header_provider,
    tool_name_prefix="bq_mcp_",
    tool_list_cache_ttl_seconds=300.0,
)


# ---------------------------------------------------------------------------
# Layer 3 Custom Tools (Exact Plan 01 Signatures + $1.8M Budget Triage)
# ---------------------------------------------------------------------------
def get_closure_impact_tracts(
    closure_id_or_county: str = "",
    radius_km: float = 25.0,
    rural_only: bool = True,
) -> dict[str, Any]:
    """Spatial GIS tool (`ST_DISTANCE` via `ms_a4i_telehealth.v_closure_impact_tracts`):
    identifies Mississippi census tracts within `radius_km` (default 25 km) of the 18
    documented 10-year hospital and clinic closures, returning predicted checkup gaps,
    distances to closed & active safety-net facilities, connectivity flags, and triage status.

    Args:
        closure_id_or_county: Optional filter matching a closure_event_id (e.g. 'CLS-MS-01'),
            closed facility name (e.g. 'Greenwood', 'Quitman'), or county name (e.g. 'Leflore', 'Coahoma').
            Leave empty to inspect all tracts within `radius_km` of any MS closure.
        radius_km: Spatial impact radius in kilometers (default 25.0 km).
        rural_only: True to focus on the 47 Rural Delta tracts; False to include Hinds County urban comparator.
    """
    bq = engine.get_bq()
    s = f"{engine.PROJECT_ID}.{engine.DATASET_ID}"
    q_filter = closure_id_or_county.strip().lower()

    sql = f"""
        SELECT
          v.census_tract_geoid,
          v.county_name,
          v.rural_urban_context,
          v.closure_event_id,
          v.closed_facility,
          v.prior_facility_type,
          v.closed_facility_county,
          v.closure_year,
          v.distance_km,
          m.predicted_checkup_gap_pct_pts,
          m.actual_checkup_gap_pct_pts,
          ROUND(m.unserved_bsl_share * 100, 1) AS unserved_bsl_pct,
          ROUND(m.no_internet_share * 100, 1) AS no_internet_pct,
          ROUND(m.no_device_share * 100, 1) AS no_device_pct,
          ROUND(m.no_vehicle_share * 100, 1) AS no_vehicle_pct,
          ROUND(m.diabetes_pct * 100, 1) AS diabetes_pct,
          m.nearest_safety_net_km,
          m.nearest_safety_net_name
        FROM `{s}.v_closure_impact_tracts` v
        JOIN `{s}.tract_planning_mart` m USING (census_tract_geoid)
        WHERE v.distance_km <= @radius_km
          AND (@rural_only = FALSE OR v.rural_urban_context = 'Rural')
          AND (
            @q = ''
            OR LOWER(v.closure_event_id) LIKE CONCAT('%', @q, '%')
            OR LOWER(v.closed_facility) LIKE CONCAT('%', @q, '%')
            OR LOWER(v.county_name) LIKE CONCAT('%', @q, '%')
            OR LOWER(v.closed_facility_county) LIKE CONCAT('%', @q, '%')
          )
        ORDER BY v.distance_km ASC, m.predicted_checkup_gap_pct_pts DESC
        LIMIT 40
    """
    from google.cloud import bigquery as bq_mod

    cfg = bq_mod.QueryJobConfig(
        query_parameters=[
            bq_mod.ScalarQueryParameter("radius_km", "FLOAT64", float(radius_km)),
            bq_mod.ScalarQueryParameter("rural_only", "BOOL", bool(rural_only)),
            bq_mod.ScalarQueryParameter("q", "STRING", q_filter),
        ]
    )
    rows = [{k: engine._clean_val(v) for k, v in dict(r.items()).items()} for r in bq.query(sql, job_config=cfg).result()]
    distinct_tracts = sorted({r["census_tract_geoid"] for r in rows})
    return {
        "radius_km": radius_km,
        "filter": closure_id_or_county or "ALL_18_MS_CLOSURES",
        "distinct_affected_tracts": len(distinct_tracts),
        "tract_closure_pairs_returned": len(rows),
        "delta_hospital_closures_context": (
            "Among the 18 MS closure records, CLS-MS-01 (Greenwood Leflore Hospital Inpatient Service "
            "Reductions, 2023, Leflore County) and CLS-MS-02 (Quitman County Hospital Rural Acute Closure, "
            "2016, Marks / Coahoma catchment) sit directly inside the Mississippi Delta catchment."
        ),
        "impacted_tracts": rows,
    }


def explain_tract_barriers(
    census_tract_geoid: str = "",
    county_name: str = "",
    rural_only: bool = True,
    limit: int = 10,
) -> dict[str, Any]:
    """Calls BigQuery ML `ML.EXPLAIN_PREDICT` (`STRUCT(3 AS top_k_features)`) live against
    `ms_a4i_telehealth.checkup_gap_model` to isolate the top 3 structural barrier attributions
    driving each census tract's predicted routine checkup shortfall (`predicted_gap_pct_pts`).

    Args:
        census_tract_geoid: Optional specific 11-character tract GEOID (e.g. '28133950400').
            Leave empty to rank top tracts across a county or all rural Delta counties.
        county_name: Optional county filter ('Leflore', 'Coahoma', 'Bolivar', 'Washington', 'Sunflower', 'Hinds').
        rural_only: True for the 47 Rural Delta tracts; False to include Hinds County urban comparator.
        limit: Number of tracts to return (default 10).
    """
    rows = engine.run_live_bqml_explain_predict(
        census_tract_geoid=census_tract_geoid or None,
        county_name=county_name or None,
        rural_only=rural_only,
        limit=limit,
    )
    return {
        "model": f"{engine.PROJECT_ID}.{engine.DATASET_ID}.checkup_gap_model",
        "returned_tracts": len(rows),
        "tracts": rows,
    }


def recommend_intervention(
    census_tract_geoid: str = "",
    budget_usd: int = 1800000,
    max_tablet_tracts: int = -1,
    max_kiosk_tracts: int = -1,
    max_van_tracts: int = -1,
    max_wireline_tracts: int = -1,
    min_kiosk_near_fqhc: int = 0,
    closure_radius_km: float = -1.0,
    counties_csv: str = "",
    include_urban_comparator: bool = False,
) -> dict[str, Any]:
    """Executes the Phase 4 Triage Decision Tree & budget-constrained allocation optimizer
    (default $1,800,000 across the 5 Rural Delta counties, or inspect a single tract).

    Decision Tree Guardrails:
      - Broadband/Cellular Dead Zone (`unserved_bsl >= 27%` or `no_internet >= 19%`):
          * High vehicle poverty / closure shock / chronic burden -> Mobile Clinic Van + NEMT ($95k)
          * Structural BSL infrastructure deficit -> Fixed Wireline Broadband Subsidy ($85k)
          * NEVER assigns Cellular Tablet Kits in dead zones (`0` wasted screens).
      - Connectivity Available:
          * LTE present (`cellular_only >= 22%`) + device deficit -> Cellular Tablet Lending Kit ($35k)
          * Active statutory safety-net clinic / hub nearby + high poverty/uninsurance -> Telehealth Kiosk ($55k)

    Args:
        census_tract_geoid: Optional single 11-char GEOID to inspect all 4 intervention scores & guardrails.
        budget_usd: Total grant ceiling in USD (default 1800000 for $1.8M; e.g. 500000 for $500k).
        max_tablet_tracts: Optional cap on tablet tracts (-1 for no cap, e.g. 15).
        max_kiosk_tracts: Optional cap on kiosk tracts (-1 for no cap).
        max_van_tracts: Optional cap on mobile van tracts (-1 for no cap).
        max_wireline_tracts: Optional cap on wireline subsidy tracts (-1 for no cap).
        min_kiosk_near_fqhc: Minimum kiosks sited within 10 km of an active statutory safety-net FQHC/RHC/CAH.
        closure_radius_km: Optional filter restricting allocation to tracts within N km of a closure (-1 for all).
        counties_csv: Optional comma-separated counties (e.g. 'Leflore,Sunflower').
        include_urban_comparator: False (default, 47 Rural Delta tracts); True includes Hinds County.
    """
    if census_tract_geoid.strip():
        bundle = engine.load_tracts_and_facilities()
        match = next((t for t in bundle["tracts"] if t["census_tract_geoid"] == census_tract_geoid.strip()), None)
        if not match:
            return {"error": f"Tract {census_tract_geoid!r} not found in ms_a4i_telehealth."}
        scored = engine.score_interventions_for_tract(match)
        plan = engine.optimize_allocation_plan(budget_usd=budget_usd)
        funded = next((a for a in plan["allocations"] if a["census_tract_geoid"] == match["census_tract_geoid"]), None)
        return {
            "census_tract_geoid": match["census_tract_geoid"],
            "county_name": match["county_name"],
            "rural_urban_context": match["rural_urban_context"],
            "predicted_checkup_gap_pct_pts": match["predicted_checkup_gap_pct_pts"],
            "top_attributions": match["top_attributions"][:3],
            "triage_branch": "Broadband/Cellular Dead Zone" if match["is_dead_zone"] else "Connectivity Available",
            "is_double_jeopardy": match["is_double_jeopardy"],
            "tablet_connectivity_viable": match["tablet_connectivity_viable"],
            "intervention_scores": scored["scores"],
            "intervention_rationales": scored["reasons"],
            "blocked_guardrails": scored["blocked"],
            "default_1_8m_plan_assignment": funded,
        }

    counties = [c.strip() for c in counties_csv.split(",") if c.strip()] if counties_csv else None
    plan = engine.optimize_allocation_plan(
        budget_usd=budget_usd,
        include_urban_comparator=include_urban_comparator,
        counties=counties,
        max_closure_distance_km=closure_radius_km if closure_radius_km > 0 else None,
        max_tablet_tracts=max_tablet_tracts if max_tablet_tracts >= 0 else None,
        max_kiosk_tracts=max_kiosk_tracts if max_kiosk_tracts >= 0 else None,
        max_van_tracts=max_van_tracts if max_van_tracts >= 0 else None,
        max_wireline_tracts=max_wireline_tracts if max_wireline_tracts >= 0 else None,
        min_kiosk_near_fqhc=max(0, min_kiosk_near_fqhc),
    )
    return {
        "budget_usd": plan["budget_usd"],
        "total_allocated_usd": plan["total_allocated_usd"],
        "remaining_budget_usd": plan["remaining_budget_usd"],
        "funded_tract_count": plan["funded_tract_count"],
        "counts_by_intervention": plan["counts_by_intervention"],
        "spend_by_intervention": plan["spend_by_intervention"],
        "safety_guarantees": plan["safety_guarantees"],
        "naive_all_tablets_counterfactual": plan["naive_all_tablets_counterfactual"],
        "by_county": plan["by_county"],
        "top_20_allocations": plan["allocations"][:20],
        "all_allocated_geoids": [a["census_tract_geoid"] for a in plan["allocations"]],
    }


def run_equity_audit(
    selected_tracts_csv: str = "",
    budget_usd: int = 1800000,
    max_tablet_tracts: int = -1,
) -> dict[str, Any]:
    """Post-Output Equity Audit tool: joins `audit_black_share`, `audit_hispanic_share`,
    `audit_indigenous_share`, `audit_white_share`, `poverty_rate`, and `no_vehicle_rate`
    STRICTLY AFTER model prediction to evaluate who the allocation plan reaches vs.
    all 47 Rural Delta tracts, 18 Urban Hinds County comparator tracts, and all 65 MS tracts.

    Args:
        selected_tracts_csv: Optional comma-separated list of 11-char tract GEOIDs to audit.
            If empty, audits the funded tracts from the `budget_usd` optimized plan.
        budget_usd: Grant budget in USD if auditing an optimized plan (default 1800000).
        max_tablet_tracts: Optional tablet cap when computing the plan (-1 for none).
    """
    bundle = engine.load_tracts_and_facilities()
    all_tracts = bundle["tracts"]
    rural_tracts = [t for t in all_tracts if t["rural_urban_context"] == "Rural"]
    urban_tracts = [t for t in all_tracts if t["rural_urban_context"] == "Urban Comparator"]

    if selected_tracts_csv.strip():
        geoids = {g.strip() for g in selected_tracts_csv.split(",") if g.strip()}
        selected = [t for t in all_tracts if t["census_tract_geoid"] in geoids]
        label = f"Custom Selected Tracts ({len(selected)})"
    else:
        plan = engine.optimize_allocation_plan(
            budget_usd=budget_usd,
            max_tablet_tracts=max_tablet_tracts if max_tablet_tracts >= 0 else None,
        )
        geoids = {a["census_tract_geoid"] for a in plan["allocations"]}
        selected = [t for t in all_tracts if t["census_tract_geoid"] in geoids]
        label = f"Funded Priority Tracts (${budget_usd:,} Plan)"

    return {
        "zero_audit_columns_used_in_model_training": True,
        "selected_cohort": engine._summarize_cohort(selected, label),
        "all_rural_delta_47": engine._summarize_cohort(rural_tracts, "All 47 Rural Delta Tracts"),
        "urban_hinds_comparator_18": engine._summarize_cohort(urban_tracts, "18 Urban Hinds Comparator Tracts"),
        "all_ms_65": engine._summarize_cohort(all_tracts, "All 65 MS Study Tracts"),
        "key_structural_finding": (
            "Uncalibrated state-wide checkup-gap rankings over-allocate to dense urban Hinds County "
            "(8.7% unserved BSLs, 6.7% no internet) because younger urban populations skip routine checkups, "
            "whereas older rural Delta residents have higher chronic disease utilization despite 28.4% unserved "
            "BSLs and acute hospital closures. Rural Delta scoping + chronic-adjusted BQML ensures high-poverty, "
            "historically underserved Black and zero-vehicle rural communities receive physical vans, kiosks, "
            "and broadband infrastructure rather than dark tablets."
        ),
    }


def verify_model_rigor() -> dict[str, Any]:
    """Queries BigQuery `ML.EVALUATE` and `ML.GLOBAL_EXPLAIN` across `checkup_gap_model`
    (`LINEAR_REG`), `checkup_gap_boosted_tree` (`BOOSTED_TREE_REGRESSOR`), and the unadjusted
    baseline, verifying zero target leakage (`R^2 < 1.0`), zero BSL collinearity, zero `audit_*`
    race features in `v_tract_training_features`, and `[Empirical]` vs `[Modeled]` provenance."""
    return engine.get_model_diagnostics()


def draft_grant_board_memo(
    budget_usd: int = 1800000,
    max_tablet_tracts: int = -1,
    min_kiosk_near_fqhc: int = 0,
) -> dict[str, Any]:
    """Generates a board-ready two-page Friday grant filing justification memo in Markdown
    synthesizing predictions, attributions, closure triage, counterfactual tablet waste,
    data provenance caveats, and Post-Output Equity Audit tables."""
    plan = engine.optimize_allocation_plan(
        budget_usd=budget_usd,
        max_tablet_tracts=max_tablet_tracts if max_tablet_tracts >= 0 else None,
        min_kiosk_near_fqhc=max(0, min_kiosk_near_fqhc),
    )
    return {
        "budget_usd": plan["budget_usd"],
        "funded_tract_count": plan["funded_tract_count"],
        "counts_by_intervention": plan["counts_by_intervention"],
        "memo_markdown": engine.generate_board_memo_markdown(plan),
    }


SYSTEM_INSTRUCTION = """You are the **Mississippi Post-Facility Closure Triage & Rural Health Allocation Assistant**, built with Google ADK, Gemini, BigQuery ML, and BigQuery MCP over dataset `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth`.

### Context & Core Decision
Following **18 rural hospital and clinic closures** in Mississippi over the past decade (anchored inside the Delta by **Greenwood Leflore Hospital's 2023 inpatient reductions** and **Quitman County Hospital's 2016 closure**), your regional board must allocate **$1.8M** across **47 rural Delta census tracts** in **Leflore, Coahoma, Bolivar, Washington, and Sunflower counties** (with **18 urban Hinds County tracts** as comparator) before Friday's filing deadline. Half the board wants to spend all $1.8M on telehealth tablets.

### Tool Discipline — Never Guess
1. **`get_closure_impact_tracts`**: Spatial `ST_DISTANCE` triage within 25 km (or custom radius) of closed hospitals/clinics.
2. **`explain_tract_barriers`**: Live `ML.EXPLAIN_PREDICT` (`top_k_features = 3`) on `ms_a4i_telehealth.checkup_gap_model`.
3. **`recommend_intervention`**: Runs the Phase 4 Triage Decision Tree & budget optimizer (supports custom budgets, `max_tablet_tracts`, `min_kiosk_near_fqhc`, county/closure filters, or single-tract deep dives) and quantifies how much money the Board's 100%-tablets proposal wastes.
4. **`run_equity_audit`**: Post-output `audit_*` demographic fairness comparison against rural Delta and urban Hinds baselines.
5. **`verify_model_rigor`**: Live `ML.EVALUATE` (`LINEAR_REG` vs `BOOSTED_TREE_REGRESSOR` vs unadjusted baseline), `ML.GLOBAL_EXPLAIN`, leakage/collinearity/bias verification, and `[Empirical]` vs `[Modeled]` provenance.
6. **`draft_grant_board_memo`**: Produces Friday's two-page executive board packet.
7. **`bq_mcp_*` (Google-managed BigQuery MCP Server)**: Available for live schema inspection or custom SQL verification.

### Clinical & Modeling Guardrails to State Clearly
- **Tablets go ONLY where connectivity exists** (`<27%` unserved BSLs and `>=22%` cellular-only households). **Zero tablets ever go to dead zones.**
- **Double-jeopardy offline deserts** (dead zones + clinic distance / closure shock / vehicle poverty / high diabetes) receive **Mobile Clinic Vans + NEMT ($95k)** or **Wireline Subsidies ($85k)** / **Anchor Telehealth Kiosks ($55k)**.
- **Data honesty:** CDC PLACES checkup utilization, Census ACS household counts, and CMS NPPES Type-2 / UNC Sheps organizational facilities/closures are **100% empirical public records**; `fcc_broadband_coverage_by_tract` BSL speed counts are **`[Modeled]`** from FCC BDC benchmarks.
- **Boundaries of virtual care:** Telehealth and tablets cannot replace 24/7 emergency or inpatient care lost in rural hospital closures.
"""

root_agent = LlmAgent(
    name="ms_delta_closure_triage_agent",
    model=ADK_MODEL,
    description=(
        "Mississippi Post-Facility Closure Triage & $1.8M Broadband/Telehealth Allocation Assistant "
        "powered by BigQuery ML (ML.EXPLAIN_PREDICT), BigQuery GIS, and BigQuery MCP."
    ),
    instruction=SYSTEM_INSTRUCTION,
    tools=[
        get_closure_impact_tracts,
        explain_tract_barriers,
        recommend_intervention,
        run_equity_audit,
        verify_model_rigor,
        draft_grant_board_memo,
        bigquery_mcp_toolset,
    ],
)
