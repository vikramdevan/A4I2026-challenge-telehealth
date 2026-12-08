#!/usr/bin/env python3
"""End-to-end verification of BigQuery views/models, ADK tools, MCP toolset, and FastAPI endpoints."""

from __future__ import annotations

import asyncio
import socket
import sys
from pathlib import Path

socket.getaddrinfo("bigquery.googleapis.com", 443)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from app.main import app
from agent.agent import (
    bigquery_mcp_toolset,
    explain_tract_barriers,
    get_closure_impact_tracts,
    recommend_intervention,
    run_equity_audit,
    verify_model_rigor,
)


async def test_mcp():
    tools = await bigquery_mcp_toolset.get_tools()
    print(f"BigQuery MCP tools loaded ({len(tools)}):", [t.name for t in tools])
    assert len(tools) >= 1, "Expected at least 1 tool from Google-managed BigQuery MCP server"


def main():
    print("=== 1. Verify Google-managed BigQuery MCP Toolset ===")
    asyncio.run(test_mcp())

    print("\n=== 2. Verify Custom Plan 01 Tools ===")
    c_res = get_closure_impact_tracts(radius_km=25.0)
    print(f"get_closure_impact_tracts(25km): {c_res['distinct_affected_tracts']} rural tracts")
    assert c_res["distinct_affected_tracts"] > 0

    e_res = explain_tract_barriers(limit=3)
    print(f"explain_tract_barriers(limit=3): {e_res['returned_tracts']} tracts")
    for t in e_res["tracts"]:
        print(" ", t["census_tract_geoid"], t["county_name"], "pred=", t["predicted_gap_pct_pts"], "drivers=", [a["feature"] for a in t["top_feature_attributions"]])

    r_res = recommend_intervention(budget_usd=1_800_000)
    print(
        f"recommend_intervention($1.8M): {r_res['funded_tract_count']} tracts funded, "
        f"allocated=${r_res['total_allocated_usd']:,}, mix={r_res['counts_by_intervention']}, "
        f"tablets_in_dead_zones={r_res['safety_guarantees']['tablets_in_dead_zones']}, "
        f"naive_waste=${r_res['naive_all_tablets_counterfactual']['wasted_grant_dollars_usd']:,}"
    )
    assert r_res["safety_guarantees"]["tablets_in_dead_zones"] == 0

    eq_res = run_equity_audit(budget_usd=1_800_000)
    print("run_equity_audit:", eq_res["selected_cohort"])

    rigor = verify_model_rigor()
    print("verify_model_rigor hygiene:", rigor["hygiene_checks"]["all_hygiene_checks_passed"], "R2=", rigor["primary_model"]["metrics"].get("r2_score"))
    assert rigor["hygiene_checks"]["all_hygiene_checks_passed"] is True

    print("\n=== 3. Verify FastAPI Bootstrap, Plan Simulator & Live ADK Chat ===")
    client = TestClient(app)
    r_boot = client.get("/api/bootstrap")
    assert r_boot.status_code == 200
    boot = r_boot.json()
    print(f"/api/bootstrap OK: {len(boot['tracts'])} tracts, {len(boot['facilities'])} facilities, {len(boot['closures'])} closures")

    r_cap = client.post("/api/plan", json={"budget_usd": 1800000, "max_tablet_tracts": 15, "min_kiosk_near_fqhc": 3})
    assert r_cap.status_code == 200
    cap_plan = r_cap.json()["plan"]
    print(f"/api/plan (cap=15, min_kiosk=3): {cap_plan['counts_by_intervention']}")
    assert cap_plan["counts_by_intervention"]["cellular_tablet_kit"] <= 15
    assert cap_plan["counts_by_intervention"]["telehealth_kiosk"] >= 3

    r_chat = client.post(
        "/api/chat",
        json={
            "message": "Which rural Delta tracts within 25 km of closed hospitals have the largest predicted checkup gap, and why shouldn't the board spend all $1.8M on tablets?"
        },
    )
    assert r_chat.status_code == 200, r_chat.text
    chat_data = r_chat.json()
    print("ADK /api/chat tool_calls:", chat_data["tool_calls"])
    print("ADK /api/chat reply preview:\n", chat_data["reply"][:600])
    assert len(chat_data["tool_calls"]) >= 1

    print("\nALL END-TO-END VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
