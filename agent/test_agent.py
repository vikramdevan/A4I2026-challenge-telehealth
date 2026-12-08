"""
Unit tests for triage rules and cost model
"""

import sys, os
sys.path.insert(0, os.path.abspath("."))

from agent.tools.triage_rules import match_tract_intervention, INTERVENTION_COSTS

def test_mobile_clinic_matching():
    # Double-jeopardy offline desert: closed facility, no vehicle, unserved BSL
    result = match_tract_intervention(
        census_tract_geoid="28083950100",
        predicted_gap_pts=4.5,
        top_barriers=["unserved_bsl_share", "no_vehicle_share", "poverty_rate"],
        unserved_bsl_share=0.35,
        cellular_only_share=0.10,
        no_device_share=0.18,
        no_vehicle_share=0.22,
        nearest_safety_net_km=25.0,
        has_closure_within_25km=True
    )
    assert result["intervention"] == "Mobile Clinic Health Van"
    assert result["unit_cost"] == INTERVENTION_COSTS["Mobile Clinic Health Van"]
    print("✓ Mobile Clinic Health Van test passed")

def test_tablet_kit_matching():
    # Cellular footprint but hardware poverty
    result = match_tract_intervention(
        census_tract_geoid="28027950200",
        predicted_gap_pts=3.1,
        top_barriers=["no_device_share", "cellular_only_share"],
        unserved_bsl_share=0.08,
        cellular_only_share=0.45,
        no_device_share=0.20,
        no_vehicle_share=0.05,
        nearest_safety_net_km=15.0,
        has_closure_within_25km=False
    )
    assert result["intervention"] == "Cellular-Enabled Tablet Lending Kit"
    assert result["unit_cost"] == INTERVENTION_COSTS["Cellular-Enabled Tablet Lending Kit"]
    print("✓ Cellular Tablet Lending Kit test passed")

def test_kiosk_matching():
    # FQHC safety-net clinic nearby
    result = match_tract_intervention(
        census_tract_geoid="28049000100",
        predicted_gap_pts=2.8,
        top_barriers=["nearest_safety_net_km", "no_device_share"],
        unserved_bsl_share=0.05,
        cellular_only_share=0.15,
        no_device_share=0.14,
        no_vehicle_share=0.08,
        nearest_safety_net_km=4.5,
        has_closure_within_25km=False
    )
    assert result["intervention"] == "Community Telehealth Kiosk"
    assert result["unit_cost"] == INTERVENTION_COSTS["Community Telehealth Kiosk"]
    print("✓ Community Telehealth Kiosk test passed")

def test_wireline_subsidy_matching():
    # Infrastructure deficit
    result = match_tract_intervention(
        census_tract_geoid="28133950100",
        predicted_gap_pts=3.8,
        top_barriers=["unserved_bsl_share", "poverty_rate"],
        unserved_bsl_share=0.42,
        cellular_only_share=0.12,
        no_device_share=0.08,
        no_vehicle_share=0.06,
        nearest_safety_net_km=18.0,
        has_closure_within_25km=False
    )
    assert result["intervention"] == "Wireline Broadband Last-Mile Subsidy"
    assert result["unit_cost"] == INTERVENTION_COSTS["Wireline Broadband Last-Mile Subsidy"]
    print("✓ Wireline Broadband Last-Mile Subsidy test passed")

if __name__ == "__main__":
    test_mobile_clinic_matching()
    test_tablet_kit_matching()
    test_kiosk_matching()
    test_wireline_subsidy_matching()
    print("All triage rule tests passed successfully!")
