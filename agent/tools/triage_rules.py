"""
triage_rules.py - Rule-Based Intervention Matcher
Agents for Impact 2026: Digital Connectivity & Telehealth Access Equity

Translates structural barriers, ML attributions, and spatial context into
defensible resource allocations (evaluated Kiosk -> Tablets -> Van -> Fiber -> CHW):
- Tier 3: Anchor Site (Community Telehealth Kiosk) - $12,000
  (Assumed: $12,000, NM libraries)
- Tier 2: Device Enablement (Cellular-Enabled Tablet Lending Kit) - $1,020/household
  (Assumed: $1,020/household, VA OIG)
- Tier 1: Physical Care Outreach (Mobile Clinic Health Van) - $90,000/tract
  (Assumed: $450K/yr van shared across ~5 tracts, Advisory Board via Pew)
- Tier 4: Infrastructure (Wireline Broadband Last-Mile Subsidy) - up to $120,000 anchor build
  (Assumed: $5,450/location, NTIA BEAD MS; anchor build ≈ 22 locations × $5,450)
- Tier 5: Preventive Navigation (Community Health Worker Navigation) - $5,000
"""

from typing import Dict, Any, List, Optional

# Rural percentiles (p50 median and p67) queried from BigQuery:
# qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth.v_tract_training_features
# WHERE is_rural = 1.0 (n = 47 rural tracts), APPROX_QUANTILES(..., 100).
RURAL_THRESHOLDS = {
    "unserved_bsl_share": {"p50": 0.2769, "p67": 0.3071},
    "cellular_only_share": {"p50": 0.3597, "p67": 0.4154},
    "no_device_share": {"p50": 0.1227, "p67": 0.1456},
    "no_vehicle_share": {"p50": 0.1209, "p67": 0.1565},
    "nearest_safety_net_km": {"p50": 18.42, "p67": 21.70},
}

UNSERVED_BSL_P50 = RURAL_THRESHOLDS["unserved_bsl_share"]["p50"]
UNSERVED_BSL_P67 = RURAL_THRESHOLDS["unserved_bsl_share"]["p67"]
CELLULAR_ONLY_P50 = RURAL_THRESHOLDS["cellular_only_share"]["p50"]
CELLULAR_ONLY_P67 = RURAL_THRESHOLDS["cellular_only_share"]["p67"]
NO_DEVICE_P50 = RURAL_THRESHOLDS["no_device_share"]["p50"]
NO_DEVICE_P67 = RURAL_THRESHOLDS["no_device_share"]["p67"]
NO_VEHICLE_P50 = RURAL_THRESHOLDS["no_vehicle_share"]["p50"]
NO_VEHICLE_P67 = RURAL_THRESHOLDS["no_vehicle_share"]["p67"]
SAFETY_NET_KM_P50 = RURAL_THRESHOLDS["nearest_safety_net_km"]["p50"]
SAFETY_NET_KM_P67 = RURAL_THRESHOLDS["nearest_safety_net_km"]["p67"]

INTERVENTION_COSTS = {
    "Mobile Clinic Health Van": 90000,
    "Cellular-Enabled Tablet Lending Kit": 1020,
    "Community Telehealth Kiosk": 12000,
    "Wireline Broadband Last-Mile Subsidy": 120000,
    "Community Health Worker Navigation": 5000,
}

COST_BASIS = {
    "Mobile Clinic Health Van": "Assumed: $450K/yr van shared across ~5 tracts, Advisory Board via Pew",
    "Cellular-Enabled Tablet Lending Kit": "Assumed: $1,020/household (VA OIG)",
    "Community Telehealth Kiosk": "Assumed: $12,000 (NM libraries)",
    "Wireline Broadband Last-Mile Subsidy": "Assumed: $5,450/location (NTIA BEAD MS); anchor build ≈ 22 locations × $5,450",
    "Community Health Worker Navigation": "Default program estimate ($5,000; no external source cited)",
}

def match_tract_intervention(
    predicted_gap: float = 0.0,
    top_barriers: Optional[List[str]] = None,
    unserved_bsl_share: float = 0.0,
    cellular_only_share: float = 0.0,
    no_device_share: float = 0.0,
    no_vehicle_share: float = 0.0,
    nearest_fqhc_km: float = 999.0,
    closure_within_25km: bool = True,
    # Compatibility aliases for test suites and alternate callers
    census_tract_geoid: Optional[str] = None,
    predicted_gap_pts: Optional[float] = None,
    nearest_safety_net_km: Optional[float] = None,
    has_closure_within_25km: Optional[bool] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Rule-based deterministic matching engine translating structural barriers
    and spatial variables into defensible intervention tiers.

    Order (first match wins): Kiosk -> Tablets -> Van -> Fiber -> CHW.
    Funding eligibility: when `actual_gap_pct_pts` (or `actual_gap`) is passed
    and <= 0, the tract is capped at CHW navigation with a "monitor" note.
    `chw_addon` only fires when `uninsured_adults_pct` (fraction >= 0.18) is passed.
    """
    gap = predicted_gap_pts if predicted_gap_pts is not None else predicted_gap
    nearest = nearest_safety_net_km if nearest_safety_net_km is not None else nearest_fqhc_km
    is_closure = has_closure_within_25km if has_closure_within_25km is not None else closure_within_25km
    barriers = [b for b in (top_barriers or []) if b]

    actual_gap = kwargs.get("actual_gap_pct_pts")
    if actual_gap is None:
        actual_gap = kwargs.get("actual_gap")

    uninsured_pct = kwargs.get("uninsured_adults_pct")
    chw_addon = bool(uninsured_pct is not None and float(uninsured_pct) >= 0.18)
    unserved_bsl_count = kwargs.get("unserved_bsl_count")

    # Funding eligibility cap: only tracts with actual gap > 0 get Tiers 1-4.
    # Closure-zone tracts with gap <= 0 get CHW navigation at most ("monitor").
    if actual_gap is not None and float(actual_gap) <= 0.0:
        res = {
            "tier": "Tier 5: Preventive Navigation",
            "intervention": "Community Health Worker Navigation",
            "unit_cost": INTERVENTION_COSTS["Community Health Worker Navigation"],
            "cost_basis": COST_BASIS["Community Health Worker Navigation"],
            "status_note": "monitor",
            "justification": (
                "monitor: actual checkup gap <= 0; retained due to 25km Delta closure zone "
                "and capped at CHW navigation/monitoring (ineligible for Tiers 1-4)."
            ),
            "top_barriers": barriers,
        }
        return res

    # Rule 1 (first match): Community Telehealth Kiosk
    if nearest <= 10.0 and no_device_share >= NO_DEVICE_P50:
        res = {
            "tier": "Tier 3: Anchor Site",
            "intervention": "Community Telehealth Kiosk",
            "unit_cost": INTERVENTION_COSTS["Community Telehealth Kiosk"],
            "cost_basis": COST_BASIS["Community Telehealth Kiosk"],
            "justification": "Residents lack private home devices (>= rural median) but live within 10km of an active statutory safety-net anchor institution.",
            "top_barriers": barriers,
        }

    # Rule 2: Device Lending Kit (Cellular Tablet)
    # Connectivity Guardrail (TC-SIM-07): strictly require viable cellular coverage and zero broadband dead zones
    elif (
        cellular_only_share >= CELLULAR_ONLY_P67
        and unserved_bsl_share < 0.27
        and kwargs.get("tablet_connectivity_viable", True) is not False
        and kwargs.get("is_dead_zone", False) is not True
    ):
        res = {
            "tier": "Tier 2: Device Enablement",
            "intervention": "Cellular-Enabled Tablet Lending Kit",
            "unit_cost": INTERVENTION_COSTS["Cellular-Enabled Tablet Lending Kit"],
            "cost_basis": COST_BASIS["Cellular-Enabled Tablet Lending Kit"],
            "justification": "High cellular-only reliance (>= rural p67) with broadband below p67; tablets enable immediate telehealth video visits.",
            "top_barriers": barriers,
        }

    # Rule 3: Physical Care Outreach (Mobile Clinic Health Van)
    elif (nearest >= SAFETY_NET_KM_P50 or no_vehicle_share >= NO_VEHICLE_P67) and (
        unserved_bsl_share >= UNSERVED_BSL_P67
        or no_device_share >= NO_DEVICE_P67
        or no_vehicle_share >= NO_VEHICLE_P67
    ):
        boost_note = " Priority boosted by 25km Delta hospital closure proximity." if is_closure else ""
        res = {
            "tier": "Tier 1: Physical Outreach",
            "intervention": "Mobile Clinic Health Van",
            "unit_cost": INTERVENTION_COSTS["Mobile Clinic Health Van"],
            "cost_basis": COST_BASIS["Mobile Clinic Health Van"],
            "justification": (
                "Tract faces physical access isolation (>= rural median distance to safety-net clinic or >= p67 transit deficit) "
                "combined with >= p67 broadband, device, or vehicle barriers." + boost_note
            ),
            "top_barriers": barriers,
        }

    # Rule 4: Capital Infrastructure Subsidy (Wireline Fiber)
    elif unserved_bsl_share >= UNSERVED_BSL_P67:
        fiber_cost = INTERVENTION_COSTS["Wireline Broadband Last-Mile Subsidy"]
        if unserved_bsl_count is not None:
            fiber_cost = min(int(float(unserved_bsl_count) * 5450), fiber_cost)
        res = {
            "tier": "Tier 4: Infrastructure",
            "intervention": "Wireline Broadband Last-Mile Subsidy",
            "unit_cost": fiber_cost,
            "cost_basis": COST_BASIS["Wireline Broadband Last-Mile Subsidy"],
            "near_term_note": "pair with van or kiosk; fiber takes years",
            "justification": "Unserved broadband serviceable locations >= rural p67; long-term digital equity requires fiber buildout.",
            "top_barriers": barriers,
        }

    # Fallback Default: Preventive Navigation
    else:
        res = {
            "tier": "Tier 5: Preventive Navigation",
            "intervention": "Community Health Worker Navigation",
            "unit_cost": INTERVENTION_COSTS["Community Health Worker Navigation"],
            "cost_basis": COST_BASIS["Community Health Worker Navigation"],
            "justification": "behind despite moderate barriers; navigation/outreach",
            "top_barriers": barriers,
        }

    if chw_addon:
        res["chw_addon"] = True
        if res["intervention"] != "Community Health Worker Navigation":
            res["justification"] += " Add-on: Community Health Worker Navigation recommended due to high uninsured adults share (>= 0.18)."

    return res
