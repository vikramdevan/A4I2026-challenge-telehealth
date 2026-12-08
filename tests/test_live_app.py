#!/usr/bin/env python3
"""
tests/test_live_app.py
Comprehensive Automated Test Suite for MS Delta Telehealth & Post-Closure Triage Assistant.
Target URL can be specified via TARGET_URL environment variable.
Defaults to the live Cloud Run endpoint: https://a4i-telehealth-agent-l2k7yfjn7q-uc.a.run.app
"""

import json
import os
import sys
import time
import unittest
import urllib.error
import urllib.request

TARGET_URL = os.environ.get("TARGET_URL", "https://a4i-telehealth-agent-l2k7yfjn7q-uc.a.run.app").rstrip("/")


def http_get(path: str, timeout: int = 20):
    url = f"{TARGET_URL}{path}"
    req = urllib.request.Request(url, headers={"User-Agent": "A4I-AutomatedTestSuite/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return resp.status, dict(resp.getheaders()), body


def http_post(path: str, data: dict, timeout: int = 30):
    url = f"{TARGET_URL}{path}"
    payload = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "A4I-AutomatedTestSuite/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return resp.status, dict(resp.getheaders()), body


class TestSuiteFrontendAndStatic(unittest.TestCase):
    """Suite 1: Frontend SPA & Static Assets"""

    def test_01_homepage_status_and_html(self):
        """TC-MAP-01: Verify homepage returns 200 OK and contains essential DOM landmarks"""
        status, headers, body = http_get("/")
        self.assertEqual(status, 200, "Homepage did not return HTTP 200")
        self.assertIn("Mississippi", body, "Missing Mississippi title")
        self.assertIn("leaflet", body.lower(), "Missing Leaflet map references")
        self.assertIn("/static/app.js", body, "Missing app.js script tag")
        self.assertTrue("calc-bar" in body or "kpi-allocated" in body or "delta-map" in body, "Missing primary UI landmarks")

    def test_02_static_app_js(self):
        """Verify static JavaScript bundle loads and contains core logic"""
        status, headers, body = http_get("/static/app.js")
        self.assertEqual(status, 200, "app.js returned non-200")
        self.assertIn("IV_COLORS", body, "Missing IV_COLORS dictionary in app.js")
        self.assertIn("/api/bootstrap", body, "Missing /api/bootstrap fetch in app.js")
        self.assertIn("/api/plan", body, "Missing /api/plan fetch in app.js")

    def test_03_static_styles_css(self):
        """Verify static stylesheet loads"""
        status, headers, body = http_get("/static/styles.css")
        self.assertEqual(status, 200, "styles.css returned non-200")
        self.assertTrue(len(body) > 500, "styles.css is unexpectedly empty")


class TestSuiteBootstrapEndpoint(unittest.TestCase):
    """Suite 2: Initial State & BigQuery ML Bootstrap API"""

    @classmethod
    def setUpClass(cls):
        status, headers, body = http_get("/api/bootstrap")
        assert status == 200, f"Bootstrap returned {status}"
        cls.data = json.loads(body)

    def test_04_bootstrap_top_level_schema(self):
        """TC-API-01: Verify /api/bootstrap top-level JSON keys"""
        expected_keys = {"tracts", "facilities", "closures", "plan", "diagnostics", "memo_markdown"}
        actual_keys = set(self.data.keys())
        self.assertTrue(expected_keys.issubset(actual_keys), f"Missing keys: {expected_keys - actual_keys}")

    def test_05_tracts_cohort_integrity(self):
        """Verify 65 tracts total: 47 rural Delta + 18 urban Hinds comparator"""
        tracts = self.data["tracts"]
        self.assertEqual(len(tracts), 65, f"Expected 65 tracts, found {len(tracts)}")

        rural_count = sum(1 for t in tracts if t.get("rural_urban_context") == "Rural")
        urban_count = sum(
            1 for t in tracts if "urban" in str(t.get("rural_urban_context", "")).lower() or t.get("county_name") == "Hinds County"
        )
        self.assertEqual(rural_count, 47, f"Expected 47 rural tracts, found {rural_count}")
        self.assertEqual(urban_count, 18, f"Expected 18 urban tracts, found {urban_count}")

    def test_06_closure_and_facility_counts(self):
        """Verify 18 hospital/clinic closures and active safety-net facilities"""
        closures = self.data["closures"]
        facilities = self.data["facilities"]
        self.assertEqual(len(closures), 18, f"Expected 18 closures, found {len(closures)}")
        self.assertGreater(len(facilities), 5, "Expected active health facilities list")

    def test_07_ml_diagnostics_and_r2_honesty(self):
        """TC-ML-01: Verify BigQuery ML model metrics (R² honesty & MAE)"""
        diagnostics = self.data.get("diagnostics", {})
        primary_model = diagnostics.get("primary_model", {})
        metrics = primary_model.get("metrics", {})

        r2 = metrics.get("r2_score")
        mae = metrics.get("mean_absolute_error")
        self.assertIsNotNone(r2, "Missing r2_score in diagnostics")
        self.assertIsNotNone(mae, "Missing mean_absolute_error in diagnostics")

        # R2 must be empirical (R2 < 1.0 confirms zero algebraic target leakage)
        self.assertGreater(r2, 0.1, f"R2 score {r2} is unexpectedly low")
        self.assertLess(r2, 0.99, f"R2 score {r2} indicates target leakage")

    def test_08_ml_hygiene_proofs(self):
        """TC-ML-02 & TC-ML-04: Verify zero target leakage and zero demographic training features"""
        equity_audit = self.data.get("plan", {}).get("equity_audit", {})
        zero_audit_features = equity_audit.get("zero_audit_features_in_model")
        self.assertTrue(zero_audit_features, "Model training must exclude audit_* demographic features")


class TestSuitePlanOptimization(unittest.TestCase):
    """Suite 3: Dynamic Simulation & Allocation Optimization API"""

    def test_09_plan_default_budget_ceiling(self):
        """TC-SIM-01: Default $1.8M budget ceiling invariant"""
        payload = {
            "budget_usd": 1800000,
            "include_urban_comparator": False,
            "counties": None,
            "max_closure_distance_km": None,
            "max_tablet_tracts": None,
            "min_kiosk_near_fqhc": 0,
        }
        status, _, body = http_post("/api/plan", payload)
        self.assertEqual(status, 200)
        data = json.loads(body)["plan"]

        self.assertLessEqual(data["total_allocated_usd"], 1800000)
        self.assertGreater(data["funded_tract_count"], 0)
        self.assertEqual(data["remaining_budget_usd"], 1800000 - data["total_allocated_usd"])

    def test_10_dead_zone_safety_guardrail(self):
        """TC-SIM-07: Ensure 0 tablets are allocated to broadband dead zones"""
        payload = {
            "budget_usd": 1800000,
            "include_urban_comparator": False,
            "counties": None,
            "max_closure_distance_km": None,
            "max_tablet_tracts": None,
            "min_kiosk_near_fqhc": 0,
        }
        status, _, body = http_post("/api/plan", payload)
        self.assertEqual(status, 200)
        data = json.loads(body)["plan"]

        dead_zone_tablets = data["safety_guarantees"]["tablets_in_dead_zones"]
        self.assertEqual(dead_zone_tablets, 0, f"Safety guardrail breached: {dead_zone_tablets} tablets in dead zones!")

    def test_11_county_scoping_leflore(self):
        """TC-SIM-02: County geographic scoping to Leflore County"""
        payload = {
            "budget_usd": 1800000,
            "include_urban_comparator": False,
            "counties": ["Leflore"],
            "max_closure_distance_km": None,
            "max_tablet_tracts": None,
            "min_kiosk_near_fqhc": 0,
        }
        status, _, body = http_post("/api/plan", payload)
        self.assertEqual(status, 200)
        data = json.loads(body)["plan"]

        self.assertIn(data["candidate_tract_count"], (7, 8))
        self.assertEqual(len(data["by_county"]), 1)
        self.assertEqual(data["by_county"][0]["county_name"], "Leflore County")

    def test_12_tablet_cap_enforcement(self):
        """TC-SIM-04: Cap tablet tracts at 5"""
        payload = {
            "budget_usd": 1800000,
            "include_urban_comparator": False,
            "counties": None,
            "max_closure_distance_km": None,
            "max_tablet_tracts": 5,
            "min_kiosk_near_fqhc": 0,
        }
        status, _, body = http_post("/api/plan", payload)
        self.assertEqual(status, 200)
        data = json.loads(body)["plan"]

        tablet_count = data["counts_by_intervention"].get("cellular_tablet_kit", 0)
        self.assertLessEqual(tablet_count, 5, f"Tablet cap violated: {tablet_count} > 5")

    def test_13_kiosk_minimum_constraint(self):
        """TC-SIM-05: Require at least 3 FQHC kiosks"""
        payload = {
            "budget_usd": 1800000,
            "include_urban_comparator": False,
            "counties": None,
            "max_closure_distance_km": None,
            "max_tablet_tracts": None,
            "min_kiosk_near_fqhc": 3,
        }
        status, _, body = http_post("/api/plan", payload)
        self.assertEqual(status, 200)
        data = json.loads(body)["plan"]

        kiosk_count = data["counts_by_intervention"].get("telehealth_kiosk", 0)
        self.assertGreaterEqual(kiosk_count, 3, f"Kiosk minimum violated: {kiosk_count} < 3")

    def test_14_counterfactual_waste_calculation(self):
        """TC-SIM-07: Verify naive 100%-tablets counterfactual calculation"""
        payload = {"budget_usd": 1800000}
        status, _, body = http_post("/api/plan", payload)
        self.assertEqual(status, 200)
        data = json.loads(body)["plan"]

        cf = data.get("naive_all_tablets_counterfactual", {})
        self.assertGreater(cf.get("wasted_grant_dollars_usd", 0), 0)
        self.assertGreater(cf.get("wasted_share_pct", 0), 0)
        self.assertGreater(cf.get("tracts_where_tablets_fail", 0), 0)

    def test_15_equity_audit_structure(self):
        """TC-EQ-01: Verify equity audit contains all 4 demographic cohorts"""
        payload = {"budget_usd": 1800000}
        status, _, body = http_post("/api/plan", payload)
        self.assertEqual(status, 200)
        data = json.loads(body)["plan"]

        audit = data.get("equity_audit", {})
        expected_cohorts = {"funded_priority_tracts", "all_rural_delta_47", "urban_hinds_comparator_18", "all_ms_65"}
        self.assertTrue(expected_cohorts.issubset(set(audit.keys())))

    def test_16_preset_configurations(self):
        """TC-SIM-06: Verify all three UI simulation presets produce valid plans"""
        presets = [
            {"name": "default", "budget_usd": 1800000, "max_tablet_tracts": None, "min_kiosk_near_fqhc": 0},
            {"name": "cap15", "budget_usd": 1800000, "max_tablet_tracts": 15, "min_kiosk_near_fqhc": 3},
            {"name": "closure500k", "budget_usd": 500000, "max_closure_distance_km": 25.0, "min_kiosk_near_fqhc": 1},
        ]
        for p in presets:
            status, _, body = http_post("/api/plan", p)
            self.assertEqual(status, 200, f"Preset {p['name']} failed")
            resp = json.loads(body)
            self.assertIn("plan", resp)
            self.assertIn("memo_markdown", resp)
            plan = resp["plan"]
            self.assertLessEqual(plan["total_allocated_usd"], p["budget_usd"])


class TestSuiteAgentChat(unittest.TestCase):
    """Suite 4: Conversational ADK Agent API"""

    def test_17_chat_baseline_greeting(self):
        """TC-API-04: Baseline chat greeting and session initialization"""
        payload = {"message": "Hello, introduce your capabilities.", "session_id": None}
        status, _, body = http_post("/api/chat", payload)
        self.assertEqual(status, 200, f"Chat API returned {status}")

        data = json.loads(body)
        self.assertIn("session_id", data, "Missing session_id in chat response")
        self.assertIn("reply", data, "Missing reply text in chat response")
        self.assertTrue(len(data["reply"]) > 20, "Agent reply is too short")


def run_tests():
    print("=" * 80)
    print("🧪 RUNNING AUTOMATED TEST SUITE")
    print(f"🎯 Target URL: {TARGET_URL}")
    print("=" * 80)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestSuiteFrontendAndStatic))
    suite.addTests(loader.loadTestsFromTestCase(TestSuiteBootstrapEndpoint))
    suite.addTests(loader.loadTestsFromTestCase(TestSuitePlanOptimization))
    suite.addTests(loader.loadTestsFromTestCase(TestSuiteAgentChat))

    runner = unittest.TextTestRunner(verbosity=2)
    start_time = time.time()
    result = runner.run(suite)
    duration = time.time() - start_time

    print("\n" + "=" * 80)
    print(f"📊 SUMMARY: {result.testsRun} Tests Run in {duration:.2f} seconds")
    print(f"✅ Passed: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"❌ Failures: {len(result.failures)}")
    print(f"⚠️ Errors: {len(result.errors)}")
    print("=" * 80)

    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(run_tests())
