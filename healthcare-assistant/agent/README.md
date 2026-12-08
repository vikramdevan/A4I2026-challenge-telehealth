# Mississippi Telehealth Access & Broadband Equity Assistant (`agent/`)

Autonomous planning and triage agent built for the **Agents for Impact 2026 Challenge**. This service combines **Google Agent Development Kit (ADK)**, **Gemini 2.5 Flash**, **BigQuery ML (`ML.EXPLAIN_PREDICT`)**, and deterministic triage guardrails to allocate telehealth and broadband interventions across Mississippi Delta communities impacted by hospital closures.

- **Live Cloud Run Microservice:** `https://a4i-telehealth-agent-234163403341.us-central1.run.app/`
- **Dashboard Frontend:** `https://ms-telehealth-dashboard-234163403341.us-central1.run.app/`

---

## 1. Architectural Overview

```
                                  +-----------------------------------------------+
                                  |                 User Request                  |
                                  |    (Web Chat UI or REST POST /api/triage)     |
                                  +-----------------------------------------------+
                                                          |
                                                          v
                                  +-----------------------------------------------+
                                  |          FastAPI Microservice (main.py)       |
                                  |          Cloud Run · Port 8080 · CORS         |
                                  +-----------------------------------------------+
                                                          |
                                                          v
                                  +-----------------------------------------------+
                                  |             Google ADK Agent (agent.py)        |
                                  |         Gemini 2.5 Flash Reasoning Engine     |
                                  |         Grounding Rules 1-7 & Rawlsian Equity |
                                  +-----------------------------------------------+
                                             |              |              |
                    +------------------------+              |              +------------------------+
                    |                                       |                                       |
                    v                                       v                                       v
+---------------------------------------+ +-----------------------------------+ +-------------------------------------+
|        Tool: ml_explain.py            | |        Tool: triage_rules.py      | |        Tool: equity_audit.py        |
| BigQuery ML ML.EXPLAIN_PREDICT        | | Deterministic 4-Tier Matcher      | | Demographic Fairness Auditor        |
| checkup_gap_model (R²=0.136, MAE=1.03)| | Dead-Zone Tablet Guardrail        | | Tracks Black, Hispanic, Native,     |
| Explains cellular & clinic drivers    | | Two-Phase Budget Allocation Engine| | White cohorts; confirms 0 bias      |
+---------------------------------------+ +-----------------------------------+ +-------------------------------------+
                    |                                       |                                       |
                    +------------------------+              |              +------------------------+
                                             |              |              |
                                             v              v              v
                                  +-----------------------------------------------+
                                  |        Google Cloud BigQuery (bq_client.py)   |
                                  |    ms_a4i_telehealth.tract_planning_mart      |
                                  |    18 Closures · 90 Clinics · 65 MS Tracts    |
                                  +-----------------------------------------------+
```

---

## 2. Agent Modules & Tools

### `agent.py` (ADK Agent & Orchestration)
- Initializes Google Agent Development Kit runtime with Gemini 2.5 Flash.
- Exposes callable tools: `handle_planning_request`, `handle_explain_request`, and `handle_diagnostics_request`.
- Enforces strict system instructions embedding:
  - **Budget Ceiling:** Invariant \$1,800,000 maximum allocation.
  - **Empirical Unit Costs:**
    - Mobile Clinic Health Van: **\$95,000**
    - Wireline Broadband Subsidy: **\$85,000**
    - Community Telehealth Kiosk: **\$55,000**
    - Cellular Tablet Lending Kit: **\$35,000**
  - **Rule 7 (Rawlsian Equity vs. Utilitarian Scale):** Synthesizes utilitarian population reach (67,912 residents across 24 tracts) with Rawlsian difference principle (prioritizing the most vulnerable, isolated, and hospital-deprived tracts).
  - **Dead-Zone Prevention:** Avoids the **\$980,000 (59.6%)** taxpayer waste of naive 100%-tablet programs by allocating 0 tablets to unserved broadband tracts.

### `tools/ml_explain.py` (BigQuery ML Explainability)
- Queries `ML.EXPLAIN_PREDICT` against the production `checkup_gap_model` ($R^2 = 0.136$, $MAE = 1.033$).
- Surfaces top-3 localized barrier attributions per tract (e.g. `cellular_only_share`, `nearest_safety_net_km`).
- Guaranteed **zero target leakage** (excludes checkup rate columns) and **zero demographic training features** (`audit_*` race features excluded).

### `tools/triage_rules.py` (Deterministic Triage & Allocation)
- Implements the 4-tier decision tree:
  1. **Tier 1 (Offline Transit Desert):** Closure within 25 km, unserved broadband, high no-vehicle share $\rightarrow$ **Mobile Clinic Health Van** (\$95k).
  2. **Tier 2 (Broadband Infrastructure Deficit):** Unserved broadband location share $\ge 30\%$ $\rightarrow$ **Wireline Broadband Subsidy** (\$85k).
  3. **Tier 3 (Safety-Net Anchor):** Statutory safety-net clinic (FQHC/CAH) $\le 10$ km $\rightarrow$ **Community Telehealth Kiosk** (\$55k).
  4. **Tier 4 (Hardware Poverty):** Served LTE/broadband $\ge 70\%$, no computing device $\ge 15\%$ $\rightarrow$ **Cellular-Enabled Tablet Lending Kit** (\$35k).
- **Two-Phase Allocation:**
  - *Phase 1:* Urgent checkup gap remediation (\$1.14M allocated across 24 tracts).
  - *Phase 2:* Reinvests remaining funds (\$660k) into last-mile fiber broadband buildout for remaining unserved tracts, achieving full \$1.8M utilization.

### `tools/equity_audit.py` (Demographic Fairness & Civil Rights Audit)
- Evaluates allocations across 4 demographic cohorts (`audit_black_share`, `audit_hispanic_share`, `audit_indigenous_share`, `audit_white_share`).
- Verifies post-hoc equity lifting:
  - **+36.9 percentage points** higher Black population share in funded tracts vs. statewide average.
  - **+13.8 percentage points** higher poverty rate in funded tracts.
  - Confirms affirmative, non-discriminatory resource distribution without algorithmic redlining.

### `tools/bq_client.py` (Resilient BigQuery Connector)
- Manages authenticated Google Cloud BigQuery client connections with automatic retry logic.
- Falls back gracefully to bundled data marts during offline unit test execution.

---

## 3. Microservice API Reference

The service is exposed via FastAPI in `main.py`.

### `GET /health`
Returns service status, GCP project ID, and active BigQuery dataset.
```json
{
  "status": "healthy",
  "service": "a4i-telehealth-agent",
  "project": "qwiklabs-gcp-00-bf8ffd42eeb5",
  "dataset": "ms_a4i_telehealth"
}
```

### `GET /prompt`
Returns the production system prompt and operational guidelines governing agent responses.

### `POST /api/triage`
Executes end-to-end multi-county simulation and returns tract-level intervention assignments.
```json
// Request
{
  "budget_limit": 1800000.0,
  "county_filter": ["Leflore", "Coahoma", "Washington", "Sunflower", "Bolivar"],
  "user_query": "Allocate funds prioritizing tracts affected by the Greenwood Leflore closure"
}
```

---

## 4. Local Testing & Verification

Run the dedicated test suite:
```bash
# Run unit tests for triage matching rules & cost models
python3 agent/test_agent.py

# Run live integration test suite against Cloud Run
python3 tests/test_live_app.py
```
