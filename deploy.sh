#!/usr/bin/env bash
# ==============================================================================
# deploy.sh - Safe Build, Deploy & Automated Verification Script
# MS Delta Telehealth & Post-Closure Triage Assistant (A4I 2026)
# ==============================================================================
set -e

SERVICE_NAME="${SERVICE_NAME:-a4i-telehealth-agent}"
REGION="${REGION:-us-central1}"
DEFAULT_URL="https://a4i-telehealth-agent-l2k7yfjn7q-uc.a.run.app"

echo "================================================================================"
echo "🚀 A4I 2026 Telehealth Assistant: Build, Deploy & Automated Verification"
echo "================================================================================"
echo "Service Name : ${SERVICE_NAME}"
echo "Region       : ${REGION}"
echo "Git Commit   : $(git rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
echo "================================================================================"

# Step 1: Pre-flight environment check
command -v gcloud >/dev/null 2>&1 || { echo "❌ Error: gcloud CLI is required but not installed."; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "❌ Error: python3 is required but not installed."; exit 1; }

# Step 2: Run pre-deploy verification against existing live endpoint
echo ""
if [ "${SKIP_PRE_DEPLOY:-0}" != "1" ]; then
  echo "--- Step 1/3: Running Pre-Deploy Regression Test Suite ---"
  TARGET_URL="${DEFAULT_URL}" python3 tests/test_live_app.py || echo "⚠️  Pre-deploy check against old live revision had warnings; proceeding with fresh build & deploy..."
else
  echo "--- Step 1/3: Skipping Pre-Deploy Check (SKIP_PRE_DEPLOY=1) ---"
fi

# Step 3: Deploy container source to Cloud Run
echo ""
echo "--- Step 2/3: Deploying to Google Cloud Run (${SERVICE_NAME}) ---"
gcloud run deploy "${SERVICE_NAME}" \
  --source . \
  --region "${REGION}" \
  --allow-unauthenticated

# Step 4: Retrieve live service URL and run post-deploy smoke gate
echo ""
echo "--- Step 3/3: Running Post-Deploy Live Smoke Gate ---"
LIVE_URL=$(gcloud run services describe "${SERVICE_NAME}" --region "${REGION}" --format="value(status.url)" 2>/dev/null || echo "${DEFAULT_URL}")
echo "Verifying live service at: ${LIVE_URL}"

TARGET_URL="${LIVE_URL}" python3 tests/test_live_app.py

echo ""
echo "================================================================================"
echo "✅ DEPLOYMENT & VERIFICATION COMPLETE!"
echo "Service is live, healthy, and verified at:"
echo "👉 ${LIVE_URL}"
echo "================================================================================"
