-- checkup_gap_model.sql - Primary Production BigQuery ML Model
-- Agents for Impact 2026: Digital Connectivity & Telehealth Access Equity
--
-- Strict Modeling Hygiene:
--   1. Leakage Prevention: Excludes routine_checkup_within_1yr_pct & state_mean_checkup_pct.
--   2. Collinearity Guardrail: Excludes satellite_only_bsl_count.
--   3. Bias Guardrail: Demographic audit_* columns excluded from training (used post-hoc only).

CREATE OR REPLACE MODEL `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth.checkup_gap_model`
OPTIONS (
  model_type = 'LINEAR_REG',
  l2_reg = 0.5,
  data_split_method = 'AUTO_SPLIT',
  enable_global_explain = TRUE,
  input_label_cols = ['checkup_gap_pct_pts']
) AS
SELECT * EXCEPT (census_tract_geoid, state_code)
FROM `qwiklabs-gcp-00-bf8ffd42eeb5.ms_a4i_telehealth.v_tract_training_features`;
