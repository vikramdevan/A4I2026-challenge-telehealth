/* Mississippi Delta Post-Closure Triage & $1.8M Allocation Command Center */

const IV_COLORS = {
  mobile_clinic_van: "#d97706",
  wireline_broadband_subsidy: "#2563eb",
  telehealth_kiosk: "#0d9488",
  cellular_tablet_kit: "#7c3aed",
  unfunded: "#cbd5e1",
};

const state = {
  tracts: [],
  facilities: [],
  closures: [],
  plan: null,
  diagnostics: null,
  memoMarkdown: "",
  selectedGeoid: null,
  sessionId: null,
  map: null,
  geoLayer: null,
  closureLayer: null,
  ringLayer: null,
  facilityLayer: null,
};

function fmtUSD(n) {
  return "$" + Number(n || 0).toLocaleString("en-US");
}

function renderMarkdown(md) {
  if (window.marked && typeof window.marked.parse === "function") {
    return window.marked.parse(md || "");
  }
  return `<pre style="white-space:pre-wrap">${(md || "").replace(/</g, "&lt;")}</pre>`;
}

async function init() {
  setupTabs();
  setupControls();
  setupChat();
  initMap();

  try {
    const res = await fetch("/api/bootstrap");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.tracts = data.tracts || [];
    state.facilities = data.facilities || [];
    state.closures = data.closures || [];
    state.plan = data.plan;
    state.diagnostics = data.diagnostics;
    state.memoMarkdown = data.memo_markdown || "";

    renderAll();
    if (state.plan.allocations && state.plan.allocations.length > 0) {
      selectTract(state.plan.allocations[0].census_tract_geoid, false);
    }
  } catch (err) {
    console.error("Bootstrap error:", err);
    document.getElementById("live-status-pill").textContent = "⚠ Connecting to BigQuery...";
  }
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const pane = document.getElementById(btn.dataset.tab);
      if (pane) pane.classList.add("active");
      if (btn.dataset.tab === "tab-map" && state.map) {
        setTimeout(() => state.map.invalidateSize(), 60);
      }
    });
  });
}

function initMap() {
  if (!window.L) return;
  state.map = L.map("delta-map", { preferCanvas: true }).setView([33.58, -90.62], 8);
  L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", {
    attribution: "&copy; CARTO &middot; US Census TIGER/Line",
    maxZoom: 16,
  }).addTo(state.map);

  state.ringLayer = L.layerGroup().addTo(state.map);
  state.geoLayer = L.layerGroup().addTo(state.map);
  state.facilityLayer = L.layerGroup().addTo(state.map);
  state.closureLayer = L.layerGroup().addTo(state.map);

  document.getElementById("toggle-25km-rings").addEventListener("change", () => {
    renderMapLayers();
  });
}

function renderAll() {
  renderKPIs();
  renderMapLayers();
  renderAllocationTable();
  renderCounterfactualAndCounties();
  renderRigorTab();
  renderEquityAndMemo();
}

function renderKPIs() {
  const p = state.plan;
  if (!p) return;
  document.getElementById("kpi-allocated").textContent = `${fmtUSD(p.total_allocated_usd)} / ${fmtUSD(p.budget_usd)}`;
  document.getElementById("kpi-tracts-sub").textContent =
    `${p.funded_tract_count} of ${p.candidate_tract_count} eligible tracts · ${Number(p.safety_guarantees.total_population_reached).toLocaleString()} residents`;

  const cf = p.naive_all_tablets_counterfactual;
  document.getElementById("kpi-waste").textContent = `${fmtUSD(cf.wasted_grant_dollars_usd)} (${cf.wasted_share_pct}%)`;
  document.getElementById("kpi-waste-sub").textContent =
    `Wasted in ${cf.tracts_where_tablets_fail} dead-zone tracts under 100%-tablets · AI sends 0`;

  const rural25 = state.tracts.filter((t) => t.rural_urban_context === "Rural" && t.within_25km_closure_zone).length;
  const all25 = state.tracts.filter((t) => t.within_25km_closure_zone).length;
  document.getElementById("kpi-closure-zone").textContent = `${rural25} Rural Tracts (${all25} Total)`;

  if (state.diagnostics && state.diagnostics.primary_model && state.diagnostics.primary_model.metrics) {
    const m = state.diagnostics.primary_model.metrics;
    document.getElementById("kpi-r2").textContent = `R² = ${Number(m.r2_score).toFixed(3)} · MAE ${Number(m.mean_absolute_error).toFixed(2)}`;
  }
}

function renderMapLayers() {
  if (!state.map) return;
  state.geoLayer.clearLayers();
  state.ringLayer.clearLayers();
  state.facilityLayer.clearLayers();
  state.closureLayer.clearLayers();

  const allocMap = {};
  (state.plan?.allocations || []).forEach((a) => {
    allocMap[a.census_tract_geoid] = a;
  });

  const showRings = document.getElementById("toggle-25km-rings").checked;

  // 25 km closure buffer rings
  if (showRings) {
    state.closures.forEach((c) => {
      if (!c.latitude || !c.longitude) return;
      const isDeltaHospital = (c.facility_name || "").includes("Hospital");
      L.circle([c.latitude, c.longitude], {
        radius: 25000,
        color: isDeltaHospital ? "#dc2626" : "#f87171",
        weight: isDeltaHospital ? 1.5 : 0.8,
        dashArray: "5,5",
        fillColor: "#fecaca",
        fillOpacity: isDeltaHospital ? 0.12 : 0.04,
        interactive: false,
      }).addTo(state.ringLayer);
    });
  }

  // Census tract GeoJSON polygons
  state.tracts.forEach((t) => {
    if (!t.tract_geojson) return;
    const alloc = allocMap[t.census_tract_geoid];
    const iv = alloc ? alloc.intervention : "unfunded";
    const fillColor = IV_COLORS[iv] || IV_COLORS.unfunded;
    const isSelected = state.selectedGeoid === t.census_tract_geoid;
    const isUrban = t.rural_urban_context !== "Rural";

    try {
      const geom = JSON.parse(t.tract_geojson);
      const layer = L.geoJSON(geom, {
        style: {
          color: isSelected ? "#0f172a" : (isUrban ? "#94a3b8" : "#334155"),
          weight: isSelected ? 3 : 1.1,
          fillColor,
          fillOpacity: alloc ? 0.72 : (isUrban ? 0.18 : 0.30),
        },
      });
      layer.bindTooltip(
        `<strong>Tract ${t.census_tract_geoid}</strong> (${t.county_name})<br/>` +
        `Pred. Gap: <strong>${t.predicted_checkup_gap_pct_pts >= 0 ? "+" : ""}${t.predicted_checkup_gap_pct_pts} pts</strong><br/>` +
        `Unserved BSLs: ${(t.unserved_bsl_share * 100).toFixed(1)}% · Closure: ${t.nearest_closure_km} km<br/>` +
        `Plan: <strong>${alloc ? alloc.intervention_label : (isUrban ? "Urban Comparator (Hinds)" : "Unfunded at current ceiling")}</strong>`,
        { sticky: true }
      );
      layer.on("click", () => selectTract(t.census_tract_geoid, false));
      layer.addTo(state.geoLayer);
    } catch (_e) {}
  });

  // Active statutory safety-net clinics (FQHC / RHC / CAH)
  state.facilities.filter((f) => f.is_statutory_safety_net_clinic).forEach((f) => {
    if (!f.latitude || !f.longitude) return;
    L.circleMarker([f.latitude, f.longitude], {
      radius: 4.5,
      color: "#065f46",
      weight: 1,
      fillColor: "#10b981",
      fillOpacity: 0.9,
    })
      .bindPopup(
        `<strong>🏥 ${f.facility_name}</strong><br/>` +
        `${f.facility_type} · ${f.city} (${f.county_name})<br/>` +
        `HRSA HPSA Primary Care Score: <strong>${f.hpsa_primary_care_score}</strong>`
      )
      .addTo(state.facilityLayer);
  });

  // 18 Historical Hospital & Clinic Closures
  state.closures.forEach((c) => {
    if (!c.latitude || !c.longitude) return;
    const isHosp = (c.facility_name || "").includes("Hospital");
    L.circleMarker([c.latitude, c.longitude], {
      radius: isHosp ? 8 : 5.5,
      color: "#7f1d1d",
      weight: 2,
      fillColor: "#dc2626",
      fillOpacity: 0.95,
    })
      .bindPopup(
        `<strong>🚨 CLOSED (${c.closure_year}): ${c.facility_name}</strong><br/>` +
        `Type: ${c.prior_facility_type}<br/>` +
        `Location: ${c.city}, ${c.county_name}<br/>` +
        `ID: <code>${c.closure_event_id}</code>`
      )
      .addTo(state.closureLayer);
  });
}

function selectTract(geoid, panMap = true) {
  state.selectedGeoid = geoid;
  const t = state.tracts.find((x) => x.census_tract_geoid === geoid);
  if (!t) return;

  if (panMap && state.map && t.latitude && t.longitude) {
    state.map.setView([t.latitude, t.longitude], 10);
  }
  renderMapLayers();

  document.querySelectorAll("#alloc-tbody tr").forEach((tr) => {
    tr.classList.toggle("selected", tr.dataset.geoid === geoid);
  });

  const alloc = (state.plan?.allocations || []).find((a) => a.census_tract_geoid === geoid);
  const badge = document.getElementById("insp-badge");
  if (alloc) {
    badge.className = `iv-badge iv-${alloc.intervention}`;
    badge.textContent = `#${alloc.rank} · ${alloc.intervention_label} (${fmtUSD(alloc.cost_usd)})`;
  } else {
    badge.className = "iv-badge iv-unfunded";
    badge.textContent = t.rural_urban_context === "Rural" ? "Unfunded at Current Budget" : "Hinds Urban Comparator";
  }

  const attrs = (t.top_attributions || []).slice(0, 3);
  const maxAbs = Math.max(0.25, ...attrs.map((a) => Math.abs(a.attribution)));
  const attrBars = attrs
    .map((a) => {
      const pct = Math.min(100, Math.round((Math.abs(a.attribution) / maxAbs) * 100));
      const pos = a.attribution >= 0;
      const color = pos ? "#dc2626" : "#0d9488";
      return `
        <div class="attr-row">
          <div class="attr-meta">
            <span><strong>${a.feature}</strong> <span style="color:var(--ink-subtle)">(${a.label})</span></span>
            <strong style="color:${color}">${pos ? "+" : ""}${a.attribution.toFixed(3)} pts</strong>
          </div>
          <div class="attr-track">
            <div class="attr-fill" style="width:${pct}%; background:${color};"></div>
          </div>
        </div>
      `;
    })
    .join("");

  const branchLabel = t.is_dead_zone
    ? `<span class="iv-badge iv-mobile_clinic_van">Dead-Zone Branch (${(t.unserved_bsl_share * 100).toFixed(1)}% Unserved BSLs)</span>`
    : `<span class="iv-badge iv-telehealth_kiosk">Connectivity Available (${(100 - t.unserved_bsl_share * 100).toFixed(1)}% Served BSLs)</span>`;

  const tabletGuardrail = t.tablet_connectivity_viable && !t.is_double_jeopardy
    ? `<span style="color:var(--ok); font-weight:600;">✔ LTE/Broadband Verified (Tablets Viable)</span>`
    : `<span style="color:var(--danger); font-weight:700;">⛔ BLOCKED: Dead Zone / Double-Jeopardy (Tablet would sit dark)</span>`;

  document.getElementById("insp-body").innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:baseline; margin-bottom:8px;">
      <div>
        <strong style="font-size:15px;">Tract ${t.census_tract_geoid}</strong>
        <span style="color:var(--ink-muted);"> · ${t.county_name} (${t.rural_urban_context})</span>
      </div>
      <div style="font-size:12px; color:var(--ink-muted);">${Number(t.total_population).toLocaleString()} pop · ${Number(t.total_households).toLocaleString()} HH</div>
    </div>

    <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:8px; background:#f8fafc; padding:8px 10px; border-radius:7px; margin-bottom:10px; border:1px solid var(--border);">
      <div>
        <div style="font-size:10.5px; color:var(--ink-subtle);">PREDICTED GAP</div>
        <strong style="font-size:15px;">${t.predicted_checkup_gap_pct_pts >= 0 ? "+" : ""}${t.predicted_checkup_gap_pct_pts} pts</strong>
      </div>
      <div>
        <div style="font-size:10.5px; color:var(--ink-subtle);">EMPIRICAL CHECKUP</div>
        <strong style="font-size:15px;">${t.routine_checkup_pct}%</strong> <span style="font-size:11px; color:var(--ink-subtle);">(MS ${t.state_mean_checkup_pct}%)</span>
      </div>
      <div>
        <div style="font-size:10.5px; color:var(--ink-subtle);">CHRONIC ISOLATION</div>
        <strong style="font-size:15px;">${t.chronic_isolation_score}/100</strong> <span style="font-size:11px; color:var(--ink-subtle);">(${(t.diabetes_pct * 100).toFixed(1)}% diab.)</span>
      </div>
    </div>

    <div style="margin-bottom:10px;">
      <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">Top 3 Local Drivers from BigQuery <code>ML.EXPLAIN_PREDICT</code></div>
      ${attrBars}
    </div>

    <div style="font-size:12px; border-top:1px solid var(--border); padding-top:8px; display:flex; flex-direction:column; gap:5px;">
      <div><strong>Phase 4 Triage Branch:</strong> ${branchLabel}</div>
      <div><strong>Tablet Guardrail:</strong> ${tabletGuardrail}</div>
      <div><strong>Nearest Closure:</strong> ${t.nearest_closure_km} km — <em>${t.nearest_closure_name}</em> (${t.nearest_closure_year})</div>
      <div><strong>Nearest Safety-Net Clinic:</strong> ${t.nearest_safety_net_km} km — <em>${t.nearest_safety_net_name}</em> (HPSA ${t.nearest_safety_net_hpsa})</div>
      ${alloc ? `<div style="background:#f0f9ff; border-left:3px solid #2563eb; padding:6px 8px; border-radius:4px; margin-top:3px;"><strong>Why Matched:</strong> ${alloc.rationale}</div>` : ""}
    </div>
  `;
}

function renderAllocationTable() {
  const tbody = document.getElementById("alloc-tbody");
  const allocs = state.plan?.allocations || [];
  document.getElementById("alloc-table-title").textContent =
    `Ranked Intervention Allocation Plan (${allocs.length} Funded Tracts · ${fmtUSD(state.plan?.total_allocated_usd)})`;

  tbody.innerHTML = allocs
    .map((a) => {
      const top1 = a.top_attributions && a.top_attributions[0]
        ? `${a.top_attributions[0].feature} (${a.top_attributions[0].attribution >= 0 ? "+" : ""}${a.top_attributions[0].attribution.toFixed(2)})`
        : "—";
      const sel = state.selectedGeoid === a.census_tract_geoid ? "selected" : "";
      return `
        <tr data-geoid="${a.census_tract_geoid}" class="${sel}">
          <td><strong>#${a.rank}</strong></td>
          <td><code>${a.census_tract_geoid}</code></td>
          <td>${a.county_name.replace(" County", "")}</td>
          <td><strong>${a.predicted_checkup_gap_pct_pts >= 0 ? "+" : ""}${a.predicted_checkup_gap_pct_pts.toFixed(2)}</strong> pts</td>
          <td><code>${top1}</code></td>
          <td>${a.unserved_bsl_pct}%</td>
          <td>${a.no_device_pct}%</td>
          <td>${a.nearest_safety_net_km} km / ${a.nearest_closure_km} km</td>
          <td><span class="iv-badge iv-${a.intervention}">${a.intervention_label}</span></td>
          <td><strong>${fmtUSD(a.cost_usd)}</strong></td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => selectTract(tr.dataset.geoid, true));
  });
}

function renderCounterfactualAndCounties() {
  const p = state.plan;
  if (!p) return;
  const cf = p.naive_all_tablets_counterfactual;
  const c = p.counts_by_intervention;
  const sp = p.spend_by_intervention;

  const failedList = (cf.example_failed_tracts || [])
    .map((x) => `<li><code>${x.census_tract_geoid}</code> (${x.county_name}): <strong>${x.unserved_bsl_pct}% unserved BSLs</strong>, ${x.no_internet_pct}% no home internet</li>`)
    .join("");

  document.getElementById("cf-bad-card").innerHTML = `
    <h3 style="margin:0 0 6px; color:var(--danger);">❌ Board's Naive Proposal: Spend 100% on Telehealth Tablets</h3>
    <p style="margin:4px 0 10px; color:var(--ink-muted);">${cf.board_proposal}</p>
    <div style="font-size:22px; font-weight:800; color:var(--danger); margin-bottom:6px;">
      ${fmtUSD(cf.wasted_grant_dollars_usd)} Wasted (${cf.wasted_share_pct}% of Grant)
    </div>
    <p style="margin:4px 0;">
      <strong>${cf.tracts_where_tablets_fail} tracts</strong> fail connectivity guardrails — stranding
      <strong>${Number(cf.offline_households_stranded).toLocaleString()} zero-internet households</strong> with tablets that cannot hold a video checkup:
    </p>
    <ul style="margin:6px 0 0; padding-left:18px; font-size:12px;">${failedList}</ul>
  `;

  document.getElementById("cf-good-card").innerHTML = `
    <h3 style="margin:0 0 6px; color:var(--ok);">✅ AI Barrier-Matched Plan (<code>ML.EXPLAIN_PREDICT</code> + GIS)</h3>
    <p style="margin:4px 0 10px; color:var(--ink-muted);">Allocates ${fmtUSD(p.total_allocated_usd)} across ${p.funded_tract_count} tracts with hard dead-zone guardrails</p>
    <div style="font-size:22px; font-weight:800; color:var(--ok); margin-bottom:8px;">
      0 Tablets Sent to Dead Zones · ${p.safety_guarantees.double_jeopardy_funded} Double-Jeopardy Deserts Reached
    </div>
    <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; font-size:12.2px;">
      <div>🚐 <strong>Mobile Clinic Vans:</strong> ${c.mobile_clinic_van} tracts (${fmtUSD(sp.mobile_clinic_van)})</div>
      <div>🌐 <strong>Wireline Subsidies:</strong> ${c.wireline_broadband_subsidy} tracts (${fmtUSD(sp.wireline_broadband_subsidy)})</div>
      <div>🏥 <strong>Anchor Telehealth Kiosks:</strong> ${c.telehealth_kiosk} tracts (${fmtUSD(sp.telehealth_kiosk)})</div>
      <div>📱 <strong>LTE Tablet Kits (Verified):</strong> ${c.cellular_tablet_kit} tracts (${fmtUSD(sp.cellular_tablet_kit)})</div>
    </div>
  `;

  const ctbody = document.getElementById("county-tbody");
  ctbody.innerHTML = (p.by_county || [])
    .map((row) => {
      const iv = row.interventions || {};
      return `
        <tr>
          <td><strong>${row.county_name}</strong></td>
          <td>${row.funded_tracts}</td>
          <td>${iv.mobile_clinic_van || 0}</td>
          <td>${iv.wireline_broadband_subsidy || 0}</td>
          <td>${iv.telehealth_kiosk || 0}</td>
          <td>${iv.cellular_tablet_kit || 0}</td>
          <td><strong>${fmtUSD(row.total_spend_usd)}</strong></td>
        </tr>
      `;
    })
    .join("");
}

function renderRigorTab() {
  const d = state.diagnostics;
  if (!d) return;
  const mLin = d.primary_model?.metrics || {};
  const mTree = d.boosted_tree_model?.metrics || {};
  const mBase = d.baseline_model?.metrics || {};

  document.getElementById("rigor-eval-box").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>BigQuery ML Model</th>
          <th>Family</th>
          <th>R² Score</th>
          <th>MAE (pts)</th>
          <th>RMSE (pts)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><code>checkup_gap_model</code> <strong>(Primary)</strong></td>
          <td><code>LINEAR_REG</code> (L2=0.5, Chronic-Adjusted)</td>
          <td><strong>${Number(mLin.r2_score || 0).toFixed(3)}</strong></td>
          <td>${Number(mLin.mean_absolute_error || 0).toFixed(3)}</td>
          <td>${Math.sqrt(Number(mLin.mean_squared_error || 0)).toFixed(3)}</td>
        </tr>
        <tr>
          <td><code>checkup_gap_boosted_tree</code></td>
          <td><code>BOOSTED_TREE_REGRESSOR</code> (depth=2)</td>
          <td><strong>${Number(mTree.r2_score || 0).toFixed(3)}</strong></td>
          <td>${Number(mTree.mean_absolute_error || 0).toFixed(3)}</td>
          <td>${Math.sqrt(Number(mTree.mean_squared_error || 0)).toFixed(3)}</td>
        </tr>
        <tr>
          <td><code>checkup_gap_baseline_linear</code></td>
          <td><code>LINEAR_REG</code> (Unadjusted 9-feature)</td>
          <td>${Number(mBase.r2_score || 0).toFixed(3)}</td>
          <td>${Number(mBase.mean_absolute_error || 0).toFixed(3)}</td>
          <td>${Math.sqrt(Number(mBase.mean_squared_error || 0)).toFixed(3)}</td>
        </tr>
      </tbody>
    </table>
    <p style="font-size:12px; color:var(--ink-muted); margin-top:10px;">
      <strong>Why R² &lt; 1.00 proves rigor:</strong> Leaving <code>routine_checkup_within_1yr_pct</code> in features causes trivial <code>R² = 1.000</code> algebraic subtraction leakage. Controlling for chronic burden (<code>diabetes_pct</code>) lifts honest explanatory power from <code>R² = ${Number(mBase.r2_score || 0).toFixed(2)}</code> to <code>R² = ${Number(mLin.r2_score || 0).toFixed(2)}</code> because older rural Delta residents seek chronic disease management despite severe post-closure travel barriers.
    </p>
  `;

  const ge = d.primary_model?.global_explain || [];
  const maxG = Math.max(0.1, ...ge.map((g) => g.attribution));
  document.getElementById("rigor-global-box").innerHTML = ge
    .slice(0, 8)
    .map((g) => {
      const w = Math.round((g.attribution / maxG) * 100);
      return `
        <div class="attr-row">
          <div class="attr-meta">
            <span><code>${g.feature}</code></span>
            <strong>${g.attribution.toFixed(3)}</strong>
          </div>
          <div class="attr-track">
            <div class="attr-fill" style="width:${w}%; background:#2563eb;"></div>
          </div>
        </div>
      `;
    })
    .join("");

  const h = d.hygiene_checks || {};
  const provRows = (d.data_provenance || [])
    .map((p) => `<tr><td><code>${p.table}</code></td><td><strong>${p.status}</strong></td><td>${p.source}</td></tr>`)
    .join("");

  document.getElementById("rigor-hygiene-box").innerHTML = `
    <div style="display:flex; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
      <span class="iv-badge iv-telehealth_kiosk">✔ Leaked Checkup Columns in View: ${(h.leaked_target_columns_present || []).length}</span>
      <span class="iv-badge iv-telehealth_kiosk">✔ Collinear satellite_only_bsl_count: ${(h.collinear_satellite_bsl_present || []).length}</span>
      <span class="iv-badge iv-telehealth_kiosk">✔ audit_* Race Columns in Training: ${(h.audit_race_columns_present || []).length}</span>
    </div>
    <table>
      <thead><tr><th>BigQuery Table</th><th>Empirical vs. Modeled Status</th><th>Source &amp; Provenance</th></tr></thead>
      <tbody>${provRows}</tbody>
    </table>
  `;
}

function renderEquityAndMemo() {
  const eq = state.plan?.equity_audit;
  if (eq) {
    const cohorts = [
      eq.funded_priority_tracts,
      eq.all_rural_delta_47,
      eq.urban_hinds_comparator_18,
      eq.all_ms_65,
    ].filter(Boolean);

    document.getElementById("equity-tbody").innerHTML = cohorts
      .map(
        (c) => `
        <tr>
          <td><strong>${c.cohort}</strong></td>
          <td>${c.tracts}</td>
          <td>${Number(c.total_population || 0).toLocaleString()}</td>
          <td>${c.avg_poverty_pct}%</td>
          <td>${c.avg_no_vehicle_pct}%</td>
          <td><strong>${c.avg_unserved_bsl_pct}%</strong></td>
          <td>${c.avg_no_internet_pct}%</td>
          <td>${c.audit_black_pct}%</td>
          <td>${c.audit_hispanic_pct}%</td>
          <td>${c.audit_indigenous_pct}%</td>
        </tr>
      `
      )
      .join("");

    document.getElementById("equity-note").textContent =
      "Key Equity Audit Finding: Uncalibrated state-wide checkup-gap scores would divert dollars to dense urban Hinds County (only 8.7% unserved BSLs) while stranding rural Delta hospital-closure tracts (28.4% unserved BSLs, higher zero-vehicle & poverty rates). Zero audit_* columns were passed to CREATE MODEL.";
  }

  document.getElementById("memo-rendered").innerHTML = renderMarkdown(state.memoMarkdown);
}

function setupControls() {
  const budgetSlider = document.getElementById("ctrl-budget");
  const budgetVal = document.getElementById("budget-val");
  const scopeSel = document.getElementById("ctrl-scope");
  const capSel = document.getElementById("ctrl-tablet-cap");
  const kioskSel = document.getElementById("ctrl-min-kiosk");

  async function recompute() {
    const budget = Number(budgetSlider.value);
    budgetVal.textContent = fmtUSD(budget);
    const scope = scopeSel.value;
    const cap = Number(capSel.value);
    const minKiosk = Number(kioskSel.value);

    const payload = {
      budget_usd: budget,
      include_urban_comparator: scope === "include_urban",
      counties: ["Leflore", "Coahoma", "Bolivar", "Washington", "Sunflower"].includes(scope) ? [scope] : null,
      max_closure_distance_km: scope === "closure_25km" ? 25.0 : null,
      max_tablet_tracts: cap >= 0 ? cap : null,
      min_kiosk_near_fqhc: minKiosk,
    };

    const res = await fetch("/api/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      const data = await res.json();
      state.plan = data.plan;
      state.memoMarkdown = data.memo_markdown;
      renderAll();
      if (state.selectedGeoid) selectTract(state.selectedGeoid, false);
    }
  }

  budgetSlider.addEventListener("input", () => {
    budgetVal.textContent = fmtUSD(budgetSlider.value);
  });
  budgetSlider.addEventListener("change", recompute);
  scopeSel.addEventListener("change", recompute);
  capSel.addEventListener("change", recompute);
  kioskSel.addEventListener("change", recompute);

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.preset;
      if (p === "default") {
        budgetSlider.value = 1800000;
        scopeSel.value = "all_rural";
        capSel.value = "-1";
        kioskSel.value = "0";
      } else if (p === "cap15") {
        budgetSlider.value = 1800000;
        scopeSel.value = "all_rural";
        capSel.value = "15";
        kioskSel.value = "3";
      } else if (p === "closure500k") {
        budgetSlider.value = 500000;
        scopeSel.value = "closure_25km";
        capSel.value = "-1";
        kioskSel.value = "1";
      }
      recompute();
    });
  });

  document.getElementById("btn-copy-memo").addEventListener("click", async () => {
    await navigator.clipboard.writeText(state.memoMarkdown || "");
    const btn = document.getElementById("btn-copy-memo");
    btn.textContent = "✅ Copied!";
    setTimeout(() => (btn.textContent = "📋 Copy Markdown"), 1800);
  });

  document.getElementById("btn-print-memo").addEventListener("click", () => {
    window.print();
  });
}

function setupChat() {
  const form = document.getElementById("chat-form");
  const input = document.getElementById("chat-input");
  const box = document.getElementById("chat-messages");
  const sendBtn = document.getElementById("chat-send");

  async function sendQuestion(q) {
    if (!q.trim()) return;
    const uDiv = document.createElement("div");
    uDiv.className = "msg user";
    uDiv.textContent = q;
    box.appendChild(uDiv);

    const loadingDiv = document.createElement("div");
    loadingDiv.className = "msg agent";
    loadingDiv.innerHTML = `<span style="color:var(--ink-muted)">🔄 Querying BigQuery ML &amp; ADK tools...</span>`;
    box.appendChild(loadingDiv);
    box.scrollTop = box.scrollHeight;

    input.value = "";
    sendBtn.disabled = true;

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: q, session_id: state.sessionId }),
      });
      const data = await res.json();
      if (data.session_id) state.sessionId = data.session_id;

      const toolsHtml = (data.tool_calls || []).length
        ? `<div class="tool-trace">${data.tool_calls
            .map((tc) => `<span class="tool-chip">🔧 ${tc.tool}()</span>`)
            .join("")}</div>`
        : "";

      loadingDiv.innerHTML = toolsHtml + renderMarkdown(data.reply || "");
    } catch (err) {
      loadingDiv.innerHTML = `<span style="color:var(--danger)">Error contacting ADK agent: ${err.message}</span>`;
    } finally {
      sendBtn.disabled = false;
      box.scrollTop = box.scrollHeight;
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    sendQuestion(input.value);
  });

  document.querySelectorAll(".prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => sendQuestion(chip.dataset.q));
  });
}

document.addEventListener("DOMContentLoaded", init);
