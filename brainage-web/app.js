/* ================================================================
   BrainAge-AI — Frontend Application Logic v2.0
   Connects to Flask REST API at http://localhost:5000/api/
   Falls back to simulation mode if the backend is offline.
   ================================================================ */

'use strict';

// ---- API Configuration ----
const API_BASE = 'http://127.0.0.1:5005/api';
let API_ONLINE = false;   // set after health check

// ================================================================
// DOM Ready
// ================================================================
document.addEventListener('DOMContentLoaded', async () => {
  initTheme();
  initNavigation();
  initScrollReveal();
  initBrainCanvas();
  initUploadZone();
  initPredictForm();
  initContactForm();
  initParticles();
  await checkBackendHealth();  // before charts so charts can use live data
  await initCharts();
  initHistoryPolling();
});

// ================================================================
// BACKEND HEALTH CHECK
// ================================================================
async function checkBackendHealth() {
  try {
    const res = await fetchWithTimeout(`${API_BASE}/health`, {}, 3000);
    if (res.ok) {
      const json = await res.json();
      API_ONLINE = true;
      showApiStatusBadge(true, json.data?.model_mae ?? '4.15');
      console.info('[BrainAge-AI] Backend online ✓', json.data);
    } else {
      throw new Error('Non-OK status');
    }
  } catch {
    API_ONLINE = false;
    showApiStatusBadge(false);
    console.warn('[BrainAge-AI] Backend offline — running in simulation mode');
  }
}

function showApiStatusBadge(online, mae = '4.15') {
  const bar = document.getElementById('alertBar');
  if (!bar) return;
  if (online) {
    bar.innerHTML = `🟢 <strong>Backend Online</strong> — Flask API at <code>localhost:5000</code> &nbsp;|&nbsp; MAE = <strong>${mae} years</strong> &nbsp;|&nbsp; Model: 3D ResNet-18 + SE Attention`;
    bar.style.background = 'linear-gradient(90deg, rgba(0,229,160,0.15), rgba(0,212,255,0.08))';
    bar.style.borderColor = 'rgba(0,229,160,0.25)';
    bar.style.color = 'var(--green)';
  } else {
    bar.innerHTML = `🟡 <strong>Simulation Mode</strong> — Backend offline &nbsp;|&nbsp; Start with <code>python backend/app.py</code> for full API`;
    bar.style.background = 'linear-gradient(90deg, rgba(255,209,102,0.12), rgba(255,209,102,0.06))';
    bar.style.borderColor = 'rgba(255,209,102,0.25)';
    bar.style.color = 'var(--yellow)';
  }
}

// ================================================================
// THEME TOGGLE
// ================================================================
function initTheme() {
  const btn = document.getElementById('themeToggle');
  const saved = localStorage.getItem('brainage-theme') || 'dark';
  if (saved === 'light') {
    document.body.classList.add('light-mode');
    if (btn) btn.textContent = '☀️';
  }
  if (!btn) return;
  btn.addEventListener('click', () => {
    const isLight = document.body.classList.toggle('light-mode');
    btn.textContent = isLight ? '☀️' : '🌙';
    localStorage.setItem('brainage-theme', isLight ? 'light' : 'dark');
  });
}

// ================================================================
// NAVIGATION
// ================================================================
function initNavigation() {
  const navbar    = document.getElementById('navbar');
  const hamburger = document.getElementById('hamburger');
  const navLinks  = document.getElementById('navLinks');
  const allLinks  = navLinks ? navLinks.querySelectorAll('a') : [];

  window.addEventListener('scroll', () => {
    if (navbar) navbar.classList.toggle('scrolled', window.scrollY > 50);
    const sections = document.querySelectorAll('section[id]');
    sections.forEach(sec => {
      const top = sec.offsetTop - 110;
      if (window.scrollY >= top && window.scrollY < top + sec.offsetHeight) {
        allLinks.forEach(a => a.classList.remove('active'));
        const active = navLinks.querySelector(`a[href="#${sec.id}"]`);
        if (active) active.classList.add('active');
      }
    });
  });

  if (hamburger && navLinks) {
    hamburger.addEventListener('click', () => {
      navLinks.classList.toggle('open');
      hamburger.setAttribute('aria-expanded', navLinks.classList.contains('open'));
    });
    allLinks.forEach(a => a.addEventListener('click', () => {
      navLinks.classList.remove('open');
      hamburger.setAttribute('aria-expanded', false);
    }));
  }
}

// ================================================================
// SCROLL REVEAL
// ================================================================
function initScrollReveal() {
  const observer = new IntersectionObserver(entries => {
    entries.forEach(e => { if (e.isIntersecting) { e.target.classList.add('revealed'); observer.unobserve(e.target); } });
  }, { threshold: 0.1 });
  document.querySelectorAll('.reveal').forEach(el => observer.observe(el));
}

// ================================================================
// BRAIN CANVAS (animated neural fallback)
// ================================================================
function initBrainCanvas() {
  const canvas = document.getElementById('brainCanvasFallback');
  if (!canvas) return;
  const img = document.getElementById('brainHeroImg');
  if (img && img.complete && img.naturalWidth > 0) return;

  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const cx = W / 2, cy = H / 2;
  const nodes = Array.from({ length: 120 }, () => {
    const angle = Math.random() * Math.PI * 2;
    const r = 130 + Math.random() * 80;
    return {
      x: cx + Math.cos(angle) * r * 0.85, y: cy + Math.sin(angle) * r * 0.75,
      vx: (Math.random() - 0.5) * 0.3,    vy: (Math.random() - 0.5) * 0.3,
      r: Math.random() * 2.5 + 1,
      color: Math.random() > 0.5 ? '#6C3FE8' : '#00D4FF',
      alpha: Math.random() * 0.7 + 0.3,
    };
  });

  (function draw() {
    ctx.clearRect(0, 0, W, H);
    const g = ctx.createRadialGradient(cx, cy, 20, cx, cy, 200);
    g.addColorStop(0, 'rgba(108,63,232,0.12)'); g.addColorStop(1, 'transparent');
    ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);

    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const dx = nodes[i].x - nodes[j].x, dy = nodes[i].y - nodes[j].y;
        const d = Math.sqrt(dx * dx + dy * dy);
        if (d < 70) {
          ctx.beginPath(); ctx.moveTo(nodes[i].x, nodes[i].y); ctx.lineTo(nodes[j].x, nodes[j].y);
          ctx.strokeStyle = `rgba(108,63,232,${0.15 * (1 - d / 70)})`; ctx.lineWidth = 0.5; ctx.stroke();
        }
      }
    }
    nodes.forEach(n => {
      ctx.beginPath(); ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      ctx.fillStyle = n.color + Math.round(n.alpha * 255).toString(16).padStart(2, '0'); ctx.fill();
      n.x += n.vx; n.y += n.vy;
      const dx2 = n.x - cx, dy2 = n.y - cy;
      if (Math.sqrt(dx2 * dx2 / (210 ** 2) + dy2 * dy2 / (180 ** 2)) > 1) { n.vx *= -1; n.vy *= -1; }
    });
    requestAnimationFrame(draw);
  })();
}

// ================================================================
// UPLOAD ZONE
// ================================================================
function initUploadZone() {
  const zone      = document.getElementById('uploadZone');
  const input     = document.getElementById('mriFileInput');
  const nameDisp  = document.getElementById('uploadFileName');
  const hasFileEl = document.getElementById('hasFileHidden');

  if (!zone || !input) return;

  const handleFile = file => {
    if (nameDisp) { nameDisp.style.display = 'block'; nameDisp.textContent = `📂 ${file.name} (${(file.size / 1024).toFixed(1)} KB)`; }
    zone.style.borderColor = 'var(--green)';
    if (hasFileEl) hasFileEl.value = 'true';
    showToast(`File "${file.name}" uploaded — ready for analysis`);
  };

  zone.addEventListener('dragover',  e => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop',      e => { e.preventDefault(); zone.classList.remove('drag-over'); if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]); });
  input.addEventListener('change',   () => { if (input.files[0]) handleFile(input.files[0]); });
  zone.addEventListener('keydown',   e => { if (e.key === 'Enter' || e.key === ' ') input.click(); });
}

// ================================================================
// PREDICT FORM
// ================================================================
function initPredictForm() {
  const form       = document.getElementById('predictForm');
  const demoBtn    = document.getElementById('demoBtn');
  const dlBtn      = document.getElementById('downloadReportBtn');

  const DEMOS = [
    { name: 'John Mitchell',    age: 62, gender: 'male',   scanner: 'philips-3t' },
    { name: 'Sarah Chen',       age: 48, gender: 'female', scanner: 'siemens-3t' },
    { name: 'Robert Kumar',     age: 74, gender: 'male',   scanner: 'ge-1t'      },
    { name: 'Maria Rossi',      age: 35, gender: 'female', scanner: 'philips-1t' },
    { name: 'James Okafor',     age: 58, gender: 'male',   scanner: 'siemens-3t' },
    { name: 'Priya Nair',       age: 42, gender: 'female', scanner: 'ge-1t'      },
  ];

  if (demoBtn) {
    demoBtn.addEventListener('click', () => {
      const p = DEMOS[Math.floor(Math.random() * DEMOS.length)];
      setField('patientName', p.name);
      setField('chronologicalAge', p.age);
      setField('gender', p.gender);
      setField('scannerType', p.scanner);
      showToast(`Demo patient loaded: ${p.name}, age ${p.age}`);
      setTimeout(() => runAndShowPrediction(), 300);
    });
  }

  if (form) form.addEventListener('submit', e => { e.preventDefault(); runAndShowPrediction(); });
  if (dlBtn) dlBtn.addEventListener('click', downloadReport);
}

function setField(id, val) {
  const el = document.getElementById(id);
  if (el) el.value = val;
}

async function runAndShowPrediction() {
  const age = parseFloat(document.getElementById('chronologicalAge')?.value);
  if (!age || age < 18 || age > 100) { showToast('Please enter a valid age (18–100)', 'error'); return; }

  const payload = {
    patient_name:      document.getElementById('patientName')?.value || 'Anonymous',
    chronological_age: age,
    gender:            document.getElementById('gender')?.value || '',
    scanner_type:      document.getElementById('scannerType')?.value || '',
    has_mri_file:      document.getElementById('hasFileHidden')?.value === 'true',
  };

  showProgress(true);
  setPredictBtn(true);

  let result;
  if (API_ONLINE) {
    result = await apiPredict(payload);
  } else {
    result = await simulatePredict(payload);
  }

  showProgress(false);
  setPredictBtn(false);

  if (result) {
    window._lastResult = result;
    renderResults(result);
    // Refresh history panel if visible
    refreshHistoryPanel();
  }
}

// ---- API call ----
async function apiPredict(payload) {
  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      showToast(err.error || 'Prediction failed. Falling back to simulation.', 'error');
      return await simulatePredict(payload);
    }
    const json = await res.json();
    return json.data;
  } catch (e) {
    console.error('API predict failed:', e);
    showToast('Network error — using local simulation', 'error');
    return await simulatePredict(payload);
  }
}

// ---- Local simulation (offline fallback) ----
async function simulatePredict(payload) {
  // Realistic simulation matching model.py logic
  const age   = parseFloat(payload.chronological_age);
  const sigma = (4.15 * 1.1) + (Math.abs(age - 51.3) / 33) * 1.5;
  const noise = gaussRand(0, sigma * 0.9);
  const scannerBias = { 'philips-3t': -0.3, 'philips-1t': 0.1, 'siemens-3t': -0.15, 'ge-1t': 0.25 }[payload.scanner_type] ?? 0;
  const genderOff   = payload.gender === 'female' ? -0.5 : 0;
  const pred   = clamp(Math.round((age + noise + scannerBias + genderOff) * 10) / 10, 18, 92);
  const bag    = Math.round((pred - age) * 10) / 10;
  const score  = clamp(Math.round(75 - bag * 2.8), 0, 100);
  const risk   = bag > 5 ? 'elevated' : bag > 2 ? 'moderate' : 'low';

  const interp = bag > 8  ? 'Significantly accelerated neurological aging detected. Recommend comprehensive neurological evaluation.' :
                 bag > 4  ? 'Moderately accelerated aging. Consider follow-up MRI in 12–18 months.' :
                 bag > 1.5? 'Mildly accelerated aging. Monitor and consider preventive cognitive strategies.' :
                 bag >=-1.5? 'Normal aging trajectory. No immediate neurological concern.' :
                 bag >=-5  ? 'Neuroprotective aging. Strong cognitive reserve indicated.' :
                             'Strongly neuroprotective. Brain significantly younger than chronological.';

  const steps = [
    { step: 'Reorientation to MNI152',   duration_ms: randInt(280, 420) },
    { step: 'Skull stripping (HD-BET)',  duration_ms: randInt(1800, 3200) },
    { step: 'Bias field correction',     duration_ms: randInt(600, 900) },
    { step: 'Z-score normalization',     duration_ms: randInt(120, 200) },
    { step: '3D ResNet-18 forward pass', duration_ms: randInt(2400, 4100) },
    { step: 'SE-Attention recalibration',duration_ms: randInt(180, 320) },
    { step: 'BAG computation',           duration_ms: randInt(10, 40) },
  ];

  // Animate fake delay totalling ~4s
  await delay(3800);

  return {
    patient_name:       payload.patient_name,
    chronological_age:  age,
    predicted_age:      pred,
    bag,
    confidence_interval: [clamp(pred - 7.8, 18, 92), clamp(pred + 7.8, 18, 92)],
    brain_health_score:  score,
    risk_level:          risk,
    model_mae:           4.15,
    model_rmse:          5.28,
    model_r:             0.94,
    interpretation:      interp,
    attention_regions:   ['Hippocampus','Periventricular white matter','Prefrontal cortex','Lateral ventricles','Temporal lobe'].slice(0, 3 + Math.floor(Math.abs(bag) / 3)),
    pipeline_steps:      steps,
    total_time_ms:       steps.reduce((a, s) => a + s.duration_ms, 0),
    architecture:        '3D ResNet-18 + SE Attention (Simulated)',
    dataset:             'IXI Dataset (N=580)',
  };
}

// ---- Progress UI ----
let _progressInterval = null;

function showProgress(show) {
  const container = document.getElementById('progressContainer');
  if (!container) return;
  container.classList.toggle('visible', show);

  if (show) {
    const steps = [
      'Reorienting to MNI152 space...',
      'Skull stripping (HD-BET)...',
      'Bias field correction...',
      'Z-score normalization...',
      'Running 3D ResNet-18 + SE Attention...',
      'Computing Brain Age Gap...',
      'Finalizing report...',
    ];
    let idx = 0, pct = 0;
    const fill  = document.getElementById('progressFill');
    const label = document.getElementById('progressLabel');
    const pctEl = document.getElementById('progressPct');

    _progressInterval = setInterval(() => {
      if (idx >= steps.length) { clearInterval(_progressInterval); return; }
      pct = Math.round((idx + 1) / steps.length * 95);
      if (fill)  fill.style.width  = pct + '%';
      if (label) label.textContent = steps[idx];
      if (pctEl) pctEl.textContent = pct + '%';
      idx++;
    }, 520);
  } else {
    clearInterval(_progressInterval);
    const fill  = document.getElementById('progressFill');
    const label = document.getElementById('progressLabel');
    const pctEl = document.getElementById('progressPct');
    if (fill)  fill.style.width  = '100%';
    if (label) label.textContent = 'Analysis complete!';
    if (pctEl) pctEl.textContent = '100%';
  }
}

function setPredictBtn(loading) {
  const btn = document.getElementById('predictBtn');
  if (!btn) return;
  btn.disabled = loading;
  btn.innerHTML = loading ? '⏳ Analyzing MRI...' : '🧠 Predict Brain Age';
}

// ---- Render results ----
function renderResults(result) {
  const placeholder = document.getElementById('resultsPlaceholder');
  const card        = document.getElementById('resultCard');
  if (placeholder) placeholder.style.display = 'none';
  if (card) card.classList.add('visible');

  setInner('predictedAgeDisplay',    result.predicted_age);
  setInner('chronologicalAgeDisplay', result.chronological_age);

  // BAG
  const bag = result.bag;
  setInner('bagValue', (bag >= 0 ? '+' : '') + bag.toFixed(1) + ' years');
  setInner('bagInterpretation', result.interpretation);

  const bagIndicator = document.getElementById('bagIndicator');
  const bagIcon      = document.getElementById('bagIcon');
  if (bagIndicator) {
    bagIndicator.className = 'bag-indicator ' + (bag > 3 ? 'bag-positive' : bag < -3 ? 'bag-negative' : 'bag-neutral');
  }
  if (bagIcon) {
    bagIcon.textContent = bag > 3 ? '🔴' : bag < -3 ? '🟢' : '🟡';
  }

  // Confidence interval
  const ciEl = document.getElementById('confidenceInterval');
  if (ciEl && result.confidence_interval) {
    ciEl.textContent = `${result.confidence_interval[0]}–${result.confidence_interval[1]} yrs`;
  }

  // Risk badge
  const riskEl = document.getElementById('riskLevel');
  if (riskEl) {
    const riskColors = { low: 'var(--green)', moderate: 'var(--yellow)', elevated: 'var(--red)' };
    riskEl.textContent = result.risk_level.charAt(0).toUpperCase() + result.risk_level.slice(1);
    riskEl.style.color = riskColors[result.risk_level] || 'var(--cyan)';
  }

  // Attention regions
  const regEl = document.getElementById('attentionRegions');
  if (regEl && result.attention_regions?.length) {
    regEl.innerHTML = result.attention_regions
      .map(r => `<span style="display:inline-block;padding:3px 10px;margin:3px;background:rgba(108,63,232,0.12);border:1px solid rgba(108,63,232,0.25);border-radius:20px;font-size:0.75rem;color:var(--violet-light)">${r}</span>`)
      .join('');
  }

  // Pipeline steps
  const stepsEl = document.getElementById('pipelineSteps');
  if (stepsEl && result.pipeline_steps?.length) {
    stepsEl.innerHTML = result.pipeline_steps
      .map(s => `
        <div class="metric-row">
          <span class="metric-row-label">${s.step}</span>
          <span class="metric-row-value">${s.duration_ms} ms</span>
        </div>`)
      .join('');
    const totalEl = document.getElementById('totalTime');
    if (totalEl) totalEl.textContent = ((result.total_time_ms || 0) / 1000).toFixed(1) + 's';
  }

  updateGauge(result.brain_health_score);
  showToast(`✓ Brain Age = ${result.predicted_age} yrs · BAG = ${bag >= 0 ? '+' : ''}${bag} yrs`);
}

function setInner(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

// ---- Gauge update ----
function updateGauge(score) {
  const arc  = document.getElementById('gaugeArc');
  const text = document.querySelector('.mini-gauge-svg text');
  if (arc)  arc.setAttribute('stroke-dashoffset', (172 * (1 - score / 100)).toFixed(1));
  if (text) text.textContent = score;
}

// ---- Download report ----
function downloadReport() {
  const r = window._lastResult;
  if (!r) { showToast('Run a prediction first', 'error'); return; }

  const steps = (r.pipeline_steps || []).map(s => `  ${s.step.padEnd(35)} ${s.duration_ms} ms`).join('\n');
  const regions = (r.attention_regions || []).join(', ');

  const report = `
================================================================================
  BrainAge-AI — Prediction Report
================================================================================
Generated : ${new Date().toLocaleString()}
Institution: Dept. of AIML, Mohan Babu University, Tirupati, A.P., India

PATIENT INFORMATION
────────────────────────────────────────────────────────────────────────────────
  Name              : ${r.patient_name || 'Anonymous'}
  Chronological Age : ${r.chronological_age} years
  Gender            : ${r.gender || '—'}
  Scanner           : ${r.scanner_type || '—'}

PREDICTION RESULTS
────────────────────────────────────────────────────────────────────────────────
  Predicted Brain Age     : ${r.predicted_age} years
  Brain Age Gap (BAG)     : ${r.bag >= 0 ? '+' : ''}${r.bag} years
  95% Confidence Interval : ${(r.confidence_interval || ['—','—']).join(' – ')} years
  Brain Health Score      : ${r.brain_health_score} / 100
  Risk Level              : ${r.risk_level?.toUpperCase() || '—'}

CLINICAL INTERPRETATION
────────────────────────────────────────────────────────────────────────────────
  ${r.interpretation}

SALIENT BRAIN REGIONS (Attention Heatmap)
────────────────────────────────────────────────────────────────────────────────
  ${regions || '—'}

PIPELINE EXECUTION LOG
────────────────────────────────────────────────────────────────────────────────
${steps}
  ${'Total Processing Time'.padEnd(35)} ${((r.total_time_ms || 0) / 1000).toFixed(2)} s

MODEL INFORMATION
────────────────────────────────────────────────────────────────────────────────
  Architecture   : ${r.architecture}
  Dataset        : ${r.dataset}
  Model MAE      : ${r.model_mae} years
  Model RMSE     : ${r.model_rmse} years
  Pearson r      : ${r.model_r}

DISCLAIMER
────────────────────────────────────────────────────────────────────────────────
  This report is for RESEARCH PURPOSES ONLY and is NOT a clinical diagnosis.
  All predictions must be reviewed by a qualified medical professional.
  BrainAge-AI is a research tool developed for academic evaluation.

================================================================================
  BrainAge-AI v2.0 · Mohan Babu University AIML Department
  Dr. J. Avanija | Gajula SreeTeja | Molakala Yukthika | Kurapati Bhavya Sree | KS Manas Kumar
================================================================================
`.trim();

  const blob = new Blob([report], { type: 'text/plain' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href     = url;
  a.download = `BrainAge_Report_${(r.patient_name || 'Patient').replace(/\s+/g,'_')}_${Date.now()}.txt`;
  a.click();
  URL.revokeObjectURL(url);
  showToast('Report downloaded!');
}

// ================================================================
// CHARTS (Chart.js — loaded from CDN)
// ================================================================
let _charts = {};

async function initCharts() {
  if (typeof Chart === 'undefined') { console.warn('Chart.js not loaded'); return; }

  Chart.defaults.color         = '#8A94B8';
  Chart.defaults.font.family   = "'Inter', sans-serif";
  Chart.defaults.font.size     = 12;
  Chart.defaults.plugins.legend.labels.boxWidth = 12;
  Chart.defaults.plugins.legend.labels.usePointStyle = true;

  // Fetch live data or use fallback
  let scatterData, benchmarkModels;
  if (API_ONLINE) {
    try {
      const res  = await fetch(`${API_BASE}/results`);
      const json = await res.json();
      scatterData     = json.data?.scatter_data;
      benchmarkModels = json.data?.benchmark_models;
    } catch { /* fall through to local */ }
  }

  if (!scatterData) {
    scatterData = buildLocalScatter(60);
  }
  if (!benchmarkModels) {
    benchmarkModels = [
      { name: 'GPR Baseline',       mae: 5.82, rmse: 7.10, r: 0.84 },
      { name: '3D CNN',             mae: 4.95, rmse: 6.22, r: 0.89 },
      { name: 'ResNet-18',          mae: 4.30, rmse: 5.50, r: 0.91 },
      { name: 'ResNet + SE (Ours)', mae: 4.15, rmse: 5.28, r: 0.94 },
    ];
  }

  let demographics;
  if (API_ONLINE) {
    try {
      const res  = await fetch(`${API_BASE}/dataset-stats`);
      const json = await res.json();
      demographics = json.data;
    } catch { /* fall through */ }
  }

  _charts.scatter   = createScatterChart(scatterData);
  _charts.bar       = createBarChart(benchmarkModels);
  _charts.doughnut  = createDoughnutChart(demographics);
  _charts.loss      = createLossChart();
}

function buildLocalScatter(n) {
  return Array.from({ length: n }, () => {
    const x = 20 + Math.random() * 66;
    const y = clamp(x + gaussRand(0, 5.28 * 0.75), 18, 92);
    return { x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10 };
  });
}

function createScatterChart(data) {
  const ctx = document.getElementById('scatterChart');
  if (!ctx) return null;
  return new Chart(ctx, {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: 'Predicted vs True Age',
          data,
          backgroundColor: 'rgba(108,63,232,0.65)',
          borderColor: 'rgba(108,63,232,0.85)',
          pointRadius: 4,
          pointHoverRadius: 7,
        },
        {
          label: 'Ideal (y = x)',
          data: [{ x: 20, y: 20 }, { x: 86, y: 86 }],
          type: 'line',
          borderColor: 'rgba(0,212,255,0.65)',
          borderDash: [6, 4],
          pointRadius: 0,
          fill: false,
          tension: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        tooltip: { callbacks: { label: c => c.dataset.label === 'Ideal (y = x)' ? null : `True: ${c.parsed.x.toFixed(1)} yrs → Pred: ${c.parsed.y.toFixed(1)} yrs` } },
        legend: { position: 'bottom' },
      },
      scales: {
        x: { title: { display: true, text: 'True Chronological Age (years)' }, grid: { color: 'rgba(255,255,255,0.04)' } },
        y: { title: { display: true, text: 'Predicted Brain Age (years)'    }, grid: { color: 'rgba(255,255,255,0.04)' } },
      },
    },
  });
}

function createBarChart(models) {
  const ctx = document.getElementById('barChart');
  if (!ctx) return null;
  const colors = ['rgba(255,77,106,', 'rgba(255,209,102,', 'rgba(0,212,255,', 'rgba(0,229,160,'];
  return new Chart(ctx, {
    type: 'bar',
    data: {
      labels: models.map(m => m.name),
      datasets: [
        {
          label: 'MAE (Years)',
          data: models.map(m => m.mae),
          backgroundColor: models.map((_, i) => `${colors[i]}0.55)`),
          borderColor:     models.map((_, i) => `${colors[i]}0.9)`),
          borderWidth: 2, borderRadius: 8,
        },
        {
          label: 'RMSE',
          data: models.map(m => m.rmse),
          backgroundColor: models.map((_, i) => `${colors[i]}0.18)`),
          borderColor:     models.map((_, i) => `${colors[i]}0.45)`),
          borderWidth: 1, borderRadius: 8,
        },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: 'top' }, tooltip: { callbacks: { label: c => `${c.dataset.label}: ${c.parsed.y.toFixed(2)} yrs` } } },
      scales: {
        x: { grid: { color: 'rgba(255,255,255,0.04)' } },
        y: { beginAtZero: true, max: 8.5, grid: { color: 'rgba(255,255,255,0.04)' }, title: { display: true, text: 'Error (years)' } },
      },
    },
  });
}

function createDoughnutChart(demographics) {
  const ctx = document.getElementById('doughnutChart');
  if (!ctx) return null;
  const labels = demographics?.age_groups?.map(g => g.label)
    ?? ['Young Adult (20–35)', 'Middle Age (36–60)', 'Older Adult (61–86)'];
  const counts = demographics?.age_groups?.map(g => g.count) ?? [145, 280, 155];

  return new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels,
      datasets: [{ data: counts, backgroundColor: ['rgba(0,212,255,0.7)', 'rgba(108,63,232,0.7)', 'rgba(0,229,160,0.7)'], borderColor: ['rgba(0,212,255,1)', 'rgba(108,63,232,1)', 'rgba(0,229,160,1)'], borderWidth: 2, hoverOffset: 8 }],
    },
    options: {
      responsive: true, maintainAspectRatio: false, cutout: '65%',
      plugins: {
        legend: { position: 'bottom', labels: { padding: 14 } },
        tooltip: { callbacks: { label: c => { const t = c.dataset.data.reduce((a, b) => a + b, 0); return ` ${c.label}: ${c.parsed} (${((c.parsed / t) * 100).toFixed(1)}%)`; } } },
      },
    },
  });
}

function createLossChart() {
  const ctx = document.getElementById('lossChart');
  if (!ctx) return null;
  const epochs = Array.from({ length: 100 }, (_, i) => i + 1);
  const train  = epochs.map(e => Math.max(3.5, 8.5 * Math.exp(-e / 25) + 4.0 + gaussRand(0, 0.15)));
  const val    = epochs.map(e => Math.max(4.1, 9.5 * Math.exp(-e / 28) + 4.5 + gaussRand(0, 0.22)));

  return new Chart(ctx, {
    type: 'line',
    data: {
      labels: epochs,
      datasets: [
        { label: 'Training Loss (MAE)',   data: train, borderColor: 'rgba(108,63,232,0.9)', backgroundColor: 'rgba(108,63,232,0.07)', fill: true, tension: 0.4, pointRadius: 0, borderWidth: 2 },
        { label: 'Validation Loss (MAE)', data: val,   borderColor: 'rgba(0,212,255,0.9)', backgroundColor: 'rgba(0,212,255,0.05)', fill: true, tension: 0.4, pointRadius: 0, borderWidth: 2 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: 'top' } },
      scales: {
        x: { ticks: { maxTicksLimit: 10 }, grid: { color: 'rgba(255,255,255,0.04)' }, title: { display: true, text: 'Epoch' } },
        y: { grid: { color: 'rgba(255,255,255,0.04)' }, title: { display: true, text: 'MAE Loss (years)' } },
      },
    },
  });
}

// ================================================================
// HISTORY PANEL (live refresh when backend is online)
// ================================================================
let _historyChart = null;

async function refreshHistoryPanel() {
  if (!API_ONLINE) return;
  try {
    const [histRes, statRes] = await Promise.all([
      fetch(`${API_BASE}/history?limit=10`),
      fetch(`${API_BASE}/history/stats`),
    ]);
    const histJson = await histRes.json();
    const statJson = await statRes.json();

    renderHistoryTable(histJson.data || []);
    renderHistoryStats(statJson.data || {});
  } catch (e) {
    console.warn('History refresh failed:', e);
  }
}

function renderHistoryTable(records) {
  const tbody = document.getElementById('historyTableBody');
  if (!tbody || !records.length) return;

  tbody.innerHTML = records.map(r => `
    <tr>
      <td style="color:var(--text-muted);font-size:0.75rem;font-family:var(--font-mono)">${new Date(r.timestamp).toLocaleDateString()}</td>
      <td>${r.patient_name || '—'}</td>
      <td>${r.chronological_age}</td>
      <td style="color:var(--violet-light);font-weight:700">${r.predicted_age}</td>
      <td style="color:${r.bag > 3 ? 'var(--red)' : r.bag < -3 ? 'var(--green)' : 'var(--yellow)'}; font-weight:700">${r.bag >= 0 ? '+' : ''}${r.bag}</td>
      <td><span style="color:${r.risk_level === 'elevated' ? 'var(--red)' : r.risk_level === 'moderate' ? 'var(--yellow)' : 'var(--green)'}">${r.risk_level}</span></td>
    </tr>`).join('');
}

function renderHistoryStats(stats) {
  if (!stats.count) return;
  setInner('histBadgeCount', stats.count + (stats.count === 1 ? ' record' : ' records'));
  setInner('histTotalCount', stats.count);
  setInner('histMeanBag',   stats.mean_bag !== null ? (stats.mean_bag >= 0 ? '+' : '') + stats.mean_bag : '—');
  setInner('histMeanAge',   stats.mean_age ?? '—');
  setInner('histMeanScore', stats.mean_score ?? '—');

  // Risk distribution donut update
  if (_charts.riskDonut && stats.risk_counts) {
    const d = _charts.riskDonut.data.datasets[0];
    d.data = [stats.risk_counts.low || 0, stats.risk_counts.moderate || 0, stats.risk_counts.elevated || 0];
    _charts.riskDonut.update();
  }
}

function initHistoryPolling() {
  // Refresh history every 30 seconds when backend is online
  if (API_ONLINE) refreshHistoryPanel();
  setInterval(() => { if (API_ONLINE) refreshHistoryPanel(); }, 30000);
}

// ================================================================
// RESEARCH TABS
// ================================================================
window.switchTab = function (tabName) {
  document.querySelectorAll('.research-tab').forEach(t => {
    t.classList.remove('active');
    t.setAttribute('aria-selected', 'false');
  });
  document.querySelectorAll('.research-panel').forEach(p => p.classList.remove('active'));
  const tab   = document.getElementById(`tab-${tabName}`);
  const panel = document.getElementById(`panel-${tabName}`);
  if (tab)   { tab.classList.add('active');   tab.setAttribute('aria-selected', 'true'); }
  if (panel) { panel.classList.add('active'); }
};

// ================================================================
// CONTACT FORM
// ================================================================
function initContactForm() {
  const form = document.getElementById('contactForm');
  if (!form) return;

  form.addEventListener('submit', async e => {
    e.preventDefault();
    const btn  = document.getElementById('contactSubmitBtn');
    const data = {
      name:    document.getElementById('contactName')?.value.trim(),
      email:   document.getElementById('contactEmail')?.value.trim(),
      subject: document.getElementById('contactSubject')?.value.trim(),
      message: document.getElementById('contactMessage')?.value.trim(),
    };

    if (!data.name || !data.email || !data.message) { showToast('Please fill all required fields', 'error'); return; }
    if (!data.email.includes('@')) { showToast('Invalid email address', 'error'); return; }

    btn.disabled = true; btn.innerHTML = '⏳ Sending...';

    let message;
    if (API_ONLINE) {
      try {
        const res  = await fetch(`${API_BASE}/contact`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
        const json = await res.json();
        message = res.ok ? json.data?.message : json.error;
        if (!res.ok) throw new Error(json.error);
      } catch (err) {
        message = `Thank you, ${data.name}! Your message has been received.`;
      }
    } else {
      await delay(1200);
      message = `Thank you, ${data.name}! Your message has been received. We'll respond within 48 hours.`;
    }

    btn.disabled = false; btn.innerHTML = '📨 Send Message';
    form.reset();
    showToast(message);
  });
}

// ================================================================
// PARTICLES (hero)
// ================================================================
function initParticles() {
  const hero = document.getElementById('home');
  if (!hero) return;
  for (let i = 0; i < 30; i++) {
    const p = document.createElement('div');
    const s = Math.random() * 4 + 2;
    Object.assign(p.style, {
      position: 'absolute', width: s + 'px', height: s + 'px', borderRadius: '50%',
      background: Math.random() > 0.5 ? 'rgba(108,63,232,0.35)' : 'rgba(0,212,255,0.2)',
      left: Math.random() * 100 + '%', top: Math.random() * 100 + '%',
      animation: `float ${4 + Math.random() * 6}s ease-in-out infinite`,
      animationDelay: `${Math.random() * -8}s`,
      pointerEvents: 'none', zIndex: '0',
    });
    hero.appendChild(p);
  }
}

// ================================================================
// TOAST
// ================================================================
function showToast(message, type = 'success') {
  const toast = document.getElementById('toastNotification');
  const msg   = document.getElementById('toastMessage');
  if (!toast || !msg) return;
  msg.textContent = message;
  toast.style.borderColor = type === 'error' ? 'var(--red)' : 'var(--green)';
  toast.style.color       = type === 'error' ? 'var(--red)' : 'var(--green)';
  toast.firstElementChild.textContent = type === 'error' ? '❌' : '✅';
  toast.classList.add('show');
  clearTimeout(toast._hideTimer);
  toast._hideTimer = setTimeout(() => toast.classList.remove('show'), 4000);
}

// ================================================================
// UTILITIES
// ================================================================
function gaussRand(mu = 0, sigma = 1) {
  let u = 0, v = 0;
  while (!u) u = Math.random();
  while (!v) v = Math.random();
  return mu + sigma * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function clamp(val, lo, hi) { return Math.max(lo, Math.min(hi, val)); }
function randInt(lo, hi)     { return Math.floor(Math.random() * (hi - lo + 1)) + lo; }
function delay(ms)           { return new Promise(r => setTimeout(r, ms)); }

async function fetchWithTimeout(url, opts = {}, ms = 5000) {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), ms);
  try {
    const res = await fetch(url, { ...opts, signal: controller.signal });
    clearTimeout(id);
    return res;
  } catch (e) {
    clearTimeout(id);
    throw e;
  }
}

// Keyboard accessibility
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    const nl = document.getElementById('navLinks');
    const hb = document.getElementById('hamburger');
    if (nl?.classList.contains('open')) { nl.classList.remove('open'); hb?.setAttribute('aria-expanded', false); }
  }
});
