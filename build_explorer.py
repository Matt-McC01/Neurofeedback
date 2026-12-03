"""
Builds a self-contained interactive HTML explorer (`virtual_space_explorer.html`)
combining the 2D Rest-vs-MI Virtual Cluster Space with the continuous graded
Target & Crosshair neurofeedback interface, supporting:
  1. Bilateral Left-Hand / Right-Hand / Pooled MI vs. Rest (`stroke_bci`, 28 ch)
  2. Healthy 2D Motor Imagery vs. Rest (`mind`, 49 ch)
  3. Live Target Difficulty slider (resizes target zone & TTZ %) and Drift Gain slider.
"""

import os
import json

BASE_DIR = os.path.dirname(__file__)
RES_DIR = os.path.join(BASE_DIR, "results")

with open(os.path.join(RES_DIR, "explorer_trajectories.json"), "r", encoding="utf-8") as f:
    MIND_DATA = json.load(f)

with open(os.path.join(RES_DIR, "lr_trajectories.json"), "r", encoding="utf-8") as f:
    LR_DATA = json.load(f)

# Normalize both cohorts into one unified structure:
#   entry = { subject_id, cohort, recording_id, has_lr, t_sec, phase, modes: { left|right|pooled: { method: {...} } } }
UNIFIED = {}
for k, v in LR_DATA.items():
    UNIFIED[k] = v
for k, v in MIND_DATA.items():
    UNIFIED[k] = {
        "subject_id": v["subject_id"],
        "cohort": "mind",
        "recording_id": v["recording_id"],
        "has_lr": False,
        "t_sec": v["t_sec"],
        "phase": v["phase"],  # 0=Rest, 1=MI, -1=Transition
        "modes": {"pooled": v["methods"]},
    }

UNIFIED_JSON = json.dumps(UNIFIED)

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>fNIRS MI-vs-Rest Virtual Space &amp; Crosshair Neurofeedback Explorer</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --rest: #60a5fa;
    --mi: #34d399;
    --other: #a78bfa;
    --warn: #f59e0b;
    --accent: #38bdf8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    padding: 16px 20px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
  }
  header h1 { font-size: 1.18rem; font-weight: 700; letter-spacing: 0.01em; }
  header p { font-size: 0.82rem; color: var(--muted); margin-top: 2px; }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 14px;
  }
  .ctrl-group { display: flex; align-items: center; gap: 6px; font-size: 0.82rem; color: var(--muted); }
  select, button, input[type="range"] {
    background: #1e293b;
    color: var(--text);
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 0.82rem;
    cursor: pointer;
  }
  select:disabled { opacity: 0.5; cursor: not-allowed; }
  button.primary { background: #0284c7; border-color: #38bdf8; font-weight: 600; }
  button.primary:hover { background: #0369a1; }
  .grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    margin-bottom: 14px;
  }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
  }
  .card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
  }
  .card-title { font-size: 0.92rem; font-weight: 600; }
  .badge {
    font-size: 0.75rem;
    padding: 3px 8px;
    border-radius: 999px;
    font-weight: 600;
    background: #1e293b;
    border: 1px solid #334155;
  }
  .badge.mi { color: var(--mi); border-color: #065f46; background: rgba(52,211,153,0.12); }
  .badge.rest { color: var(--rest); border-color: #1e40af; background: rgba(96,165,250,0.12); }
  .badge.other { color: var(--other); border-color: #5b21b6; background: rgba(167,139,250,0.14); }
  .badge.trans { color: var(--warn); border-color: #92400e; background: rgba(245,158,11,0.12); }
  canvas { width: 100%; display: block; border-radius: 8px; background: #0f172a; }
  .metrics {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-top: 10px;
  }
  .metric-box {
    background: #0f172a;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    text-align: center;
  }
  .metric-box .lbl { font-size: 0.72rem; color: var(--muted); }
  .metric-box .val { font-size: 1.05rem; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .timeline-wrap { margin-top: 6px; }
  .scrubber-row { display: flex; align-items: center; gap: 10px; margin-top: 8px; font-size: 0.8rem; color: var(--muted); }
  .scrubber-row input[type="range"] { flex: 1; padding: 0; }
</style>
</head>
<body>
<header>
  <div>
    <h1>fNIRS Motor Imagery vs. Rest — Virtual Cluster Space &amp; Crosshair Neurofeedback</h1>
    <p>Real held-out fNIRS recordings from Hugging Face <code>sposso22/fnirs-datasets</code> (<code>stroke_bci</code> Left/Right MI &amp; <code>mind</code> Healthy MI)</p>
  </div>
  <div id="phaseBadge" class="badge rest">Phase: REST</div>
</header>

<div class="controls">
  <div class="ctrl-group">
    <label for="subjSel">Participant:</label>
    <select id="subjSel">
      <optgroup label="Bilateral Left/Right MI (stroke_bci)">
        <option value="Subject12" selected>Subject12 (Left 0.97 / Right 0.93)</option>
        <option value="Subject14">Subject14 (Left 0.95 / Right 0.87)</option>
        <option value="Subject13">Subject13 (Right 0.85 / Left 0.79)</option>
        <option value="Subject11">Subject11 (Right 0.73 / Left 0.63)</option>
      </optgroup>
      <optgroup label="Healthy 2D MI (mind)">
        <option value="sub-01">sub-01 (Distinct, AUC 0.94)</option>
        <option value="sub-06">sub-06 (Moderate, AUC 0.78)</option>
        <option value="sub-09">sub-09 (Overlapping, AUC 0.71)</option>
        <option value="sub-04">sub-04 (Low-Sep, AUC 0.43)</option>
      </optgroup>
    </select>
  </div>
  <div class="ctrl-group">
    <label for="handSel">Target Side:</label>
    <select id="handSel">
      <option value="left" selected>Left Hand MI vs. Rest</option>
      <option value="right">Right Hand MI vs. Rest</option>
      <option value="pooled">Pooled (Both Hands) vs. Rest</option>
    </select>
  </div>
  <div class="ctrl-group">
    <label for="methSel">Virtual Space Method:</label>
    <select id="methSel">
      <option value="3_Shrinkage_LDA" selected>Shrinkage LDA</option>
      <option value="2_Centroid_Mahalanobis">Centroid Distance Ratio (Mahalanobis)</option>
      <option value="4b_1DCNN_2DSpace">1D-CNN 2D Bottleneck (mind only)</option>
      <option value="4a_RBF_SVM">RBF-SVM (mind only)</option>
      <option value="1_Canonical_ROI">Canonical ROI (mind only)</option>
    </select>
  </div>
  <div class="ctrl-group">
    <label for="sceneSel">Feedback UI:</label>
    <select id="sceneSel">
      <option value="crosshair">Crosshair &amp; Target</option>
      <option value="fire" selected>Hosepipe: Put Out Fire</option>
      <option value="plant">Hosepipe: Water Plant</option>
    </select>
  </div>
  <button id="playBtn" class="primary">Pause</button>
  <button id="resetBtn">Reset</button>
  <div class="ctrl-group">
    <label for="speedSel">Speed:</label>
    <select id="speedSel">
      <option value="1">1×</option>
      <option value="2" selected>2×</option>
      <option value="4">4×</option>
    </select>
  </div>
  <div class="ctrl-group">
    <label for="gainSlider">Drift Gain: <span id="gainVal">0.14</span></label>
    <input id="gainSlider" type="range" min="0.04" max="0.30" step="0.02" value="0.14" style="width:85px" />
  </div>
  <div class="ctrl-group">
    <label for="sigSlider">Sigmoid Steepness k: <span id="sigVal">2.2</span></label>
    <input id="sigSlider" type="range" min="0.6" max="5.0" step="0.2" value="2.2" style="width:85px" />
  </div>
  <div class="ctrl-group">
    <label for="diffSlider">Target Difficulty: <span id="diffVal">Medium (r=0.35)</span></label>
    <input id="diffSlider" type="range" min="1" max="10" step="1" value="5" style="width:100px" />
  </div>
</div>

<div class="grid" style="grid-template-columns: 1fr 1fr 1fr;">
  <div class="card">
    <div class="card-header">
      <span id="spaceTitle" class="card-title">1. 2D Virtual Cluster Space</span>
      <span id="aucBadge" class="badge">Held-out AUC: —</span>
    </div>
    <canvas id="spaceCanvas" width="440" height="360"></canvas>
  </div>
  <div class="card">
    <div class="card-header">
      <span class="card-title">2. 1D Sigmoid Probability Curve P(MI | x)</span>
      <span id="probBadge" class="badge">P(MI): 50%</span>
    </div>
    <canvas id="sigmoidCanvas" width="440" height="360"></canvas>
  </div>
  <div class="card">
    <div class="card-header">
      <span id="feedbackTitle" class="card-title">3. Hosepipe Neurofeedback — Put Out the Fire</span>
      <span id="driftDirBadge" class="badge">Power: —</span>
    </div>
    <canvas id="targetCanvas" width="440" height="360"></canvas>
  </div>
</div>

<div class="card">
  <div class="card-header">
    <span id="timelineTitle" class="card-title">3. Real-Time Held-Out Session Timeline (Blue = Rest, Green = Target Hand MI, Purple = Non-Target Hand MI)</span>
    <span id="timeLabel" class="badge">t = 0.0 s</span>
  </div>
  <div class="timeline-wrap">
    <canvas id="timelineCanvas" width="1140" height="145"></canvas>
    <div class="scrubber-row">
      <span>0 s</span>
      <input id="scrubber" type="range" min="0" max="239" value="0" />
      <span id="maxTimeLbl">240 s</span>
    </div>
  </div>
  <div class="metrics">
    <div class="metric-box"><div class="lbl">Target MI vs. Rest Score s(t)</div><div id="mScore" class="val">0.00</div></div>
    <div class="metric-box"><div class="lbl">Crosshair Target Proximity</div><div id="mProx" class="val">50%</div></div>
    <div class="metric-box"><div class="lbl">Dist to MI / Dist to Rest</div><div id="mRatio" class="val">1.00</div></div>
    <div class="metric-box"><div class="lbl">Time in Target Zone (<span id="ttzThreshLbl">&lt;35%</span>)</div><div id="mTtz" class="val">0%</div></div>
  </div>
</div>

<script>
const TRAJ_DATA = __UNIFIED_JSON__;

const subjSel = document.getElementById("subjSel");
const handSel = document.getElementById("handSel");
const methSel = document.getElementById("methSel");
const sceneSel = document.getElementById("sceneSel");
const playBtn = document.getElementById("playBtn");
const resetBtn = document.getElementById("resetBtn");
const speedSel = document.getElementById("speedSel");
const gainSlider = document.getElementById("gainSlider");
const gainVal = document.getElementById("gainVal");
const sigSlider = document.getElementById("sigSlider");
const sigVal = document.getElementById("sigVal");
const diffSlider = document.getElementById("diffSlider");
const diffVal = document.getElementById("diffVal");
const ttzThreshLbl = document.getElementById("ttzThreshLbl");
const scrubber = document.getElementById("scrubber");

const spaceCtx = document.getElementById("spaceCanvas").getContext("2d");
const sigCtx = document.getElementById("sigmoidCanvas").getContext("2d");
const targetCtx = document.getElementById("targetCanvas").getContext("2d");
const timeCtx = document.getElementById("timelineCanvas").getContext("2d");

let playing = true;
let idx = 0;
let lastFrame = 0;
let animTick = 0;
let rHistory = [];
let angleHistory = [];
let probHistory = [];
let powerHistory = [];   // Smooth hose pressure in [0, 1]
let fireHistory = [];    // Fire intensity in [0, 1] (starts at 0.85, drops toward 0 when hit!)
let plantHistory = [];   // Plant growth in [0, 1] (starts at 0.15, grows toward 1 when watered!)

function sigmoidProb(x, x0, k) {
  return 1.0 / (1.0 + Math.exp(-k * (x - x0)));
}

function getTargetRadius() {
  const d = parseInt(diffSlider.value, 10);
  return Math.round((0.60 - 0.05 * d) * 100) / 100;
}

function updateDifficultyLabel() {
  const d = parseInt(diffSlider.value, 10);
  const r = getTargetRadius();
  const tag = d <= 3 ? "Easy" : (d <= 6 ? "Medium" : (d <= 8 ? "Hard" : "Expert"));
  diffVal.textContent = `${tag} (r=${r.toFixed(2)})`;
  ttzThreshLbl.textContent = `<${Math.round(r * 100)}%`;
}

function syncControlsForSubject() {
  const s = TRAJ_DATA[subjSel.value];
  if (!s.has_lr) {
    handSel.value = "pooled";
    handSel.disabled = true;
  } else {
    handSel.disabled = false;
  }
  const modeKey = s.has_lr ? handSel.value : "pooled";
  const availMethods = Object.keys(s.modes[modeKey]);
  for (const opt of methSel.options) {
    opt.disabled = !availMethods.includes(opt.value);
  }
  if (!availMethods.includes(methSel.value)) {
    methSel.value = availMethods[0];
  }
}

function getCur() {
  const s = TRAJ_DATA[subjSel.value];
  const modeKey = s.has_lr ? handSel.value : "pooled";
  const m = s.modes[modeKey][methSel.value];
  return { s, m, modeKey };
}

function getModeLabel(modeKey, hasLr) {
  if (!hasLr) return "Motor Imagery";
  if (modeKey === "left") return "Left Hand MI";
  if (modeKey === "right") return "Right Hand MI";
  return "Pooled (L+R) MI";
}

function classifyPhase(ph, modeKey, hasLr) {
  // Returns: 'rest', 'target_mi', 'other_mi', or 'trans'
  if (ph === 0) return "rest";
  if (ph === -1) return "trans";
  if (!hasLr) return ph === 1 ? "target_mi" : "trans";
  if (modeKey === "pooled") return (ph === 1 || ph === 2) ? "target_mi" : "trans";
  if (modeKey === "left") return ph === 1 ? "target_mi" : (ph === 2 ? "other_mi" : "trans");
  if (modeKey === "right") return ph === 2 ? "target_mi" : (ph === 1 ? "other_mi" : "trans");
  return "trans";
}

function recomputeDrift() {
  syncControlsForSubject();
  const { s, m, modeKey } = getCur();
  const gain = parseFloat(gainSlider.value);
  const kSig = parseFloat(sigSlider.value);
  gainVal.textContent = gain.toFixed(2);
  sigVal.textContent = kSig.toFixed(1);
  const x0 = 0.5 * (m.rest_centroid[0] + m.mi_centroid[0]);

  rHistory = [];
  angleHistory = [];
  probHistory = [];
  powerHistory = [];
  fireHistory = [];
  plantHistory = [];
  let r = 0.55;
  let ang = -Math.PI / 4;
  let power = 0.25;
  let fireLvl = 0.85;
  let plantLvl = 0.12;
  // Minimum hose power needed to reach target scales with Difficulty slider (1=easy 0.35 -> 10=hard 0.80)
  const diffNum = parseInt(diffSlider.value, 10);
  const reachThresh = 0.30 + 0.05 * diffNum;

  for (let i = 0; i < m.traj_xy.length; i++) {
    const x1d = m.traj_xy[i][0];
    const pMi = sigmoidProb(x1d, x0, kSig);
    const sc = 2.0 * pMi - 1.0; // Sigmoid-driven drift in [-1, +1]
    r = Math.max(0.04, Math.min(0.96, r - gain * sc));
    // Smooth hose water pressure follows sigmoid P(MI) with drift gain as responsiveness
    const alpha = Math.min(0.65, gain * 2.2);
    power = power + alpha * (pMi - power);
    // When water stream reaches target (power >= reachThresh), extinguish fire / grow plant!
    if (power >= reachThresh) {
      const excess = (power - reachThresh) / (1.0 - reachThresh + 0.05);
      fireLvl = Math.max(0.0, fireLvl - (0.018 + 0.025 * excess));
      plantLvl = Math.min(1.0, plantLvl + (0.015 + 0.022 * excess));
    } else {
      // Gentle ember recovery / slight wilting when resting
      fireLvl = Math.min(0.95, fireLvl + 0.004);
      plantLvl = Math.max(0.10, plantLvl - 0.002);
    }

    const orth = m.traj_xy[i][1];
    ang += 0.06 * Math.tanh(orth);
    rHistory.push(r);
    angleHistory.push(ang);
    probHistory.push(pMi);
    powerHistory.push(power);
    fireHistory.push(fireLvl);
    plantHistory.push(plantLvl);
  }
  scrubber.max = Math.max(0, s.t_sec.length - 1);
  document.getElementById("maxTimeLbl").textContent = Math.round(s.t_sec[s.t_sec.length - 1]) + " s";
  document.getElementById("aucBadge").textContent = `Held-out AUC: ${m.heldout_auc.toFixed(3)}`;
  const mlbl = getModeLabel(modeKey, s.has_lr);
  document.getElementById("spaceTitle").textContent = `1. 2D Space (Rest vs. ${mlbl})`;
  document.getElementById("timelineTitle").textContent = s.has_lr && modeKey !== "pooled"
    ? `4. Held-Out Timeline (Blue = Rest, Green = ${mlbl}, Purple = Non-Target Hand)`
    : `4. Held-Out Timeline (Blue = Rest, Green = ${mlbl})`;
}

function toSpacePx(x, y, W, H) {
  const pad = 38;
  const lim = 3.2;
  const px = pad + ((x + lim) / (2 * lim)) * (W - 2 * pad);
  const py = H - pad - ((y + lim) / (2 * lim)) * (H - 2 * pad);
  return [px, py];
}

function drawEllipse(ctx, pts, color, W, H) {
  if (!pts || pts.length < 3) return;
  let mx = 0, my = 0;
  for (const p of pts) { mx += p[0]; my += p[1]; }
  mx /= pts.length; my /= pts.length;
  let sxx = 0, syy = 0, sxy = 0;
  for (const p of pts) {
    const dx = p[0] - mx, dy = p[1] - my;
    sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
  }
  sxx /= pts.length; syy /= pts.length; sxy /= pts.length;
  const tr = sxx + syy;
  const det = Math.max(1e-6, sxx * syy - sxy * sxy);
  const disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
  const l1 = Math.max(1e-4, tr / 2 + disc);
  const l2 = Math.max(1e-4, tr / 2 - disc);
  const angle = 0.5 * Math.atan2(2 * sxy, sxx - syy);

  const [cx, cy] = toSpacePx(mx, my, W, H);
  const scale = (W - 76) / 6.4;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(-angle);
  ctx.beginPath();
  ctx.ellipse(0, 0, 1.5 * Math.sqrt(l1) * scale, 1.5 * Math.sqrt(l2) * scale, 0, 0, Math.PI * 2);
  ctx.fillStyle = color + "1f";
  ctx.fill();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.8;
  ctx.stroke();
  ctx.restore();
}

function drawSpace() {
  const { s, m, modeKey } = getCur();
  const W = spaceCtx.canvas.width, H = spaceCtx.canvas.height;
  spaceCtx.clearRect(0, 0, W, H);

  spaceCtx.strokeStyle = "#1e293b";
  spaceCtx.lineWidth = 1;
  for (let g = -3; g <= 3; g++) {
    const [gx] = toSpacePx(g, 0, W, H);
    const [, gy] = toSpacePx(0, g, W, H);
    spaceCtx.beginPath(); spaceCtx.moveTo(gx, 24); spaceCtx.lineTo(gx, H - 24); spaceCtx.stroke();
    spaceCtx.beginPath(); spaceCtx.moveTo(24, gy); spaceCtx.lineTo(W - 24, gy); spaceCtx.stroke();
  }
  const [zx, zy] = toSpacePx(0, 0, W, H);
  spaceCtx.strokeStyle = "#475569";
  spaceCtx.setLineDash([4, 4]);
  spaceCtx.beginPath(); spaceCtx.moveTo(zx, 24); spaceCtx.lineTo(zx, H - 24); spaceCtx.stroke();
  spaceCtx.beginPath(); spaceCtx.moveTo(24, zy); spaceCtx.lineTo(W - 24, zy); spaceCtx.stroke();
  spaceCtx.setLineDash([]);

  // Optional non-target hand calibration cloud (purple)
  if (m.calib_other_xy && m.calib_other_xy.length > 0) {
    for (const p of m.calib_other_xy) {
      const [px, py] = toSpacePx(p[0], p[1], W, H);
      spaceCtx.fillStyle = "rgba(167,139,250,0.22)";
      spaceCtx.beginPath(); spaceCtx.arc(px, py, 2.8, 0, Math.PI * 2); spaceCtx.fill();
    }
  }

  for (const p of m.calib_rest_xy) {
    const [px, py] = toSpacePx(p[0], p[1], W, H);
    spaceCtx.fillStyle = "rgba(96,165,250,0.28)";
    spaceCtx.beginPath(); spaceCtx.arc(px, py, 3.2, 0, Math.PI * 2); spaceCtx.fill();
  }
  for (const p of m.calib_mi_xy) {
    const [px, py] = toSpacePx(p[0], p[1], W, H);
    spaceCtx.fillStyle = "rgba(52,211,153,0.28)";
    spaceCtx.beginPath(); spaceCtx.arc(px, py, 3.2, 0, Math.PI * 2); spaceCtx.fill();
  }
  drawEllipse(spaceCtx, m.calib_rest_xy, "#60a5fa", W, H);
  drawEllipse(spaceCtx, m.calib_mi_xy, "#34d399", W, H);

  const [rcx, rcy] = toSpacePx(m.rest_centroid[0], m.rest_centroid[1], W, H);
  const [mcx, mcy] = toSpacePx(m.mi_centroid[0], m.mi_centroid[1], W, H);
  spaceCtx.fillStyle = "#60a5fa";
  spaceCtx.beginPath(); spaceCtx.arc(rcx, rcy, 7, 0, Math.PI * 2); spaceCtx.fill();
  spaceCtx.fillStyle = "#e2e8f0"; spaceCtx.font = "600 11px sans-serif";
  spaceCtx.fillText("REST Centroid", rcx - 34, rcy - 12);

  spaceCtx.fillStyle = "#34d399";
  spaceCtx.beginPath(); spaceCtx.arc(mcx, mcy, 7, 0, Math.PI * 2); spaceCtx.fill();
  spaceCtx.fillStyle = "#e2e8f0";
  const mlbl = getModeLabel(modeKey, s.has_lr);
  spaceCtx.fillText(mlbl, mcx - 32, mcy - 12);

  const startTrail = Math.max(0, idx - 18);
  for (let i = startTrail; i < idx; i++) {
    const [x1, y1] = toSpacePx(m.traj_xy[i][0], m.traj_xy[i][1], W, H);
    const [x2, y2] = toSpacePx(m.traj_xy[i + 1][0], m.traj_xy[i + 1][1], W, H);
    const a = (i - startTrail + 1) / (idx - startTrail + 1);
    spaceCtx.strokeStyle = `rgba(250, 204, 21, ${0.15 + 0.75 * a})`;
    spaceCtx.lineWidth = 2.2;
    spaceCtx.beginPath(); spaceCtx.moveTo(x1, y1); spaceCtx.lineTo(x2, y2); spaceCtx.stroke();
  }

  const cur = m.traj_xy[idx];
  const [px, py] = toSpacePx(cur[0], cur[1], W, H);
  spaceCtx.setLineDash([5, 4]);
  spaceCtx.strokeStyle = "rgba(96,165,250,0.65)";
  spaceCtx.lineWidth = 1.4;
  spaceCtx.beginPath(); spaceCtx.moveTo(px, py); spaceCtx.lineTo(rcx, rcy); spaceCtx.stroke();
  spaceCtx.strokeStyle = "rgba(52,211,153,0.75)";
  spaceCtx.beginPath(); spaceCtx.moveTo(px, py); spaceCtx.lineTo(mcx, mcy); spaceCtx.stroke();
  spaceCtx.setLineDash([]);

  spaceCtx.fillStyle = "#facc15";
  spaceCtx.strokeStyle = "#0f172a";
  spaceCtx.lineWidth = 2.5;
  spaceCtx.beginPath(); spaceCtx.arc(px, py, 8, 0, Math.PI * 2); spaceCtx.fill(); spaceCtx.stroke();

  spaceCtx.fillStyle = "#94a3b8";
  spaceCtx.font = "11px sans-serif";
  spaceCtx.fillText("← Closer to REST", 30, H - 10);
  spaceCtx.fillText(`Closer to ${mlbl} →`, W - 160, H - 10);
}

function drawSigmoid() {
  const { s, m } = getCur();
  const W = sigCtx.canvas.width, H = sigCtx.canvas.height;
  const padL = 42, padR = 20, padT = 26, padB = 38;
  const lim = 3.0;
  const kSig = parseFloat(sigSlider.value);
  const x0 = 0.5 * (m.rest_centroid[0] + m.mi_centroid[0]);

  const tx = (x) => padL + ((x + lim) / (2 * lim)) * (W - padL - padR);
  const ty = (p) => H - padB - p * (H - padT - padB);

  sigCtx.clearRect(0, 0, W, H);

  // Horizontal probability gridlines (0%, 50%, 100%)
  sigCtx.strokeStyle = "#1e293b";
  sigCtx.lineWidth = 1;
  for (const pv of [0, 0.25, 0.5, 0.75, 1.0]) {
    const yy = ty(pv);
    sigCtx.beginPath(); sigCtx.moveTo(padL, yy); sigCtx.lineTo(W - padR, yy); sigCtx.stroke();
    sigCtx.fillStyle = "#94a3b8"; sigCtx.font = "10px sans-serif";
    sigCtx.fillText(Math.round(pv * 100) + "%", 8, yy + 3);
  }
  // Vertical midpoint line (x0 = Rest/MI border)
  sigCtx.strokeStyle = "#475569";
  sigCtx.setLineDash([4, 4]);
  sigCtx.beginPath(); sigCtx.moveTo(tx(x0), padT); sigCtx.lineTo(tx(x0), H - padB); sigCtx.stroke();
  sigCtx.setLineDash([]);

  // Calibration Rest dots along bottom (p=0.04) and MI dots along top (p=0.96)
  for (const pt of m.calib_rest_xy) {
    const px = tx(Math.max(-lim, Math.min(lim, pt[0])));
    sigCtx.fillStyle = "rgba(96,165,250,0.38)";
    sigCtx.beginPath(); sigCtx.arc(px, ty(0.03), 3, 0, Math.PI * 2); sigCtx.fill();
  }
  for (const pt of m.calib_mi_xy) {
    const px = tx(Math.max(-lim, Math.min(lim, pt[0])));
    sigCtx.fillStyle = "rgba(52,211,153,0.38)";
    sigCtx.beginPath(); sigCtx.arc(px, ty(0.97), 3, 0, Math.PI * 2); sigCtx.fill();
  }

  // Smooth S-curve
  sigCtx.strokeStyle = "#38bdf8";
  sigCtx.lineWidth = 2.6;
  sigCtx.beginPath();
  for (let i = 0; i <= 120; i++) {
    const xv = -lim + (2 * lim * i) / 120;
    const pv = sigmoidProb(xv, x0, kSig);
    if (i === 0) sigCtx.moveTo(tx(xv), ty(pv));
    else sigCtx.lineTo(tx(xv), ty(pv));
  }
  sigCtx.stroke();

  // Live yellow brain-state dot riding the S-curve!
  const curX = Math.max(-lim, Math.min(lim, m.traj_xy[idx][0]));
  const curP = probHistory[idx];
  const dx = tx(curX), dy = ty(curP);

  sigCtx.setLineDash([4, 4]);
  sigCtx.strokeStyle = "rgba(250,204,21,0.65)";
  sigCtx.lineWidth = 1.4;
  sigCtx.beginPath(); sigCtx.moveTo(dx, H - padB); sigCtx.lineTo(dx, dy); sigCtx.lineTo(padL, dy); sigCtx.stroke();
  sigCtx.setLineDash([]);

  sigCtx.fillStyle = "#facc15";
  sigCtx.strokeStyle = "#0f172a";
  sigCtx.lineWidth = 2.4;
  sigCtx.beginPath(); sigCtx.arc(dx, dy, 8, 0, Math.PI * 2); sigCtx.fill(); sigCtx.stroke();

  sigCtx.fillStyle = "#94a3b8";
  sigCtx.font = "10.5px sans-serif";
  sigCtx.fillText("← Solidly Rest (Flat)", padL + 4, H - 12);
  sigCtx.fillText("Solidly MI (Flat) →", W - 115, H - 12);
}

function drawHosepipeScene(mode) {
  const W = targetCtx.canvas.width, H = targetCtx.canvas.height;
  const power = powerHistory[idx];
  const diffNum = parseInt(diffSlider.value, 10);
  const reachThresh = 0.30 + 0.05 * diffNum;
  const hitting = power >= reachThresh;
  const groundY = H - 56;

  targetCtx.clearRect(0, 0, W, H);

  // Night-sky / garden backdrop gradient
  const bg = targetCtx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, mode === "fire" ? "#0f172a" : "#0c1e2e");
  bg.addColorStop(1, "#1e293b");
  targetCtx.fillStyle = bg;
  targetCtx.fillRect(0, 0, W, H);

  // Ground strip
  targetCtx.fillStyle = mode === "fire" ? "#1f2937" : "#143026";
  targetCtx.fillRect(0, groundY, W, H - groundY);
  targetCtx.strokeStyle = "#334155";
  targetCtx.lineWidth = 1.5;
  targetCtx.beginPath(); targetCtx.moveTo(0, groundY); targetCtx.lineTo(W, groundY); targetCtx.stroke();

  // Hose & Nozzle on left
  const nozX = 72, nozY = groundY - 44;
  targetCtx.strokeStyle = "#22c55e";
  targetCtx.lineWidth = 10;
  targetCtx.lineCap = "round";
  targetCtx.beginPath();
  targetCtx.moveTo(0, groundY - 8);
  targetCtx.quadraticCurveTo(32, groundY - 8, nozX - 14, nozY + 6);
  targetCtx.stroke();

  // Brass/metal nozzle angled upward
  targetCtx.save();
  targetCtx.translate(nozX - 14, nozY + 6);
  targetCtx.rotate(-0.42);
  targetCtx.fillStyle = "#94a3b8";
  targetCtx.fillRect(0, -6, 22, 12);
  targetCtx.fillStyle = "#f59e0b";
  targetCtx.fillRect(20, -4.5, 9, 9);
  targetCtx.restore();

  // Target X position scales with Target Difficulty (farther right = harder!)
  const minTargetX = 185, maxTargetX = W - 70;
  const targetX = minTargetX + ((diffNum - 1) / 9) * (maxTargetX - minTargetX);

  // Water stream landing X driven continuously by hose power [0..1]
  const minLandX = nozX + 26;
  const maxLandX = maxTargetX + 25;
  const landX = minLandX + (power / Math.max(reachThresh, 0.01)) * (targetX - minLandX);
  const clampedLandX = Math.min(W - 18, Math.max(minLandX, landX));
  const peakY = nozY - 18 - power * 145;

  // Draw parabolic water stream + animated droplets
  const ctrlX = 0.5 * (nozX + 10 + clampedLandX);
  const ctrlY = peakY;
  targetCtx.save();
  targetCtx.strokeStyle = hitting ? "#38bdf8" : "rgba(56, 189, 248, 0.72)";
  targetCtx.lineWidth = 3.5 + power * 6.5;
  targetCtx.shadowColor = "#38bdf8";
  targetCtx.shadowBlur = hitting ? 14 : 5;
  targetCtx.beginPath();
  targetCtx.moveTo(nozX + 12, nozY - 4);
  targetCtx.quadraticCurveTo(ctrlX, ctrlY, clampedLandX, groundY - (hitting ? 28 : 4));
  targetCtx.stroke();
  targetCtx.restore();

  // Animated water droplets along the curve
  for (let k = 0; k < 10; k++) {
    const t = ((k / 10) + (animTick * 0.045)) % 1.0;
    const x0 = nozX + 12, y0 = nozY - 4;
    const x2 = clampedLandX, y2 = groundY - (hitting ? 28 : 4);
    const px = (1 - t) * (1 - t) * x0 + 2 * (1 - t) * t * ctrlX + t * t * x2;
    const py = (1 - t) * (1 - t) * y0 + 2 * (1 - t) * t * ctrlY + t * t * y2;
    targetCtx.fillStyle = "#bae6fd";
    targetCtx.beginPath();
    targetCtx.arc(px, py + Math.sin(k + animTick * 0.3) * 2.5, 2.2 + power * 2.0, 0, Math.PI * 2);
    targetCtx.fill();
  }

  // Splash droplets at landing point
  for (let s = 0; s < 6; s++) {
    const ang = -Math.PI * (0.15 + 0.7 * ((s + (animTick * 0.2)) % 6) / 6);
    const rad = 6 + ((animTick * 2 + s * 5) % 16);
    targetCtx.fillStyle = hitting ? "rgba(186,230,253,0.85)" : "rgba(148,163,184,0.5)";
    targetCtx.beginPath();
    targetCtx.arc(clampedLandX + Math.cos(ang) * rad, groundY - 12 + Math.sin(ang) * rad, 2.2, 0, Math.PI * 2);
    targetCtx.fill();
  }

  if (mode === "fire") {
    const fireLvl = fireHistory[idx];
    // Campfire logs
    targetCtx.fillStyle = "#78350f";
    targetCtx.fillRect(targetX - 24, groundY - 9, 48, 9);
    targetCtx.fillStyle = "#92400e";
    targetCtx.fillRect(targetX - 18, groundY - 14, 36, 7);

    // Flickering layered flames scaled by fireLvl
    if (fireLvl > 0.02) {
      const fH = 18 + fireLvl * 115;
      const fW = 14 + fireLvl * 32;
      const flick = Math.sin(animTick * 0.45) * 6 * fireLvl;

      // Outer orange flame
      targetCtx.save();
      targetCtx.fillStyle = "rgba(249, 115, 22, 0.88)";
      targetCtx.shadowColor = "#f97316";
      targetCtx.shadowBlur = 18 * fireLvl;
      targetCtx.beginPath();
      targetCtx.moveTo(targetX - fW, groundY - 10);
      targetCtx.quadraticCurveTo(targetX - fW * 0.6, groundY - fH * 0.65, targetX + flick, groundY - fH);
      targetCtx.quadraticCurveTo(targetX + fW * 0.6, groundY - fH * 0.65, targetX + fW, groundY - 10);
      targetCtx.closePath();
      targetCtx.fill();

      // Inner yellow core
      targetCtx.fillStyle = "rgba(250, 204, 21, 0.92)";
      targetCtx.beginPath();
      targetCtx.moveTo(targetX - fW * 0.55, groundY - 10);
      targetCtx.quadraticCurveTo(targetX - fW * 0.3, groundY - fH * 0.42, targetX - flick * 0.5, groundY - fH * 0.68);
      targetCtx.quadraticCurveTo(targetX + fW * 0.3, groundY - fH * 0.42, targetX + fW * 0.55, groundY - 10);
      targetCtx.closePath();
      targetCtx.fill();
      targetCtx.restore();
    }
    // Steam puffs when water hits fire!
    if (hitting) {
      for (let st = 0; st < 4; st++) {
        const sy = groundY - 35 - ((animTick * 1.8 + st * 22) % 80);
        const sx = targetX + Math.sin(animTick * 0.15 + st * 2) * 14;
        targetCtx.fillStyle = "rgba(226, 232, 240, 0.32)";
        targetCtx.beginPath(); targetCtx.arc(sx, sy, 8 + st * 2.5, 0, Math.PI * 2); targetCtx.fill();
      }
    }
    // Status HUD bar at top
    targetCtx.fillStyle = "#e2e8f0"; targetCtx.font = "600 12px sans-serif";
    targetCtx.fillText(`Fire Remaining: ${Math.round(fireLvl * 100)}%`, 16, 24);
    targetCtx.fillStyle = "#38bdf8";
    targetCtx.fillText(`Hose Power: ${Math.round(power * 100)}% (Need ${Math.round(reachThresh * 100)}%)`, 16, 44);
  } else {
    // PLANT GROWTH SCENE
    const growth = plantHistory[idx];
    // Terracotta pot
    targetCtx.fillStyle = "#c2410c";
    targetCtx.beginPath();
    targetCtx.moveTo(targetX - 24, groundY - 34);
    targetCtx.lineTo(targetX + 24, groundY - 34);
    targetCtx.lineTo(targetX + 18, groundY);
    targetCtx.lineTo(targetX - 18, groundY);
    targetCtx.closePath();
    targetCtx.fill();
    targetCtx.fillStyle = "#ea580c";
    targetCtx.fillRect(targetX - 27, groundY - 40, 54, 8);

    // Growing green stem
    const stemH = 14 + growth * 145;
    const sway = Math.sin(animTick * 0.12) * 5 * growth;
    const topX = targetX + sway;
    const topY = groundY - 40 - stemH;

    targetCtx.strokeStyle = "#22c55e";
    targetCtx.lineWidth = 4 + growth * 3;
    targetCtx.lineCap = "round";
    targetCtx.beginPath();
    targetCtx.moveTo(targetX, groundY - 40);
    targetCtx.quadraticCurveTo(targetX + sway * 0.4, groundY - 40 - stemH * 0.5, topX, topY);
    targetCtx.stroke();

    // Leaves unfurl as growth increases
    if (growth > 0.22) {
      const lScale = Math.min(1, (growth - 0.22) / 0.4);
      targetCtx.fillStyle = "#34d399";
      targetCtx.beginPath();
      targetCtx.ellipse(targetX - 14 * lScale, groundY - 40 - stemH * 0.42, 16 * lScale, 7 * lScale, -0.45, 0, Math.PI * 2);
      targetCtx.fill();
      targetCtx.beginPath();
      targetCtx.ellipse(targetX + 14 * lScale, groundY - 40 - stemH * 0.58, 16 * lScale, 7 * lScale, 0.45, 0, Math.PI * 2);
      targetCtx.fill();
    }
    // Blooming flower at top when growth > 0.55!
    if (growth > 0.52) {
      const bScale = Math.min(1, (growth - 0.52) / 0.42);
      for (let p = 0; p < 6; p++) {
        const a = (p / 6) * Math.PI * 2 + animTick * 0.02;
        targetCtx.fillStyle = "#f472b6";
        targetCtx.beginPath();
        targetCtx.ellipse(topX + Math.cos(a) * 11 * bScale, topY + Math.sin(a) * 11 * bScale, 9 * bScale, 6 * bScale, a, 0, Math.PI * 2);
        targetCtx.fill();
      }
      targetCtx.fillStyle = "#facc15";
      targetCtx.beginPath(); targetCtx.arc(topX, topY, 7 * bScale, 0, Math.PI * 2); targetCtx.fill();
    }
    targetCtx.fillStyle = "#34d399"; targetCtx.font = "600 12px sans-serif";
    targetCtx.fillText(`Plant Growth: ${Math.round(growth * 100)}%`, 16, 24);
    targetCtx.fillStyle = "#38bdf8";
    targetCtx.fillText(`Hose Power: ${Math.round(power * 100)}% (Need ${Math.round(reachThresh * 100)}%)`, 16, 44);
  }
}

function drawTarget() {
  const scMode = sceneSel.value;
  if (scMode === "fire" || scMode === "plant") {
    drawHosepipeScene(scMode);
    return;
  }
  const { m } = getCur();
  const W = targetCtx.canvas.width, H = targetCtx.canvas.height;
  const cx = W / 2, cy = H / 2;
  const maxR = Math.min(W, H) * 0.42;
  const targetR = getTargetRadius();
  targetCtx.clearRect(0, 0, W, H);

  const bgRings = [
    { frac: 1.00, col: "#1e293b", stroke: "#334155" },
    { frac: 0.72, col: "#162033", stroke: "#334155" },
    { frac: 0.45, col: "#0f2937", stroke: "#334155" },
  ];
  for (const rg of bgRings) {
    targetCtx.beginPath();
    targetCtx.arc(cx, cy, maxR * rg.frac, 0, Math.PI * 2);
    targetCtx.fillStyle = rg.col;
    targetCtx.fill();
    targetCtx.strokeStyle = rg.stroke;
    targetCtx.lineWidth = 1.4;
    targetCtx.stroke();
  }
  targetCtx.beginPath();
  targetCtx.arc(cx, cy, maxR * targetR, 0, Math.PI * 2);
  targetCtx.fillStyle = "rgba(52,211,153,0.22)";
  targetCtx.fill();
  targetCtx.strokeStyle = "#34d399";
  targetCtx.lineWidth = 2.2;
  targetCtx.stroke();

  targetCtx.beginPath();
  targetCtx.arc(cx, cy, 5, 0, Math.PI * 2);
  targetCtx.fillStyle = "#34d399";
  targetCtx.fill();

  const trailStart = Math.max(0, idx - 16);
  for (let i = trailStart; i < idx; i++) {
    const x1 = cx + Math.cos(angleHistory[i]) * rHistory[i] * maxR;
    const y1 = cy + Math.sin(angleHistory[i]) * rHistory[i] * maxR;
    const x2 = cx + Math.cos(angleHistory[i + 1]) * rHistory[i + 1] * maxR;
    const y2 = cy + Math.sin(angleHistory[i + 1]) * rHistory[i + 1] * maxR;
    const a = (i - trailStart + 1) / (idx - trailStart + 1);
    targetCtx.strokeStyle = `rgba(56, 189, 248, ${0.12 + 0.55 * a})`;
    targetCtx.lineWidth = 2;
    targetCtx.beginPath(); targetCtx.moveTo(x1, y1); targetCtx.lineTo(x2, y2); targetCtx.stroke();
  }

  const r = rHistory[idx];
  const ang = angleHistory[idx];
  const sc = m.traj_score[idx];
  const x = cx + Math.cos(ang) * r * maxR;
  const y = cy + Math.sin(ang) * r * maxR;

  const inZone = r <= targetR;
  const chCol = inZone ? "#34d399" : (sc > 0 ? "#38bdf8" : "#f59e0b");

  targetCtx.save();
  targetCtx.strokeStyle = chCol;
  targetCtx.lineWidth = 2.6;
  targetCtx.shadowColor = chCol;
  targetCtx.shadowBlur = inZone ? 16 : 8;
  targetCtx.beginPath(); targetCtx.arc(x, y, 16, 0, Math.PI * 2); targetCtx.stroke();
  targetCtx.beginPath();
  targetCtx.moveTo(x - 24, y); targetCtx.lineTo(x - 7, y);
  targetCtx.moveTo(x + 7, y); targetCtx.lineTo(x + 24, y);
  targetCtx.moveTo(x, y - 24); targetCtx.lineTo(x, y - 7);
  targetCtx.moveTo(x, y + 7); targetCtx.lineTo(x, y + 24);
  targetCtx.stroke();
  targetCtx.restore();

  targetCtx.fillStyle = "#34d399";
  targetCtx.font = "600 11px sans-serif";
  targetCtx.fillText(`TARGET ZONE (r=${targetR.toFixed(2)})`, cx - 58, cy - maxR * targetR - 8);
  targetCtx.fillStyle = "#94a3b8";
  targetCtx.font = "11px sans-serif";
  targetCtx.fillText("REST / OUTER DRIFT", cx - 54, cy + maxR + 18);
}

function drawTimeline() {
  const { s, m, modeKey } = getCur();
  const W = timeCtx.canvas.width, H = timeCtx.canvas.height;
  const N = s.t_sec.length;
  timeCtx.clearRect(0, 0, W, H);

  for (let i = 0; i < N - 1; i++) {
    const x1 = (i / (N - 1)) * W;
    const x2 = ((i + 1) / (N - 1)) * W;
    const cls = classifyPhase(s.phase[i], modeKey, s.has_lr);
    if (cls === "rest") {
      timeCtx.fillStyle = "rgba(96,165,250,0.16)";
      timeCtx.fillRect(x1, 0, x2 - x1 + 1, H);
    } else if (cls === "target_mi") {
      timeCtx.fillStyle = "rgba(52,211,153,0.20)";
      timeCtx.fillRect(x1, 0, x2 - x1 + 1, H);
    } else if (cls === "other_mi") {
      timeCtx.fillStyle = "rgba(167,139,250,0.16)";
      timeCtx.fillRect(x1, 0, x2 - x1 + 1, H);
    }
  }

  timeCtx.strokeStyle = "#475569";
  timeCtx.setLineDash([4, 4]);
  timeCtx.beginPath(); timeCtx.moveTo(0, H / 2); timeCtx.lineTo(W, H / 2); timeCtx.stroke();
  timeCtx.setLineDash([]);

  timeCtx.strokeStyle = "#38bdf8";
  timeCtx.lineWidth = 1.6;
  timeCtx.beginPath();
  for (let i = 0; i < N; i++) {
    const x = (i / (N - 1)) * W;
    const y = H / 2 - m.traj_score[i] * (H * 0.42);
    if (i === 0) timeCtx.moveTo(x, y); else timeCtx.lineTo(x, y);
  }
  timeCtx.stroke();

  timeCtx.strokeStyle = "#34d399";
  timeCtx.lineWidth = 2.4;
  timeCtx.beginPath();
  for (let i = 0; i < N; i++) {
    const x = (i / (N - 1)) * W;
    const prox = 1 - 2 * rHistory[i];
    const y = H / 2 - prox * (H * 0.42);
    if (i === 0) timeCtx.moveTo(x, y); else timeCtx.lineTo(x, y);
  }
  timeCtx.stroke();

  const px = (idx / Math.max(1, N - 1)) * W;
  timeCtx.strokeStyle = "#facc15";
  timeCtx.lineWidth = 2;
  timeCtx.beginPath(); timeCtx.moveTo(px, 0); timeCtx.lineTo(px, H); timeCtx.stroke();
}

function updateMetrics() {
  const { s, m, modeKey } = getCur();
  const pMi = probHistory[idx];
  const sc = 2.0 * pMi - 1.0;
  const r = rHistory[idx];
  const cls = classifyPhase(s.phase[idx], modeKey, s.has_lr);
  const mlbl = getModeLabel(modeKey, s.has_lr);

  const prb = document.getElementById("probBadge");
  prb.textContent = `P(MI): ${Math.round(pMi * 100)}%`;
  prb.className = pMi >= 0.65 ? "badge mi" : (pMi <= 0.35 ? "badge rest" : "badge trans");

  const pb = document.getElementById("phaseBadge");
  if (cls === "target_mi") { pb.textContent = `Ground Truth: ${mlbl.toUpperCase()}`; pb.className = "badge mi"; }
  else if (cls === "rest") { pb.textContent = "Ground Truth: REST"; pb.className = "badge rest"; }
  else if (cls === "other_mi") {
    const oth = modeKey === "left" ? "RIGHT HAND MI (OFF-TARGET)" : "LEFT HAND MI (OFF-TARGET)";
    pb.textContent = `Ground Truth: ${oth}`;
    pb.className = "badge other";
  } else {
    pb.textContent = "Ground Truth: TRANSITION";
    pb.className = "badge trans";
  }

  const db = document.getElementById("driftDirBadge");
  const scMode = sceneSel.value;
  const fTitle = document.getElementById("feedbackTitle");
  if (scMode === "fire") {
    fTitle.textContent = "3. Hosepipe Neurofeedback — Put Out the Fire";
    const diffNum = parseInt(diffSlider.value, 10);
    const hit = powerHistory[idx] >= (0.30 + 0.05 * diffNum);
    db.textContent = hit ? "HITTING FIRE! (Extinguishing)" : "Stream Short (Increase MI)";
    db.className = hit ? "badge mi" : "badge rest";
  } else if (scMode === "plant") {
    fTitle.textContent = "3. Hosepipe Neurofeedback — Water the Plant";
    const diffNum = parseInt(diffSlider.value, 10);
    const hit = powerHistory[idx] >= (0.30 + 0.05 * diffNum);
    db.textContent = hit ? "WATERING PLANT! (Growing)" : "Stream Short (Increase MI)";
    db.className = hit ? "badge mi" : "badge rest";
  } else {
    fTitle.textContent = "3. Continuous Graded Target & Crosshair";
    if (sc > 0.05) { db.textContent = "Drifting → TOWARD TARGET"; db.className = "badge mi"; }
    else if (sc < -0.05) { db.textContent = "Drifting ← AWAY FROM TARGET"; db.className = "badge rest"; }
    else { db.textContent = "Drift: NEUTRAL"; db.className = "badge trans"; }
  }

  document.getElementById("timeLabel").textContent = `t = ${s.t_sec[idx].toFixed(1)} s`;
  document.getElementById("mScore").textContent = (sc >= 0 ? "+" : "") + sc.toFixed(2);
  document.getElementById("mScore").style.color = sc >= 0 ? "#34d399" : "#60a5fa";
  document.getElementById("mProx").textContent = Math.round((1 - r) * 100) + "%";

  const cur = m.traj_xy[idx];
  const dMi = Math.hypot(cur[0] - m.mi_centroid[0], cur[1] - m.mi_centroid[1]);
  const dRest = Math.hypot(cur[0] - m.rest_centroid[0], cur[1] - m.rest_centroid[1]);
  document.getElementById("mRatio").textContent = (dMi / (dRest + 1e-4)).toFixed(2);

  const targetR = getTargetRadius();
  let inZ = 0;
  for (let i = 0; i <= idx; i++) if (rHistory[i] <= targetR) inZ++;
  document.getElementById("mTtz").textContent = Math.round((inZ / (idx + 1)) * 100) + "%";
  scrubber.value = idx;
}

function renderAll() {
  drawSpace();
  drawSigmoid();
  drawTarget();
  drawTimeline();
  updateMetrics();
}

function loop(ts) {
  animTick++;
  if (playing) {
    const stepMs = 450 / parseFloat(speedSel.value);
    if (ts - lastFrame >= stepMs) {
      lastFrame = ts;
      const N = getCur().s.t_sec.length;
      idx = (idx + 1) % N;
      renderAll();
    } else if (sceneSel.value !== "crosshair") {
      // Smooth 60fps flame flicker & water droplet animation between 1s fNIRS steps
      drawTarget();
    }
  }
  requestAnimationFrame(loop);
}

subjSel.addEventListener("change", () => { idx = 0; recomputeDrift(); renderAll(); });
handSel.addEventListener("change", () => { recomputeDrift(); renderAll(); });
methSel.addEventListener("change", () => { recomputeDrift(); renderAll(); });
sceneSel.addEventListener("change", () => { renderAll(); });
gainSlider.addEventListener("input", () => { recomputeDrift(); renderAll(); });
sigSlider.addEventListener("input", () => { recomputeDrift(); renderAll(); });
diffSlider.addEventListener("input", () => { updateDifficultyLabel(); recomputeDrift(); renderAll(); });
scrubber.addEventListener("input", () => { idx = parseInt(scrubber.value, 10); renderAll(); });
playBtn.addEventListener("click", () => { playing = !playing; playBtn.textContent = playing ? "Pause" : "Play"; });
resetBtn.addEventListener("click", () => { idx = 0; renderAll(); });

updateDifficultyLabel();
recomputeDrift();
renderAll();
requestAnimationFrame(loop);
</script>
</body>
</html>
"""

out_path = os.path.join(BASE_DIR, "virtual_space_explorer.html")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(HTML_TEMPLATE.replace("__UNIFIED_JSON__", UNIFIED_JSON))

print(f"Built unified explorer with Left/Right MI mechanic: {out_path} ({os.path.getsize(out_path) / 1024:.1f} KB)")
