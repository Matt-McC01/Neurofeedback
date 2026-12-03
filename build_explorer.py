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
      <option value="hulk" selected>Hulk: Smash Walls</option>
      <option value="archer">Archer: Draw &amp; Shoot (PB)</option>
      <option value="fire">Hosepipe: Burning Building</option>
      <option value="plant">Hosepipe: Grow Sunflower</option>
      <option value="crosshair">Crosshair &amp; Target</option>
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
    <label for="sigSlider">Sigmoid k: <span id="sigVal">2.2</span></label>
    <input id="sigSlider" type="range" min="0.6" max="5.0" step="0.2" value="2.2" style="width:75px" />
  </div>
  <div class="ctrl-group">
    <label for="shiftSlider">Sigmoid Shift x₀: <span id="shiftVal">0.00</span></label>
    <input id="shiftSlider" type="range" min="-1.5" max="1.5" step="0.1" value="0.0" style="width:85px" title="Negative (Left) = Easier to reach MI plateau; Positive (Right) = Harder" />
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
const shiftSlider = document.getElementById("shiftSlider");
const shiftVal = document.getElementById("shiftVal");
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
let fireHistory = [];    // Fire intensity in [0, 1] (starts at 1.0, drops to 0.0 -> WIN!)
let plantHistory = [];   // Sunflower growth in [0, 1] (starts at 0.05, grows to 1.0 -> WIN!)
let waterHistory = [];   // Cumulative water delivered (Liters) = sum(pressure * dt)
let fireWinIdx = -1;     // First timestep where fire hits 0%
let plantWinIdx = -1;    // First timestep where sunflower hits 100%
let archerHistory = [];  // Per-step archer state: { state, draw, charge, lastDist, pbDist, newPb, flightProg, shots }
let hulkHistory = [];    // Per-step hulk state: { state, punchPower, wallHp, wallsSmashed, justSmashed }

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
  const xShift = parseFloat(shiftSlider.value);
  gainVal.textContent = gain.toFixed(2);
  sigVal.textContent = kSig.toFixed(1);
  shiftVal.textContent = (xShift > 0 ? "+" : "") + xShift.toFixed(1);
  const x0 = 0.5 * (m.rest_centroid[0] + m.mi_centroid[0]) + xShift;

  rHistory = [];
  angleHistory = [];
  probHistory = [];
  powerHistory = [];
  fireHistory = [];
  plantHistory = [];
  waterHistory = [];
  archerHistory = [];
  hulkHistory = [];
  fireWinIdx = -1;
  plantWinIdx = -1;

  let r = 0.55;
  let ang = -Math.PI / 4;
  let power = 0.18;
  let fireLvl = 1.0;
  let plantLvl = 0.06;
  let totalWaterL = 0.0;

  // Hulk wall-smash state (persistent wall HP across cues!)
  let wallHp = 100.0;
  let wallsSmashed = 0;
  let smashCooldown = 0;

  // Archer trial state machine:
  // Draws during target_mi (accumulating charge = sum(pressure * dt));
  // Releases arrow at end of MI trial -> distance proportional to total charge!
  let aCharge = 0.0;
  let aLastDist = 0.0;
  let aPbDist = 0.0;
  let aNewPb = false;
  let aFlightSteps = 99;
  let aShots = 0;
  let prevTargetMi = false;

  // Threshold scales with Target Difficulty (1=easy 0.35 -> 10=hard 0.80)
  // Top flat of the sigmoid (0.80 - 1.00) ALWAYS hits the target cleanly!
  const diffNum = parseInt(diffSlider.value, 10);
  const reachThresh = 0.30 + 0.05 * diffNum;

  for (let i = 0; i < m.traj_xy.length; i++) {
    const x1d = m.traj_xy[i][0];
    const pMi = sigmoidProb(x1d, x0, kSig);
    const sc = 2.0 * pMi - 1.0;
    r = Math.max(0.04, Math.min(0.96, r - gain * sc));

    const alpha = Math.min(0.65, gain * 2.2);
    power = power + alpha * (pMi - power);

    // Water volume delivered = Pressure (signal strength) * Time!
    if (power >= reachThresh) {
      const flowRate = power * 1.8;
      if (fireLvl > 0.0) {
        totalWaterL += flowRate;
        fireLvl = Math.max(0.0, fireLvl - 0.022 * flowRate);
        if (fireLvl === 0.0 && fireWinIdx === -1) fireWinIdx = i;
      }
      if (plantLvl < 1.0) {
        plantLvl = Math.min(1.0, plantLvl + 0.020 * flowRate);
        if (plantLvl === 1.0 && plantWinIdx === -1) plantWinIdx = i;
      }
    } else {
      if (fireLvl > 0.0) fireLvl = Math.min(1.0, fireLvl + 0.0025);
    }

    // Archer draw & release logic (uses ground-truth MI trial block or sustained draw)
    const cls = classifyPhase(s.phase[i], modeKey, s.has_lr);
    const isDrawing = (cls === "target_mi");
    let aState = "rest";
    if (isDrawing) {
      aState = "drawing";
      aNewPb = false;
      aFlightSteps = 99;
      // Accumulate bow energy = signal strength (power) x time!
      // Harder difficulty requires stronger signal to add full charge
      const effPull = Math.max(0.0, (power - (reachThresh * 0.45)) / (1.0 - reachThresh * 0.45 + 0.05));
      aCharge = Math.min(18.0, aCharge + effPull * 1.15);
    } else if (prevTargetMi && aCharge > 0.15) {
      // Trial ended -> RELEASE ARROW! Distance (meters) = 15m base + charge * 8.5m (up to ~140m!)
      aState = "flying";
      aLastDist = Math.round(12 + Math.min(135, aCharge * 9.5));
      aShots++;
      if (aLastDist > aPbDist) {
        aPbDist = aLastDist;
        aNewPb = true;
      } else {
        aNewPb = false;
      }
      aCharge = 0.0;
      aFlightSteps = 0;
    } else {
      aFlightSteps++;
      aState = aFlightSteps <= 3 ? "flying" : "rest";
      if (aFlightSteps > 3) aCharge = Math.max(0.0, aCharge * 0.85);
    }
    prevTargetMi = isDrawing;

    archerHistory.push({
      state: aState,
      draw: isDrawing ? power : 0.0,
      charge: aCharge,
      lastDist: aLastDist,
      pbDist: aPbDist,
      newPb: aNewPb,
      flightStep: aFlightSteps,
      shots: aShots,
    });

    // Hulk Wall-Smash logic:
    // - During MI cue: punches wall; stronger signal = stronger punch damage!
    // - Wall HP persists across cues if not yet destroyed!
    // - When wallHp hits 0 -> SMASH! Walls smashed++, new wall rises after brief run!
    let hState = "rest";
    let justSmashed = false;
    if (smashCooldown > 0) {
      smashCooldown--;
      hState = "running";
      if (smashCooldown === 0) wallHp = 100.0;
    } else if (isDrawing) {
      hState = "punching";
      // Harder difficulty makes walls tougher (scales punch damage)
      const diffScale = 1.25 - 0.07 * diffNum;
      const dmg = Math.max(0.0, (power - 0.15)) * 16.5 * diffScale;
      wallHp = Math.max(0.0, wallHp - dmg);
      if (wallHp <= 0.0) {
        wallsSmashed++;
        justSmashed = true;
        hState = "smashed";
        smashCooldown = 2; // 2s celebratory sprint to the next wall!
      }
    } else {
      hState = wallHp < 100.0 ? "waiting_damaged" : "rest";
    }
    hulkHistory.push({
      state: hState,
      punchPower: isDrawing ? power : 0.0,
      wallHp: wallHp,
      wallsSmashed: wallsSmashed,
      justSmashed: justSmashed,
    });

    const orth = m.traj_xy[i][1];
    ang += 0.06 * Math.tanh(orth);
    rHistory.push(r);
    angleHistory.push(ang);
    probHistory.push(pMi);
    powerHistory.push(power);
    fireHistory.push(fireLvl);
    plantHistory.push(plantLvl);
    waterHistory.push(totalWaterL);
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
  const xShift = parseFloat(shiftSlider.value);
  const x0 = 0.5 * (m.rest_centroid[0] + m.mi_centroid[0]) + xShift;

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

function drawCongratsOverlay(ctx, W, H, title, subtitle, statsLine) {
  ctx.save();
  ctx.fillStyle = "rgba(11, 17, 32, 0.80)";
  ctx.fillRect(0, 0, W, H);

  // Celebratory glowing card
  const cw = W - 64, ch = 156;
  const cx = 32, cy = (H - ch) / 2;
  ctx.fillStyle = "#111827";
  ctx.strokeStyle = "#34d399";
  ctx.lineWidth = 2.5;
  ctx.shadowColor = "#34d399";
  ctx.shadowBlur = 18;
  ctx.beginPath();
  ctx.roundRect(cx, cy, cw, ch, 14);
  ctx.fill();
  ctx.stroke();
  ctx.shadowBlur = 0;

  ctx.textAlign = "center";
  ctx.fillStyle = "#34d399";
  ctx.font = "700 20px sans-serif";
  ctx.fillText(title, W / 2, cy + 44);

  ctx.fillStyle = "#e2e8f0";
  ctx.font = "600 13px sans-serif";
  ctx.fillText(subtitle, W / 2, cy + 74);

  ctx.fillStyle = "#38bdf8";
  ctx.font = "600 12px sans-serif";
  ctx.fillText(statsLine, W / 2, cy + 104);

  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px sans-serif";
  ctx.fillText("Click 'Reset' to run another session", W / 2, cy + 134);
  ctx.restore();
}

function drawFlame(ctx, fx, fy, scale, seed) {
  if (scale <= 0.02) return;
  const fH = 14 + scale * 46;
  const fW = 9 + scale * 18;
  const flick = Math.sin(animTick * 0.42 + seed) * 4.5 * scale;
  ctx.save();
  ctx.fillStyle = "rgba(249, 115, 22, 0.90)";
  ctx.shadowColor = "#f97316";
  ctx.shadowBlur = 14 * scale;
  ctx.beginPath();
  ctx.moveTo(fx - fW, fy);
  ctx.quadraticCurveTo(fx - fW * 0.65, fy - fH * 0.65, fx + flick, fy - fH);
  ctx.quadraticCurveTo(fx + fW * 0.65, fy - fH * 0.65, fx + fW, fy);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = "rgba(250, 204, 21, 0.94)";
  ctx.beginPath();
  ctx.moveTo(fx - fW * 0.52, fy);
  ctx.quadraticCurveTo(fx - fW * 0.3, fy - fH * 0.45, fx - flick * 0.4, fy - fH * 0.68);
  ctx.quadraticCurveTo(fx + fW * 0.3, fy - fH * 0.45, fx + fW * 0.52, fy);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawHosepipeScene(mode) {
  const { s } = getCur();
  const W = targetCtx.canvas.width, H = targetCtx.canvas.height;
  const power = powerHistory[idx];
  const diffNum = parseInt(diffSlider.value, 10);
  const reachThresh = 0.30 + 0.05 * diffNum;
  const hitting = power >= reachThresh;
  const groundY = H - 46;

  targetCtx.clearRect(0, 0, W, H);

  // Backdrop
  const bg = targetCtx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, mode === "fire" ? "#0b1120" : "#0b1f2e");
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
  const nozX = 68, nozY = groundY - 40;
  targetCtx.strokeStyle = "#22c55e";
  targetCtx.lineWidth = 10;
  targetCtx.lineCap = "round";
  targetCtx.beginPath();
  targetCtx.moveTo(0, groundY - 8);
  targetCtx.quadraticCurveTo(30, groundY - 8, nozX - 14, nozY + 6);
  targetCtx.stroke();

  targetCtx.save();
  targetCtx.translate(nozX - 14, nozY + 6);
  targetCtx.rotate(-0.46);
  targetCtx.fillStyle = "#94a3b8";
  targetCtx.fillRect(0, -6, 22, 12);
  targetCtx.fillStyle = "#f59e0b";
  targetCtx.fillRect(20, -4.5, 9, 9);
  targetCtx.restore();

  if (mode === "fire") {
    // =========================================================================
    // BURNING BUILDING SCENE (3 floors x 2 windows, extinguished top-to-bottom)
    // =========================================================================
    const fireLvl = fireHistory[idx];
    const bW = 136, bH = 228;
    const bX = W - bW - 22;
    const bY = groundY - bH;

    // Building facade
    targetCtx.fillStyle = "#334155";
    targetCtx.fillRect(bX, bY, bW, bH);
    targetCtx.strokeStyle = "#475569";
    targetCtx.lineWidth = 2;
    targetCtx.strokeRect(bX, bY, bW, bH);
    // Roof ledge
    targetCtx.fillStyle = "#1e293b";
    targetCtx.fillRect(bX - 6, bY - 10, bW + 12, 12);

    // 3 floors (top=0, mid=1, bottom=2) x 2 windows -> extinguished top-to-bottom!
    // Progress = 1 - fireLvl in [0, 1].
    // Floor 0 (top) clears over progress 0.00 -> 0.34
    // Floor 1 (mid) clears over progress 0.33 -> 0.67
    // Floor 2 (bot) clears over progress 0.66 -> 1.00
    const prog = 1.0 - fireLvl;
    const floorYs = [bY + 22, bY + 90, bY + 158];
    const winXs = [bX + 22, bX + 78];
    const wW = 36, wH = 44;

    // Determine which floor the water stream is currently hosing down (top -> bottom)
    const activeFloor = prog < 0.34 ? 0 : (prog < 0.67 ? 1 : 2);
    const impactX = bX + 18 + ((Math.sin(animTick * 0.14) * 0.5 + 0.5) * (bW - 36));
    const impactY = floorYs[activeFloor] + wH * 0.55;

    // Draw windows + big blazing flames per floor
    for (let f = 0; f < 3; f++) {
      const fStart = f / 3.0;
      const fEnd = (f + 1) / 3.0;
      const floorFire = Math.max(0.0, Math.min(1.0, (fEnd - prog) / (fEnd - fStart)));

      for (let c = 0; c < 2; c++) {
        const wx = winXs[c], wy = floorYs[f];
        // Window interior glows orange when burning, dark cool slate when extinguished
        targetCtx.fillStyle = floorFire > 0.05
          ? `rgba(234, 88, 12, ${0.25 + 0.65 * floorFire})`
          : "#0f172a";
        targetCtx.fillRect(wx, wy, wW, wH);
        targetCtx.strokeStyle = "#64748b";
        targetCtx.lineWidth = 1.6;
        targetCtx.strokeRect(wx, wy, wW, wH);

        if (floorFire > 0.02) {
          drawFlame(targetCtx, wx + wW / 2, wy + wH - 2, floorFire * 1.15, f * 3 + c * 1.7);
        }
      }
    }
    // Roof blaze while top floor is still burning
    if (prog < 0.38) {
      const roofScale = Math.max(0, (0.38 - prog) / 0.38);
      drawFlame(targetCtx, bX + 38, bY - 6, roofScale * 1.25, 11);
      drawFlame(targetCtx, bX + 94, bY - 6, roofScale * 1.35, 17);
    }

    // Water Stream Physics:
    // - Below reachThresh: falls short on the ground in front of the building!
    // - At/above reachThresh (including top flat of Sigmoid!): locks onto active window & gets thicker with pressure!
    const shortMaxX = bX - 16;
    const landX = hitting ? impactX : (nozX + 24 + (power / Math.max(reachThresh, 0.01)) * (shortMaxX - nozX - 24));
    const landY = hitting ? impactY : (groundY - 4);
    const ctrlX = 0.5 * (nozX + 12 + landX);
    const ctrlY = Math.min(nozY, landY) - 30 - power * 95;

    targetCtx.save();
    targetCtx.strokeStyle = hitting ? "#38bdf8" : "rgba(56, 189, 248, 0.68)";
    targetCtx.lineWidth = 3.0 + power * 8.5; // Thicker stream = higher pressure = more Liters/sec!
    targetCtx.shadowColor = "#38bdf8";
    targetCtx.shadowBlur = hitting ? 16 : 4;
    targetCtx.beginPath();
    targetCtx.moveTo(nozX + 12, nozY - 4);
    targetCtx.quadraticCurveTo(ctrlX, ctrlY, landX, landY);
    targetCtx.stroke();
    targetCtx.restore();

    // Animated water droplets along stream
    for (let k = 0; k < 12; k++) {
      const t = ((k / 12) + (animTick * 0.055)) % 1.0;
      const x0 = nozX + 12, y0 = nozY - 4;
      const px = (1 - t) * (1 - t) * x0 + 2 * (1 - t) * t * ctrlX + t * t * landX;
      const py = (1 - t) * (1 - t) * y0 + 2 * (1 - t) * t * ctrlY + t * t * landY;
      targetCtx.fillStyle = "#e0f2fe";
      targetCtx.beginPath();
      targetCtx.arc(px, py + Math.sin(k + animTick * 0.35) * 2.2, 2.0 + power * 2.2, 0, Math.PI * 2);
      targetCtx.fill();
    }

    // Steam & splash when hitting active burning window
    if (hitting && fireLvl > 0) {
      for (let st = 0; st < 5; st++) {
        const sy = landY - 8 - ((animTick * 2.0 + st * 18) % 68);
        const sx = landX + Math.sin(animTick * 0.16 + st * 2.1) * 16;
        targetCtx.fillStyle = "rgba(226, 232, 240, 0.36)";
        targetCtx.beginPath(); targetCtx.arc(sx, sy, 7 + st * 2.5, 0, Math.PI * 2); targetCtx.fill();
      }
    }

    // Top-left HUD
    targetCtx.fillStyle = "#f97316"; targetCtx.font = "700 12px sans-serif";
    targetCtx.fillText(`Fire Remaining: ${Math.round(fireLvl * 100)}%`, 14, 24);
    targetCtx.fillStyle = "#38bdf8"; targetCtx.font = "600 11.5px sans-serif";
    const flowNow = hitting ? (power * 1.8).toFixed(1) : "0.0";
    targetCtx.fillText(`Pressure: ${Math.round(power * 100)}% | Flow: ${flowNow} L/s`, 14, 42);
    targetCtx.fillStyle = "#94a3b8"; targetCtx.font = "11px sans-serif";
    targetCtx.fillText(`Water Delivered: ${waterHistory[idx].toFixed(0)} L (Floor ${3 - activeFloor}/3)`, 14, 59);

    if (fireLvl <= 0.001) {
      const winSec = fireWinIdx >= 0 ? s.t_sec[fireWinIdx].toFixed(0) : s.t_sec[idx].toFixed(0);
      drawCongratsOverlay(
        targetCtx, W, H,
        "FIRE EXTINGUISHED!",
        "All 3 floors saved with sustained Motor Imagery!",
        `Time: ${winSec} s  |  Total Water: ${waterHistory[idx].toFixed(0)} L`
      );
    }
  } else {
    // =========================================================================
    // GROW A SUNFLOWER SCENE (Water = Time x Pressure -> Full Golden Sunflower!)
    // =========================================================================
    const growth = plantHistory[idx];
    const potX = W - 108;

    // Terracotta pot
    targetCtx.fillStyle = "#c2410c";
    targetCtx.beginPath();
    targetCtx.moveTo(potX - 28, groundY - 38);
    targetCtx.lineTo(potX + 28, groundY - 38);
    targetCtx.lineTo(potX + 21, groundY);
    targetCtx.lineTo(potX - 21, groundY);
    targetCtx.closePath();
    targetCtx.fill();
    targetCtx.fillStyle = "#ea580c";
    targetCtx.fillRect(potX - 31, groundY - 45, 62, 9);

    // Growing sunflower stalk
    const stemH = 14 + growth * 175;
    const sway = Math.sin(animTick * 0.10) * 5 * growth;
    const topX = potX + sway;
    const topY = groundY - 45 - stemH;

    targetCtx.strokeStyle = "#16a34a";
    targetCtx.lineWidth = 4.5 + growth * 4.5;
    targetCtx.lineCap = "round";
    targetCtx.beginPath();
    targetCtx.moveTo(potX, groundY - 45);
    targetCtx.quadraticCurveTo(potX + sway * 0.4, groundY - 45 - stemH * 0.5, topX, topY);
    targetCtx.stroke();

    // Broad sunflower leaves unfurling along the stalk
    if (growth > 0.18) {
      const l1 = Math.min(1, (growth - 0.18) / 0.35);
      targetCtx.fillStyle = "#22c55e";
      targetCtx.beginPath();
      targetCtx.ellipse(potX - 18 * l1, groundY - 45 - stemH * 0.35, 22 * l1, 10 * l1, -0.45, 0, Math.PI * 2);
      targetCtx.fill();
      targetCtx.beginPath();
      targetCtx.ellipse(potX + 18 * l1, groundY - 45 - stemH * 0.52, 22 * l1, 10 * l1, 0.45, 0, Math.PI * 2);
      targetCtx.fill();
    }
    if (growth > 0.48) {
      const l2 = Math.min(1, (growth - 0.48) / 0.35);
      targetCtx.fillStyle = "#34d399";
      targetCtx.beginPath();
      targetCtx.ellipse(potX - 15 * l2, groundY - 45 - stemH * 0.72, 18 * l2, 8 * l2, -0.35, 0, Math.PI * 2);
      targetCtx.fill();
    }

    // Golden Sunflower head (16 petals + dark seed center!)
    if (growth > 0.35) {
      const bScale = Math.min(1, (growth - 0.35) / 0.65);
      const nPetals = 16;
      for (let p = 0; p < nPetals; p++) {
        const a = (p / nPetals) * Math.PI * 2 + animTick * 0.01;
        const dist = 16 * bScale;
        targetCtx.fillStyle = p % 2 === 0 ? "#facc15" : "#eab308";
        targetCtx.beginPath();
        targetCtx.ellipse(topX + Math.cos(a) * dist, topY + Math.sin(a) * dist, 12 * bScale, 5.2 * bScale, a, 0, Math.PI * 2);
        targetCtx.fill();
      }
      // Dark brown seed center
      targetCtx.fillStyle = "#451a03";
      targetCtx.beginPath(); targetCtx.arc(topX, topY, 13 * bScale, 0, Math.PI * 2); targetCtx.fill();
      targetCtx.strokeStyle = "#78350f";
      targetCtx.lineWidth = 1.5;
      targetCtx.stroke();
    }

    // Water Stream Physics (never overshoots past pot! Locks onto pot soil when hitting)
    const shortMaxX = potX - 36;
    const landX = hitting ? (potX - 6) : (nozX + 24 + (power / Math.max(reachThresh, 0.01)) * (shortMaxX - nozX - 24));
    const landY = hitting ? (groundY - 44) : (groundY - 4);
    const ctrlX = 0.5 * (nozX + 12 + landX);
    const ctrlY = Math.min(nozY, landY) - 24 - power * 95;

    targetCtx.save();
    targetCtx.strokeStyle = hitting ? "#38bdf8" : "rgba(56, 189, 248, 0.68)";
    targetCtx.lineWidth = 3.0 + power * 8.5;
    targetCtx.shadowColor = "#38bdf8";
    targetCtx.shadowBlur = hitting ? 15 : 4;
    targetCtx.beginPath();
    targetCtx.moveTo(nozX + 12, nozY - 4);
    targetCtx.quadraticCurveTo(ctrlX, ctrlY, landX, landY);
    targetCtx.stroke();
    targetCtx.restore();

    for (let k = 0; k < 12; k++) {
      const t = ((k / 12) + (animTick * 0.055)) % 1.0;
      const x0 = nozX + 12, y0 = nozY - 4;
      const px = (1 - t) * (1 - t) * x0 + 2 * (1 - t) * t * ctrlX + t * t * landX;
      const py = (1 - t) * (1 - t) * y0 + 2 * (1 - t) * t * ctrlY + t * t * landY;
      targetCtx.fillStyle = "#e0f2fe";
      targetCtx.beginPath();
      targetCtx.arc(px, py + Math.sin(k + animTick * 0.35) * 2.2, 2.0 + power * 2.2, 0, Math.PI * 2);
      targetCtx.fill();
    }

    // Top-left HUD
    targetCtx.fillStyle = "#facc15"; targetCtx.font = "700 12px sans-serif";
    targetCtx.fillText(`Sunflower Growth: ${Math.round(growth * 100)}%`, 14, 24);
    targetCtx.fillStyle = "#38bdf8"; targetCtx.font = "600 11.5px sans-serif";
    const flowNow = hitting ? (power * 1.8).toFixed(1) : "0.0";
    targetCtx.fillText(`Pressure: ${Math.round(power * 100)}% | Flow: ${flowNow} L/s`, 14, 42);
    targetCtx.fillStyle = "#94a3b8"; targetCtx.font = "11px sans-serif";
    targetCtx.fillText(`Water Delivered: ${waterHistory[idx].toFixed(0)} L`, 14, 59);

    if (growth >= 0.999) {
      const winSec = plantWinIdx >= 0 ? s.t_sec[plantWinIdx].toFixed(0) : s.t_sec[idx].toFixed(0);
      drawCongratsOverlay(
        targetCtx, W, H,
        "SUNFLOWER IN FULL BLOOM!",
        "You grew a full sunflower with Motor Imagery!",
        `Time: ${winSec} s  |  Total Water: ${waterHistory[idx].toFixed(0)} L`
      );
    }
  }
}

function drawArcherScene() {
  const W = targetCtx.canvas.width, H = targetCtx.canvas.height;
  const ah = archerHistory[idx];
  const groundY = H - 54;
  const maxMeters = 150;
  const startX = 68;
  const rangeW = W - startX - 24;
  const mToX = (m) => startX + (Math.min(maxMeters, Math.max(0, m)) / maxMeters) * rangeW;

  targetCtx.clearRect(0, 0, W, H);

  // Dusk archery range sky
  const bg = targetCtx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, "#0b132b");
  bg.addColorStop(0.65, "#1c2541");
  bg.addColorStop(1, "#1e293b");
  targetCtx.fillStyle = bg;
  targetCtx.fillRect(0, 0, W, H);

  // Distant hills
  targetCtx.fillStyle = "#142634";
  targetCtx.beginPath();
  targetCtx.moveTo(0, groundY);
  targetCtx.quadraticCurveTo(W * 0.3, groundY - 46, W * 0.62, groundY - 18);
  targetCtx.quadraticCurveTo(W * 0.85, groundY - 42, W, groundY - 12);
  targetCtx.lineTo(W, groundY);
  targetCtx.closePath();
  targetCtx.fill();

  // Grassy range field
  targetCtx.fillStyle = "#143528";
  targetCtx.fillRect(0, groundY, W, H - groundY);
  targetCtx.strokeStyle = "#22c55e";
  targetCtx.lineWidth = 1.5;
  targetCtx.beginPath(); targetCtx.moveTo(0, groundY); targetCtx.lineTo(W, groundY); targetCtx.stroke();

  // Distance markers (25m, 50m, 75m, 100m, 125m, 150m)
  targetCtx.fillStyle = "#94a3b8";
  targetCtx.font = "10px sans-serif";
  targetCtx.textAlign = "center";
  for (let dist = 25; dist <= 150; dist += 25) {
    const mx = mToX(dist);
    targetCtx.strokeStyle = "rgba(148,163,184,0.35)";
    targetCtx.beginPath(); targetCtx.moveTo(mx, groundY); targetCtx.lineTo(mx, groundY + 8); targetCtx.stroke();
    targetCtx.fillText(`${dist}m`, mx, groundY + 20);
  }
  targetCtx.textAlign = "left";

  // Personal Best (PB) Gold Flag on the range!
  if (ah.pbDist > 0) {
    const pbX = mToX(ah.pbDist);
    targetCtx.strokeStyle = "#facc15";
    targetCtx.lineWidth = 2;
    targetCtx.beginPath(); targetCtx.moveTo(pbX, groundY); targetCtx.lineTo(pbX, groundY - 38); targetCtx.stroke();
    targetCtx.fillStyle = "#facc15";
    targetCtx.beginPath();
    targetCtx.moveTo(pbX, groundY - 38);
    targetCtx.lineTo(pbX + 22, groundY - 31);
    targetCtx.lineTo(pbX, groundY - 24);
    targetCtx.closePath();
    targetCtx.fill();
    targetCtx.fillStyle = "#facc15";
    targetCtx.font = "700 10px sans-serif";
    targetCtx.fillText(`PB ${ah.pbDist}m`, pbX - 14, groundY - 44);
  }

  // Draw Archer silhouette on left
  const ax = 44, ay = groundY;
  const drawPull = ah.state === "drawing" ? ah.draw : 0.0;
  const chargeNorm = Math.min(1.0, ah.charge / 14.0);

  // Body & legs
  targetCtx.strokeStyle = "#e2e8f0";
  targetCtx.lineWidth = 4;
  targetCtx.lineCap = "round";
  targetCtx.beginPath();
  targetCtx.moveTo(ax - 8, ay); targetCtx.lineTo(ax, ay - 26); targetCtx.lineTo(ax + 10, ay); // legs
  targetCtx.moveTo(ax, ay - 26); targetCtx.lineTo(ax, ay - 52); // torso
  targetCtx.stroke();
  // Head
  targetCtx.fillStyle = "#e2e8f0";
  targetCtx.beginPath(); targetCtx.arc(ax, ay - 60, 7, 0, Math.PI * 2); targetCtx.fill();

  // Bow & Arms angled slightly up (~28 deg)
  const bowX = ax + 22, bowY = ay - 50;
  const pullBack = 4 + drawPull * 22;
  // Front arm holding bow
  targetCtx.strokeStyle = "#cbd5e1"; targetCtx.lineWidth = 3.2;
  targetCtx.beginPath(); targetCtx.moveTo(ax, ay - 48); targetCtx.lineTo(bowX, bowY); targetCtx.stroke();
  // Rear arm pulling bowstring back
  targetCtx.beginPath(); targetCtx.moveTo(ax, ay - 48); targetCtx.lineTo(bowX - pullBack, bowY + 4); targetCtx.stroke();

  // Curved wooden bow (flexes more as drawPull increases!)
  const bowFlex = drawPull * 7;
  targetCtx.save();
  targetCtx.strokeStyle = chargeNorm > 0.5 ? "#f59e0b" : "#d97706";
  targetCtx.lineWidth = 3.5;
  if (ah.state === "drawing") {
    targetCtx.shadowColor = "#facc15";
    targetCtx.shadowBlur = 12 * chargeNorm;
  }
  targetCtx.beginPath();
  targetCtx.moveTo(bowX - 6 - bowFlex, bowY - 22);
  targetCtx.quadraticCurveTo(bowX + 12, bowY - 4, bowX + 2 - bowFlex, bowY + 20);
  targetCtx.stroke();
  targetCtx.restore();

  // Bowstring pulled back by rear hand
  targetCtx.strokeStyle = "#94a3b8";
  targetCtx.lineWidth = 1.4;
  targetCtx.beginPath();
  targetCtx.moveTo(bowX - 6 - bowFlex, bowY - 22);
  targetCtx.lineTo(bowX - pullBack, bowY + 4);
  targetCtx.lineTo(bowX + 2 - bowFlex, bowY + 20);
  targetCtx.stroke();

  // Arrow nocked on bow while drawing!
  if (ah.state === "drawing") {
    targetCtx.strokeStyle = "#38bdf8";
    targetCtx.lineWidth = 2.4;
    targetCtx.beginPath();
    targetCtx.moveTo(bowX - pullBack, bowY + 4);
    targetCtx.lineTo(bowX + 22 - pullBack * 0.4, bowY - 10);
    targetCtx.stroke();
    // Glowing arrowhead
    targetCtx.fillStyle = "#34d399";
    targetCtx.beginPath();
    targetCtx.arc(bowX + 22 - pullBack * 0.4, bowY - 10, 3.5, 0, Math.PI * 2);
    targetCtx.fill();

    // Charge meter bar above archer
    const barW = 130, barH = 10;
    targetCtx.fillStyle = "#0f172a";
    targetCtx.fillRect(14, 72, barW, barH);
    targetCtx.fillStyle = chargeNorm > 0.6 ? "#34d399" : "#38bdf8";
    targetCtx.fillRect(14, 72, barW * chargeNorm, barH);
    targetCtx.strokeStyle = "#475569";
    targetCtx.strokeRect(14, 72, barW, barH);
    targetCtx.fillStyle = "#e2e8f0"; targetCtx.font = "600 10.5px sans-serif";
    targetCtx.fillText(`Bow Charge (Power × Time): ${Math.round(chargeNorm * 100)}%`, 14, 67);
  }

  // Arrow in flight OR planted in the ground after release!
  if (ah.lastDist > 0) {
    const landX = mToX(ah.lastDist);
    const arcPeakY = Math.max(36, groundY - 45 - (ah.lastDist / maxMeters) * 185);
    const ctrlX = 0.5 * (bowX + landX);

    // Faint flight trajectory arc
    targetCtx.strokeStyle = ah.newPb ? "rgba(250,204,21,0.55)" : "rgba(56,189,248,0.40)";
    targetCtx.setLineDash([5, 5]);
    targetCtx.lineWidth = 1.8;
    targetCtx.beginPath();
    targetCtx.moveTo(bowX + 6, bowY - 4);
    targetCtx.quadraticCurveTo(ctrlX, arcPeakY, landX, groundY - 2);
    targetCtx.stroke();
    targetCtx.setLineDash([]);

    if (ah.state === "flying" && ah.flightStep <= 2) {
      // Animated arrow soaring along the parabola!
      const t = Math.min(1.0, (ah.flightStep * 0.38) + ((animTick % 16) / 42));
      const x0 = bowX + 6, y0 = bowY - 4;
      const px = (1 - t) * (1 - t) * x0 + 2 * (1 - t) * t * ctrlX + t * t * landX;
      const py = (1 - t) * (1 - t) * y0 + 2 * (1 - t) * t * arcPeakY + t * t * (groundY - 2);
      const dx = 2 * (1 - t) * (ctrlX - x0) + 2 * t * (landX - ctrlX);
      const dy = 2 * (1 - t) * (arcPeakY - y0) + 2 * t * (groundY - 2 - arcPeakY);
      const ang = Math.atan2(dy, dx);
      targetCtx.save();
      targetCtx.translate(px, py);
      targetCtx.rotate(ang);
      targetCtx.strokeStyle = "#facc15"; targetCtx.lineWidth = 2.6;
      targetCtx.beginPath(); targetCtx.moveTo(-16, 0); targetCtx.lineTo(8, 0); targetCtx.stroke();
      targetCtx.fillStyle = "#34d399";
      targetCtx.beginPath(); targetCtx.moveTo(12, 0); targetCtx.lineTo(5, -4); targetCtx.lineTo(5, 4); targetCtx.closePath(); targetCtx.fill();
      targetCtx.restore();
    } else {
      // Arrow planted into the turf at landX!
      targetCtx.strokeStyle = ah.newPb ? "#facc15" : "#38bdf8";
      targetCtx.lineWidth = 2.4;
      targetCtx.beginPath();
      targetCtx.moveTo(landX, groundY);
      targetCtx.lineTo(landX - 14, groundY - 18);
      targetCtx.stroke();
      targetCtx.fillStyle = "#e2e8f0";
      targetCtx.font = "700 11px sans-serif";
      targetCtx.fillText(`${ah.lastDist}m`, landX - 12, groundY - 22);
    }
  }

  // Top-left HUD
  targetCtx.fillStyle = "#facc15"; targetCtx.font = "700 12.5px sans-serif";
  targetCtx.fillText(`Personal Best: ${ah.pbDist > 0 ? ah.pbDist + " m" : "—"}`, 14, 24);
  targetCtx.fillStyle = "#38bdf8"; targetCtx.font = "600 11.5px sans-serif";
  targetCtx.fillText(`Last Shot: ${ah.lastDist > 0 ? ah.lastDist + " m" : "Draw during MI..."}  (Shots: ${ah.shots})`, 14, 42);

  if (ah.newPb && ah.state === "flying") {
    targetCtx.save();
    targetCtx.textAlign = "center";
    targetCtx.fillStyle = "#facc15";
    targetCtx.font = "700 16px sans-serif";
    targetCtx.shadowColor = "#f59e0b";
    targetCtx.shadowBlur = 12;
    targetCtx.fillText(`NEW PERSONAL BEST: ${ah.pbDist} m!`, W / 2, 110);
    targetCtx.restore();
  }
}

function drawHulkScene() {
  const W = targetCtx.canvas.width, H = targetCtx.canvas.height;
  const hh = hulkHistory[idx];
  const groundY = H - 52;
  const wallX = W - 122;

  targetCtx.clearRect(0, 0, W, H);

  // Screen shake when punching hard or smashing through!
  let shakeX = 0, shakeY = 0;
  if (hh.state === "smashed") {
    shakeX = Math.sin(animTick * 1.9) * 8;
    shakeY = Math.cos(animTick * 2.1) * 6;
  } else if (hh.state === "punching" && hh.punchPower > 0.35) {
    const pCycle = Math.sin(animTick * (0.28 + hh.punchPower * 0.25));
    if (pCycle > 0.72) {
      shakeX = (Math.random() - 0.5) * 7 * hh.punchPower;
      shakeY = (Math.random() - 0.5) * 5 * hh.punchPower;
    }
  }

  targetCtx.save();
  targetCtx.translate(shakeX, shakeY);

  // Industrial building interior backdrop
  const bg = targetCtx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, "#111827");
  bg.addColorStop(1, "#1f2937");
  targetCtx.fillStyle = bg;
  targetCtx.fillRect(-12, -12, W + 24, H + 24);

  // Ceiling pipes & corridor pillars (scroll when running!)
  const scrollOff = (hh.state === "running") ? (animTick * 7) % 90 : 0;
  targetCtx.fillStyle = "#162032";
  for (let px = -scrollOff; px < W + 90; px += 90) {
    targetCtx.fillRect(px, 28, 16, groundY - 28);
  }
  targetCtx.fillStyle = "#0f172a";
  targetCtx.fillRect(-12, 0, W + 24, 30);

  // Concrete floor
  targetCtx.fillStyle = "#334155";
  targetCtx.fillRect(-12, groundY, W + 24, H - groundY + 14);
  targetCtx.strokeStyle = "#475569";
  targetCtx.lineWidth = 2;
  targetCtx.beginPath(); targetCtx.moveTo(-12, groundY); targetCtx.lineTo(W + 12, groundY); targetCtx.stroke();

  // Draw Brick Wall (unless just smashed -> exploding debris!)
  const wallTop = 44;
  const wallH = groundY - wallTop;
  const wallW = 52;
  const dmgFrac = 1.0 - hh.wallHp / 100.0;

  if (hh.state === "smashed" || hh.state === "running") {
    // Exploding brick debris flying to the right!
    for (let b = 0; b < 14; b++) {
      const flyT = (animTick % 28) / 28;
      const bx = wallX + 10 + flyT * (95 + (b % 4) * 28);
      const by = wallTop + 20 + (b * 17) % (wallH - 30) - Math.sin(flyT * Math.PI) * (30 + (b % 3) * 18);
      targetCtx.save();
      targetCtx.translate(bx, by);
      targetCtx.rotate(flyT * (b % 2 === 0 ? 4 : -4));
      targetCtx.fillStyle = b % 2 === 0 ? "#b91c1c" : "#991b1b";
      targetCtx.fillRect(-9, -5, 18, 10);
      targetCtx.restore();
    }
    // Big SMASH! comic burst
    targetCtx.save();
    targetCtx.textAlign = "center";
    targetCtx.fillStyle = "#facc15";
    targetCtx.font = "900 22px sans-serif";
    targetCtx.shadowColor = "#f97316";
    targetCtx.shadowBlur = 14;
    targetCtx.fillText("SMASH!!", wallX + 12, 115);
    targetCtx.restore();
  } else {
    // Solid brick wall with progressive cracks!
    targetCtx.fillStyle = "#991b1b";
    targetCtx.fillRect(wallX, wallTop, wallW, wallH);
    targetCtx.strokeStyle = "#450a0a";
    targetCtx.lineWidth = 1.4;
    // Brick mortar lines
    for (let row = 0; row < 12; row++) {
      const ry = wallTop + row * (wallH / 12);
      targetCtx.beginPath(); targetCtx.moveTo(wallX, ry); targetCtx.lineTo(wallX + wallW, ry); targetCtx.stroke();
      const stagger = (row % 2) * 14;
      for (let bx = wallX + 12 + stagger; bx < wallX + wallW; bx += 26) {
        targetCtx.beginPath(); targetCtx.moveTo(bx, ry); targetCtx.lineTo(bx, ry + wallH / 12); targetCtx.stroke();
      }
    }
    // Progressive dark cracks spreading from impact center as wallHp drops!
    if (dmgFrac > 0.08) {
      const impY = groundY - 76;
      targetCtx.strokeStyle = "#0b1120";
      targetCtx.lineWidth = 2.0 + dmgFrac * 2.5;
      const nCracks = Math.min(7, Math.ceil(dmgFrac * 7));
      const crackDirs = [
        [22, -26], [38, -10], [44, 18], [28, 42], [18, -58], [46, -42], [35, 68]
      ];
      for (let c = 0; c < nCracks; c++) {
        const [dx, dy] = crackDirs[c];
        const reach = Math.min(1.0, dmgFrac * 1.25);
        targetCtx.beginPath();
        targetCtx.moveTo(wallX + 2, impY);
        targetCtx.lineTo(wallX + 2 + dx * 0.5 * reach, impY + dy * 0.45 * reach + (c % 2 ? 6 : -6));
        targetCtx.lineTo(wallX + 2 + dx * reach, impY + dy * reach);
        targetCtx.stroke();
      }
      // Crumbling dust chunks falling when heavily damaged
      if (dmgFrac > 0.4) {
        for (let d = 0; d < 5; d++) {
          const dy = (animTick * 2.2 + d * 24) % 75;
          targetCtx.fillStyle = "#7f1d1d";
          targetCtx.fillRect(wallX - 6 - (d % 3) * 5, impY + dy, 6, 5);
        }
      }
    }
    // Wall HP bar right above the wall
    targetCtx.fillStyle = "#0f172a";
    targetCtx.fillRect(wallX - 8, wallTop - 16, wallW + 16, 9);
    targetCtx.fillStyle = hh.wallHp > 50 ? "#ef4444" : (hh.wallHp > 20 ? "#f59e0b" : "#34d399");
    targetCtx.fillRect(wallX - 8, wallTop - 16, (wallW + 16) * (hh.wallHp / 100.0), 9);
    targetCtx.strokeStyle = "#475569";
    targetCtx.strokeRect(wallX - 8, wallTop - 16, wallW + 16, 9);
  }

  // Draw Hulk! (Big muscular green hero + purple shorts)
  const punchCycle = hh.state === "punching" ? Math.max(0, Math.sin(animTick * (0.28 + hh.punchPower * 0.25))) : 0;
  const runBob = hh.state === "running" ? Math.abs(Math.sin(animTick * 0.45)) * 10 : 0;
  const hx = hh.state === "running" ? (wallX - 90 + (animTick % 24) * 2) : (wallX - 66);
  const hy = groundY - runBob;

  // Muscular Legs (green) + Purple shorts!
  targetCtx.fillStyle = "#15803d";
  targetCtx.fillRect(hx - 20, hy - 34, 15, 34);
  targetCtx.fillRect(hx + 5, hy - 34, 15, 34);
  targetCtx.fillStyle = "#7e22ce"; // Iconic purple shorts
  targetCtx.fillRect(hx - 23, hy - 54, 46, 24);

  // Huge Green Torso & Shoulders
  targetCtx.fillStyle = "#16a34a";
  targetCtx.beginPath();
  targetCtx.roundRect(hx - 28, hy - 108, 56, 58, 12);
  targetCtx.fill();

  // Head + Dark Hair
  targetCtx.fillStyle = "#22c55e";
  targetCtx.beginPath(); targetCtx.arc(hx + 2, hy - 122, 16, 0, Math.PI * 2); targetCtx.fill();
  targetCtx.fillStyle = "#0f172a";
  targetCtx.beginPath(); targetCtx.arc(hx, hy - 128, 14, Math.PI, Math.PI * 2); targetCtx.fill();
  // Fierce eyes
  targetCtx.fillStyle = "#e2e8f0";
  targetCtx.fillRect(hx + 6, hy - 125, 6, 3);

  // Punching Arm! Extends all the way into the brick wall proportional to punchPower!
  const fistExt = hh.state === "punching" ? (18 + punchCycle * (36 + hh.punchPower * 18)) : 14;
  const fistX = hx + 16 + fistExt;
  const fistY = hy - 82 - punchCycle * 6;
  targetCtx.strokeStyle = "#22c55e";
  targetCtx.lineWidth = 17;
  targetCtx.lineCap = "round";
  targetCtx.beginPath();
  targetCtx.moveTo(hx + 12, hy - 88);
  targetCtx.lineTo(fistX, fistY);
  targetCtx.stroke();

  // Giant Fist
  targetCtx.fillStyle = "#4ade80";
  targetCtx.beginPath();
  targetCtx.arc(fistX + 4, fistY, 12 + hh.punchPower * 4, 0, Math.PI * 2);
  targetCtx.fill();

  // Impact Shockwave Ring when fist connects with the wall!
  if (hh.state === "punching" && punchCycle > 0.72 && hh.punchPower > 0.20) {
    targetCtx.save();
    targetCtx.strokeStyle = hh.punchPower > 0.65 ? "#facc15" : "#38bdf8";
    targetCtx.lineWidth = 3;
    targetCtx.beginPath();
    targetCtx.arc(wallX, fistY, 12 + hh.punchPower * 24, 0, Math.PI * 2);
    targetCtx.stroke();
    targetCtx.restore();
  }

  targetCtx.restore();

  // Top-left HUD
  targetCtx.fillStyle = "#4ade80"; targetCtx.font = "700 13px sans-serif";
  targetCtx.fillText(`Walls Smashed: ${hh.wallsSmashed}`, 14, 24);
  targetCtx.fillStyle = "#f97316"; targetCtx.font = "600 11.5px sans-serif";
  targetCtx.fillText(`Current Wall HP: ${Math.round(hh.wallHp)}%`, 14, 42);
  targetCtx.fillStyle = "#38bdf8"; targetCtx.font = "600 11px sans-serif";
  const pTxt = hh.state === "punching" ? `Punch Power: ${Math.round(hh.punchPower * 100)}%` : "Rest (Wall HP Saved!)";
  targetCtx.fillText(pTxt, 14, 59);
}

function drawTarget() {
  const scMode = sceneSel.value;
  if (scMode === "hulk") {
    drawHulkScene();
    return;
  }
  if (scMode === "archer") {
    drawArcherScene();
    return;
  }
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
  if (scMode === "hulk") {
    fTitle.textContent = "3. Hulk Neurofeedback — Smash Through the Walls";
    const hh = hulkHistory[idx];
    if (hh.state === "smashed" || hh.state === "running") {
      db.textContent = `WALL SMASHED! (Total: ${hh.wallsSmashed})`;
      db.className = "badge trans";
    } else if (hh.state === "punching") {
      db.textContent = `PUNCHING! (${Math.round(hh.punchPower * 100)}% Force)`;
      db.className = "badge mi";
    } else {
      db.textContent = `Resting — Wall HP Saved (${Math.round(hh.wallHp)}%)`;
      db.className = "badge rest";
    }
  } else if (scMode === "archer") {
    fTitle.textContent = "3. Archer Neurofeedback — Draw & Shoot (Personal Best)";
    const ah = archerHistory[idx];
    if (ah.state === "drawing") {
      db.textContent = `DRAWING BOW (${Math.round(ah.draw * 100)}% Pull)`;
      db.className = "badge mi";
    } else if (ah.state === "flying") {
      db.textContent = ah.newPb ? `NEW PB: ${ah.pbDist} m!` : `LOOSE! Shot: ${ah.lastDist} m`;
      db.className = "badge trans";
    } else {
      db.textContent = `Resting (PB: ${ah.pbDist} m)`;
      db.className = "badge rest";
    }
  } else if (scMode === "fire") {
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
    // Pause automatically on game win so user sees the Congratulations screen!
    const scMode = sceneSel.value;
    const wonFire = scMode === "fire" && fireHistory[idx] <= 0.001;
    const wonPlant = scMode === "plant" && plantHistory[idx] >= 0.999;
    if (wonFire || wonPlant) {
      playing = false;
      playBtn.textContent = "Play";
      renderAll();
    } else {
      const stepMs = 450 / parseFloat(speedSel.value);
      if (ts - lastFrame >= stepMs) {
        lastFrame = ts;
        const N = getCur().s.t_sec.length;
        idx = (idx + 1) % N;
        renderAll();
      } else if (scMode !== "crosshair") {
        drawTarget();
      }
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
shiftSlider.addEventListener("input", () => { recomputeDrift(); renderAll(); });
diffSlider.addEventListener("input", () => { updateDifficultyLabel(); recomputeDrift(); renderAll(); });
scrubber.addEventListener("input", () => { idx = parseInt(scrubber.value, 10); renderAll(); });
playBtn.addEventListener("click", () => { playing = !playing; playBtn.textContent = playing ? "Pause" : "Play"; });
resetBtn.addEventListener("click", () => { idx = 0; playing = true; playBtn.textContent = "Pause"; renderAll(); });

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
