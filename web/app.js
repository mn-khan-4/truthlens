/* ═══════════════════════════════════════════════════════════════
   TruthLens – app.js  (No-DB version)
   Auth removed — goes straight to home on load
   ═══════════════════════════════════════════════════════════════ */

"use strict";

// ── View routing ──────────────────────────────────────────────
const VIEWS = ["home","image","audio","result"];
let currentView  = "home";
let previousView = "home";

function showView(name) {
  previousView = currentView;
  currentView  = name;
  VIEWS.forEach(v => {
    const el = document.getElementById("view-" + v);
    if (!el) return;
    el.classList.toggle("active", v === name);
  });
}

// ── Boot: go straight to home ─────────────────────────────────
window.addEventListener("DOMContentLoaded", () => {
  _initDragDrop();
  _initModelPills();
  showView("home");
});

// ── SPA Model pills ───────────────────────────────────────────
let imageModel = "clip_svm";
let audioModel = "mfcc_rf";

function _initModelPills() {
  document.querySelectorAll(".model-pill").forEach(btn => {
    btn.addEventListener("click", () => {
      const group = btn.dataset.group;
      document.querySelectorAll(`[data-group="${group}"]`).forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      if (group === "img-model") imageModel = btn.dataset.value;
      if (group === "aud-model") audioModel = btn.dataset.value;
    });
  });
}

// ── Drag & Drop / Upload zones ────────────────────────────────
function _initDragDrop() {
  _setupZone("image-drop-zone", "image-file-input", handleImageFile);
  _setupZone("audio-drop-zone", "audio-file-input", handleAudioFile);
}

function _setupZone(zoneId, inputId, handler) {
  const zone  = document.getElementById(zoneId);
  const input = document.getElementById(inputId);
  if (!zone || !input) return;

  zone.addEventListener("click", () => input.click());
  zone.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") input.click(); });
  input.addEventListener("change", () => { if (input.files[0]) handler(input.files[0]); });

  zone.addEventListener("dragover",  e => { e.preventDefault(); zone.classList.add("drag-over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
  zone.addEventListener("drop", e => {
    e.preventDefault();
    zone.classList.remove("drag-over");
    const f = e.dataTransfer.files[0];
    if (f) handler(f);
  });
}

// ── Image file handling ───────────────────────────────────────
let imageFile = null;

function handleImageFile(file) {
  const allowed = ["image/jpeg","image/png","image/webp","image/bmp"];
  if (!allowed.includes(file.type)) {
    alert("Please select a JPG, PNG, WEBP or BMP image.");
    return;
  }
  imageFile = file;

  const reader = new FileReader();
  reader.onload = e => {
    const preview = document.getElementById("image-preview");
    preview.src = e.target.result;
    preview.classList.add("visible");
    document.getElementById("image-placeholder").hidden = true;
  };
  reader.readAsDataURL(file);

  const info = document.getElementById("image-file-info");
  document.getElementById("image-fname").textContent = file.name;
  document.getElementById("image-fsize").textContent = fmtSize(file.size);
  info.hidden = false;

  document.getElementById("image-analyze-btn").disabled = false;
}

// ── Audio file handling ───────────────────────────────────────
let audioFile = null;

function handleAudioFile(file) {
  const allowed = ["audio/wav","audio/mpeg","audio/flac","audio/ogg","audio/mp4","audio/x-m4a"];
  if (!allowed.some(t => file.type === t || file.name.toLowerCase().endsWith(t.split("/")[1]))) {
    alert("Please select a WAV, MP3, FLAC, OGG or M4A audio file.");
    return;
  }
  audioFile = file;

  document.getElementById("audio-placeholder").hidden = true;
  const wrap = document.getElementById("waveform-wrap");
  wrap.hidden = false;
  document.getElementById("waveform-filename").textContent = file.name;

  _drawWaveform(file);

  const info = document.getElementById("audio-file-info");
  document.getElementById("audio-fname").textContent = file.name;
  document.getElementById("audio-fsize").textContent = fmtSize(file.size);
  info.hidden = false;

  document.getElementById("audio-analyze-btn").disabled = false;
}

function _drawWaveform(file) {
  const canvas = document.getElementById("waveform-canvas");
  const ctx    = canvas.getContext("2d");
  canvas.width  = canvas.offsetWidth  || 300;
  canvas.height = canvas.offsetHeight || 72;

  const reader = new FileReader();
  reader.onload = async e => {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const actx = new AudioCtx();
      const buf  = await actx.decodeAudioData(e.target.result);
      const data = buf.getChannelData(0);
      _paintWave(ctx, canvas, data);
    } catch {
      _paintFallbackWave(ctx, canvas);
    }
  };
  reader.readAsArrayBuffer(file);
}

function _paintWave(ctx, canvas, data) {
  const { width: W, height: H } = canvas;
  const step = Math.ceil(data.length / W);
  const half = H / 2;
  ctx.clearRect(0, 0, W, H);
  const grad = ctx.createLinearGradient(0, 0, W, 0);
  grad.addColorStop(0,   "#8b5cf6");
  grad.addColorStop(0.5, "#3b82f6");
  grad.addColorStop(1,   "#06b6d4");
  ctx.fillStyle = grad;
  for (let i = 0; i < W; i++) {
    let min = 1, max = -1;
    for (let j = 0; j < step; j++) {
      const v = data[i * step + j] || 0;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    ctx.fillRect(i, (1 + min) * half, 1, Math.max(1, (max - min) * half));
  }
}

function _paintFallbackWave(ctx, canvas) {
  const { width: W, height: H } = canvas;
  const half = H / 2;
  const grad = ctx.createLinearGradient(0, 0, W, 0);
  grad.addColorStop(0, "#8b5cf6");
  grad.addColorStop(1, "#06b6d4");
  ctx.strokeStyle = grad;
  ctx.lineWidth   = 1.5;
  ctx.beginPath();
  for (let x = 0; x < W; x++) {
    const y = half + Math.sin(x * 0.06) * (half * 0.6) * Math.random();
    x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }
  ctx.stroke();
}

// ── Analyze ───────────────────────────────────────────────────
let analyzing = false;

async function analyzeImage() {
  if (!imageFile || analyzing) return;
  analyzing = true;
  _startProgress("image-progress", "image-progress-fill", "image-progress-label");
  showView("result");
  _resetResult();

  try {
    const fd = new FormData();
    fd.append("file",  imageFile);
    fd.append("model", imageModel);
    const res  = await fetch("/detect/image", { method: "POST", body: fd });
    const data = await res.json();
    _showResult(data);
  } catch (err) {
    _showResult({ verdict: "error", confidence: 0, model: imageModel, error: err.message, features: {} });
  } finally {
    analyzing = false;
    _stopProgress("image-progress");
  }
}

async function analyzeAudio() {
  if (!audioFile || analyzing) return;
  analyzing = true;
  _startProgress("audio-progress", "audio-progress-fill", "audio-progress-label");
  showView("result");
  _resetResult();

  try {
    const fd = new FormData();
    fd.append("file",  audioFile);
    fd.append("model", audioModel);
    const res  = await fetch("/detect/audio", { method: "POST", body: fd });
    const data = await res.json();
    _showResult(data);
  } catch (err) {
    _showResult({ verdict: "error", confidence: 0, model: audioModel, error: err.message, features: {} });
  } finally {
    analyzing = false;
    _stopProgress("audio-progress");
  }
}

// ── Result rendering ──────────────────────────────────────────
function _resetResult() {
  const card = document.getElementById("verdict-card");
  card.className = "verdict-card";
  document.getElementById("verdict-icon").textContent     = "⏳";
  document.getElementById("verdict-label").textContent    = "ANALYZING…";
  document.getElementById("verdict-sublabel").textContent = "Please wait";
  document.getElementById("confidence-pct").textContent   = "0%";
  document.getElementById("confidence-desc").textContent  = "Calculating…";
  document.getElementById("confidence-model").textContent = "—";
  document.getElementById("features-list").innerHTML      = "";
  const ring = document.getElementById("confidence-ring-fill");
  ring.style.strokeDashoffset = "314.16";
}

const VERDICT_CFG = {
  real:         { cls: "verdict--real",      icon: "✅", label: "AUTHENTIC",    sub: "No AI generation markers detected" },
  ai_generated: { cls: "verdict--ai",        icon: "🤖", label: "AI GENERATED", sub: "Synthetic origin markers detected" },
  uncertain:    { cls: "verdict--uncertain", icon: "⚠️", label: "UNCERTAIN",    sub: "Low confidence — mixed signals" },
  error:        { cls: "verdict--error",     icon: "❌", label: "ERROR",        sub: "Analysis could not be completed"  },
};

function _showResult(data) {
  const cfg = VERDICT_CFG[data.verdict] || VERDICT_CFG.error;
  const pct = Math.round((data.confidence || 0) * 100);

  const card = document.getElementById("verdict-card");
  card.classList.add(cfg.cls);
  document.getElementById("verdict-icon").textContent     = cfg.icon;
  document.getElementById("verdict-label").textContent    = cfg.label;
  document.getElementById("verdict-sublabel").textContent = data.error ? data.error : cfg.sub;
  document.getElementById("confidence-desc").textContent  = `${pct}% confidence score`;
  document.getElementById("confidence-model").textContent = `Model: ${data.model || "—"}`;

  animateCounter("confidence-pct", 0, pct, 1100, v => v + "%");

  const circumference = 314.16;
  const ring = document.getElementById("confidence-ring-fill");
  ring.style.stroke = data.verdict === "real" ? "#10b981"
                    : data.verdict === "ai_generated" ? "#ef4444"
                    : data.verdict === "uncertain"     ? "#f59e0b"
                    : "#4a6080";
  setTimeout(() => {
    ring.style.strokeDashoffset = String(circumference - (pct / 100) * circumference);
  }, 80);

  const list = document.getElementById("features-list");
  list.innerHTML = "";
  if (data.features && Object.keys(data.features).length) {
    Object.entries(data.features).forEach(([label, val]) => {
      const pctF  = Math.round((+val || 0) * 100);
      const color = pctF >= 70 ? "red" : pctF >= 40 ? "amber" : "green";
      const row   = document.createElement("div");
      row.className = "feature-row";
      row.innerHTML = `
        <span class="feature-row__label">${escHtml(label)}</span>
        <div class="feature-row__bar-wrap">
          <div class="feature-row__bar bar--${color}" style="width:0%"></div>
        </div>
        <span class="feature-row__pct pct--${color}">${pctF}%</span>
      `;
      list.appendChild(row);
      requestAnimationFrame(() => {
        setTimeout(() => { row.querySelector(".feature-row__bar").style.width = pctF + "%"; }, 80);
      });
    });
  }
}

function goBackFromResult() { showView(previousView === "result" ? "home" : previousView); }
function scanAnother()      { showView(previousView === "audio"  ? "audio" : "image"); }

async function copyResult() {
  const label = document.getElementById("verdict-label").textContent;
  const pct   = document.getElementById("confidence-pct").textContent;
  const model = document.getElementById("confidence-model").textContent;
  const text  = `TruthLens Result\n${label}\nConfidence: ${pct}\n${model}`;
  try {
    await navigator.clipboard.writeText(text);
    const btn = document.getElementById("copy-btn");
    btn.textContent = "Copied!";
    setTimeout(() => btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg> Copy Result`, 2000);
  } catch { alert(text); }
}

// ── Progress bar ──────────────────────────────────────────────
let _progressTimer = null;

function _startProgress(wrapId, fillId, labelId) {
  const wrap  = document.getElementById(wrapId);
  const fill  = document.getElementById(fillId);
  const label = document.getElementById(labelId);
  if (!wrap) return;
  wrap.hidden = false;
  fill.style.width = "0%";
  const steps = ["Loading model…","Extracting features…","Running inference…","Finalizing…"];
  let i = 0, pct = 0;
  _progressTimer = setInterval(() => {
    pct = Math.min(pct + Math.random() * 8, 90);
    fill.style.width = pct + "%";
    if (i < steps.length) label.textContent = steps[i++];
  }, 600);
}

function _stopProgress(wrapId) {
  clearInterval(_progressTimer);
  const wrap = document.getElementById(wrapId);
  if (wrap) wrap.hidden = true;
}

// ── Utilities ─────────────────────────────────────────────────
function fmtSize(bytes) {
  if (bytes < 1024)      return bytes + " B";
  if (bytes < 1024*1024) return (bytes/1024).toFixed(1) + " KB";
  return (bytes/1024/1024).toFixed(1) + " MB";
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function animateCounter(id, from, to, duration, format) {
  const el = document.getElementById(id);
  if (!el) return;
  const start = performance.now();
  const tick  = now => {
    const t    = Math.min((now - start) / duration, 1);
    const ease = 1 - Math.pow(1 - t, 3);
    el.textContent = (format || (v => v))(Math.round(from + (to - from) * ease));
    if (t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}
