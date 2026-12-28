"""Interactive 3D WebGL & Plotly Frontend for SkyGuard AI (unslop-refined Ink Observatory UI)."""

from __future__ import annotations

OPERATOR_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SkyGuard AI — MoES / IMD AWS Quality Control</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet" />
<script defer src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<script defer src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<style>
  :root {
    /* Ink dark neutral ramp (unslop direction: night-shift meteorological observatory) */
    --bg-deep: #07080d;
    --bg: #0b0d14;
    --surface: #11141c;
    --raised: #1a1e28;
    --border: rgba(238, 240, 245, 0.08);
    --border-strong: rgba(238, 240, 245, 0.16);
    --text: #eef0f5;
    --text-2: #a3a9b8;
    --muted: #7a8296;

    /* Clear-sky cobalt accent + toned semantic states */
    --accent: #38bdf8;
    --accent-dim: rgba(56, 189, 248, 0.14);
    --btn-primary-bg: #eef0f5;
    --btn-primary-text: #0b0d14;
    --ok: #4cc38a;
    --warn: #eab308;
    --high: #f97316;
    --bad: #e5484d;

    --radius-panel: 16px;
    --radius-card: 12px;
    --radius-ctrl: 8px;
    --radius-tag: 6px;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
    --font-sans: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
    --font-mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    min-height: 100%;
    font-family: var(--font-sans);
    font-size: 14px;
    line-height: 20px;
    font-weight: 400;
    color: var(--text);
    background-color: var(--bg);
    overflow-x: hidden;
    -webkit-font-smoothing: antialiased;
  }
  .mono {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
  }
  .num { font-variant-numeric: tabular-nums; }

  /* Preloader */
  #preloader {
    position: fixed;
    inset: 0;
    z-index: 9999;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 16px;
    background-color: var(--bg-deep);
    transition: opacity 320ms var(--ease), visibility 320ms var(--ease);
  }
  #preloader.is-hidden {
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
  }
  .boot-mark {
    width: 48px;
    height: 48px;
    border-radius: var(--radius-card);
    background-color: var(--surface);
    border: 1px solid var(--border-strong);
    display: grid;
    place-items: center;
    color: var(--accent);
  }
  .boot-title {
    font-size: 16px;
    font-weight: 500;
    color: var(--text);
  }
  .boot-status {
    font-size: 12px;
    line-height: 16px;
    color: var(--muted);
    min-height: 16px;
  }
  .boot-bar {
    width: 224px;
    height: 4px;
    background-color: var(--raised);
    border-radius: 4px;
    overflow: hidden;
  }
  .boot-bar-fill {
    height: 100%;
    width: 20%;
    background-color: var(--accent);
    transition: width 300ms var(--ease);
  }

  /* App Shell */
  .shell {
    max-width: 1440px;
    margin: 0 auto;
    padding: 24px 24px 40px;
    opacity: 0;
    transform: translateY(8px);
    transition: opacity 320ms var(--ease), transform 320ms var(--ease);
  }
  .shell.is-ready {
    opacity: 1;
    transform: translateY(0);
  }

  /* Top Header */
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 16px;
    padding-bottom: 16px;
    margin-bottom: 16px;
    border-bottom: 1px solid var(--border);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .brand-mark {
    width: 36px;
    height: 36px;
    border-radius: var(--radius-ctrl);
    background-color: var(--raised);
    border: 1px solid var(--border-strong);
    display: grid;
    place-items: center;
    color: var(--accent);
    flex-shrink: 0;
  }
  h1 {
    margin: 0;
    font-size: 18px;
    line-height: 24px;
    font-weight: 500;
    letter-spacing: -0.01em;
    color: var(--text);
  }
  .sub {
    color: var(--text-2);
    font-size: 13px;
    line-height: 18px;
    margin-top: 2px;
  }
  .meta-text {
    color: var(--muted);
    font-size: 12px;
    line-height: 16px;
  }

  /* Navigation Tabs */
  .tabs {
    display: flex;
    gap: 4px;
    flex-wrap: wrap;
    margin-bottom: 20px;
    padding: 4px;
    background-color: var(--bg-deep);
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    width: fit-content;
    max-width: 100%;
  }
  .tab-btn {
    height: 36px;
    padding: 0 14px;
    border-radius: var(--radius-ctrl);
    border: 1px solid transparent;
    background-color: transparent;
    color: var(--text-2);
    font-family: var(--font-sans);
    font-weight: 500;
    font-size: 13px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    transition: background-color 150ms var(--ease), color 150ms var(--ease), border-color 150ms var(--ease);
  }
  .tab-btn:hover {
    color: var(--text);
    background-color: rgba(238, 240, 245, 0.04);
  }
  .tab-btn.active {
    background-color: var(--raised);
    color: var(--text);
    border-color: var(--border-strong);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
  }
  .tab-btn svg, button svg, a.btn svg {
    width: 16px;
    height: 16px;
    flex-shrink: 0;
  }

  .tab-pane { display: none; }
  .tab-pane.active {
    display: block;
    animation: paneEnter 260ms var(--ease) both;
  }

  /* Grid & Cards */
  .row { display: grid; gap: 16px; margin-bottom: 16px; }
  .cols-4 { grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }
  .cols-3 { grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }
  .cols-2 { grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); }
  .cols-hero { grid-template-columns: 1.4fr 1fr; }
  .cols-viz { grid-template-columns: 2fr 1fr; }
  .cols-upload { grid-template-columns: 1.15fr 1fr; }
  @media (max-width: 1020px) {
    .cols-hero, .cols-viz, .cols-upload { grid-template-columns: 1fr; }
  }

  .card {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    padding: 20px;
    transition: border-color 160ms var(--ease);
  }
  .card:hover {
    border-color: var(--border-strong);
  }
  .card h2 {
    margin: 0 0 12px 0;
    font-size: 14px;
    line-height: 20px;
    font-weight: 500;
    color: var(--text);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .kpi-lbl {
    font-size: 12px;
    line-height: 16px;
    color: var(--muted);
    font-weight: 400;
  }
  .kpi-val {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 28px;
    line-height: 32px;
    font-weight: 500;
    letter-spacing: -0.02em;
    margin: 8px 0 4px;
    color: var(--text);
  }

  /* 3D Spatial Viewport */
  .viewport-3d {
    position: relative;
    width: 100%;
    height: 384px;
    border-radius: var(--radius-ctrl);
    overflow: hidden;
    border: 1px solid var(--border);
    background-color: var(--bg-deep);
    cursor: grab;
  }
  .viewport-3d:active { cursor: grabbing; }
  .viewport-3d canvas { display: block; width: 100%; height: 100%; }
  .hud-top {
    position: absolute;
    top: 12px;
    left: 12px;
    right: 12px;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    pointer-events: none;
    gap: 8px;
    flex-wrap: wrap;
  }
  .hud-pill {
    pointer-events: auto;
    background-color: rgba(11, 13, 20, 0.88);
    border: 1px solid var(--border-strong);
    border-radius: var(--radius-tag);
    padding: 4px 10px;
    font-size: 12px;
    line-height: 16px;
    color: var(--text);
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: var(--ok);
    flex-shrink: 0;
  }
  .dot.alert {
    background-color: var(--bad);
    animation: pulseLive 1.4s ease-in-out infinite;
  }
  .hud-bottom {
    position: absolute;
    bottom: 12px;
    left: 12px;
    right: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    pointer-events: none;
    flex-wrap: wrap;
    gap: 8px;
  }
  .hud-legend {
    pointer-events: auto;
    background-color: rgba(11, 13, 20, 0.88);
    border: 1px solid var(--border);
    border-radius: var(--radius-tag);
    padding: 4px 10px;
    font-size: 12px;
    color: var(--muted);
  }

  /* Controls & Inputs */
  .controls, .form-grid {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    align-items: flex-end;
  }
  .field {
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 112px;
    flex: 1;
  }
  label {
    font-size: 12px;
    line-height: 16px;
    color: var(--muted);
  }
  input, select {
    height: 36px;
    padding: 0 12px;
    border-radius: var(--radius-ctrl);
    border: 1px solid var(--border-strong);
    background-color: var(--raised);
    color: var(--text);
    font-family: var(--font-sans);
    font-size: 13px;
    transition: border-color 150ms var(--ease);
  }
  input[type="file"] {
    height: auto;
    padding: 6px 10px;
    font-size: 12px;
  }
  input:focus, select:focus {
    outline: 2px solid var(--accent);
    outline-offset: 1px;
    border-color: var(--accent);
  }

  button, a.btn {
    height: 36px;
    padding: 0 14px;
    border-radius: var(--radius-ctrl);
    border: 1px solid transparent;
    background-color: var(--btn-primary-bg);
    color: var(--btn-primary-text);
    font-family: var(--font-sans);
    font-weight: 500;
    font-size: 13px;
    cursor: pointer;
    text-decoration: none;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    white-space: nowrap;
    transition: background-color 150ms var(--ease), border-color 150ms var(--ease), transform 120ms var(--ease), opacity 150ms var(--ease);
  }
  button:hover, a.btn:hover { opacity: 0.92; }
  button:active, a.btn:active { transform: scale(0.98); }
  button:focus-visible, a.btn:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }
  button.secondary, a.btn.secondary {
    background-color: var(--raised);
    color: var(--text);
    border-color: var(--border-strong);
  }
  button.secondary:hover, a.btn.secondary:hover {
    background-color: #232836;
    opacity: 1;
  }
  button.danger {
    background-color: rgba(229, 72, 77, 0.16);
    color: #fda4af;
    border-color: rgba(229, 72, 77, 0.35);
  }
  button.warn {
    background-color: rgba(234, 179, 8, 0.14);
    color: #fde047;
    border-color: rgba(234, 179, 8, 0.32);
  }
  button.ok {
    background-color: rgba(76, 195, 138, 0.14);
    color: #86efac;
    border-color: rgba(76, 195, 138, 0.32);
  }
  button.compact {
    height: 32px;
    padding: 0 10px;
    font-size: 12px;
  }
  button:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }

  .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
  .result-box {
    margin-top: 12px;
    padding: 12px 16px;
    border-radius: var(--radius-ctrl);
    background-color: var(--bg-deep);
    border: 1px solid var(--border);
    font-size: 13px;
    line-height: 20px;
    color: var(--text-2);
  }
  .result-box b, .result-box strong { color: var(--text); font-weight: 500; }
  .result-box.flash { animation: boxHighlight 420ms var(--ease); }

  /* Semantic Status Badges */
  .badge {
    padding: 2px 8px;
    border-radius: var(--radius-tag);
    font-size: 11px;
    line-height: 16px;
    font-weight: 500;
    display: inline-block;
    border: 1px solid transparent;
    font-family: var(--font-mono);
  }
  .critical { background-color: rgba(229, 72, 77, 0.16); color: #fca5a5; border-color: rgba(229, 72, 77, 0.32); }
  .high { background-color: rgba(249, 115, 22, 0.16); color: #fdba74; border-color: rgba(249, 115, 22, 0.32); }
  .medium { background-color: rgba(234, 179, 8, 0.15); color: #fde047; border-color: rgba(234, 179, 8, 0.30); }
  .low { background-color: rgba(56, 189, 248, 0.14); color: #7dd3fc; border-color: rgba(56, 189, 248, 0.28); }
  .none, .healthy { background-color: rgba(76, 195, 138, 0.14); color: #86efac; border-color: rgba(76, 195, 138, 0.30); }
  .degrading { background-color: rgba(234, 179, 8, 0.15); color: #fde047; border-color: rgba(234, 179, 8, 0.30); }

  /* IMD Operational Banner */
  .disaster-banner {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding: 12px 16px;
    border-radius: var(--radius-card);
    margin-bottom: 16px;
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-left-width: 4px;
    transition: border-color 220ms var(--ease), background-color 220ms var(--ease);
  }
  .imd-green { border-left-color: var(--ok); }
  .imd-yellow { border-left-color: var(--warn); background-color: rgba(234, 179, 8, 0.05); }
  .imd-orange { border-left-color: var(--high); background-color: rgba(249, 115, 22, 0.06); }
  .imd-red { border-left-color: var(--bad); background-color: rgba(229, 72, 77, 0.08); }

  /* Tables */
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td {
    border-bottom: 1px solid var(--border);
    padding: 8px 12px;
    text-align: left;
    vertical-align: middle;
  }
  th {
    color: var(--muted);
    font-weight: 500;
    font-size: 12px;
    background-color: var(--bg-deep);
    position: sticky;
    top: 0;
    z-index: 2;
  }
  tbody tr { transition: background-color 120ms var(--ease); }
  tbody tr:hover { background-color: rgba(238, 240, 245, 0.03); }
  tbody tr.is-clickable { cursor: pointer; }
  tbody tr.is-selected { background-color: rgba(56, 189, 248, 0.08); }
  .table-wrap {
    max-height: 360px;
    overflow: auto;
    border-radius: var(--radius-ctrl);
    border: 1px solid var(--border);
    background-color: var(--bg-deep);
  }

  /* Charts & Ranked Bars */
  #chartDiv, #phase3dDiv { width: 100%; height: 420px; }
  #uploadChartDiv { width: 100%; height: 370px; }
  #liveStreamChart { width: 100%; height: 280px; }
  .live-log { max-height: 280px; }
  .cause-list { display: flex; flex-direction: column; gap: 12px; margin-top: 8px; }
  .cause-item { display: flex; flex-direction: column; gap: 4px; }
  .cause-head {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: var(--text-2);
  }
  .bar-bg {
    background-color: var(--raised);
    border-radius: 4px;
    height: 8px;
    overflow: hidden;
  }
  .bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 420ms var(--ease);
  }

  .eval-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
    margin-top: 8px;
  }
  .eval-item {
    padding: 12px;
    border-radius: var(--radius-ctrl);
    background-color: var(--bg-deep);
    border: 1px solid var(--border);
  }
  .eval-item .kpi-val { font-size: 20px; line-height: 24px; margin: 4px 0 0; }

  .maint-list {
    margin: 0;
    padding-left: 16px;
    color: var(--text-2);
    font-size: 13px;
    line-height: 22px;
  }

  pre {
    background-color: var(--bg-deep);
    border: 1px solid var(--border);
    border-radius: var(--radius-ctrl);
    padding: 16px;
    overflow: auto;
    max-height: 320px;
    font-family: var(--font-mono);
    font-size: 12px;
    line-height: 18px;
    color: var(--text-2);
    margin: 8px 0 0;
  }

  code {
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--text);
    background-color: var(--raised);
    padding: 2px 6px;
    border-radius: 4px;
  }

  .skeleton {
    display: inline-block;
    min-width: 88px;
    height: 24px;
    border-radius: 6px;
    background-color: var(--raised);
  }

  /* Toast */
  #toastBox {
    position: fixed;
    bottom: 24px;
    right: 24px;
    z-index: 999;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .toast {
    background-color: var(--raised);
    border: 1px solid var(--border-strong);
    color: var(--text);
    padding: 10px 14px;
    border-radius: var(--radius-ctrl);
    font-size: 13px;
    animation: toastIn 220ms var(--ease) both;
  }

  @keyframes paneEnter {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
  }
  @keyframes boxHighlight {
    0% { border-color: var(--accent); }
    100% { border-color: var(--border); }
  }
  @keyframes pulseLive {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.45; }
  }
  @keyframes toastIn {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
  }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation-duration: 0.01ms !important; transition-duration: 0.01ms !important; }
  }
</style>
</head>
<body>

<div id="preloader">
  <div class="boot-mark" aria-hidden="true">
    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
      <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/>
      <circle cx="12" cy="12" r="3"/>
    </svg>
  </div>
  <div class="boot-title">SkyGuard AI</div>
  <div class="boot-status" id="bootStatus">Connecting to AWS telemetry...</div>
  <div class="boot-bar"><div class="boot-bar-fill" id="bootBarFill"></div></div>
</div>

<div class="shell" id="appShell">
  <header>
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 3v18"/>
          <path d="M5 10l7-7 7 7"/>
          <circle cx="12" cy="14" r="2"/>
          <path d="M7 21h10"/>
        </svg>
      </div>
      <div>
        <h1>SkyGuard AI — MoES / IMD Real-Time Disaster Command</h1>
        <div class="sub">Ministry of Earth Sciences · India Meteorological Department · AWS quality control &amp; hazard early warning</div>
      </div>
    </div>
    <div class="controls">
      <select id="activeStation" aria-label="Active station" onchange="refreshStationView()"></select>
      <button class="secondary" onclick="refreshAll(true)">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-2.64-6.36"/><path d="M21 3v6h-6"/></svg>
        Refresh
      </button>
    </div>
  </header>

  <nav class="tabs" role="tablist">
    <button class="tab-btn active" onclick="showTab('tabLive', this)">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>
      Disaster Command
    </button>
    <button class="tab-btn" onclick="showTab('tabHealth', this)">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
      Phase Space &amp; Health
    </button>
    <button class="tab-btn" onclick="showTab('tabEval', this)">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
      Upload CSV &amp; Evaluation
    </button>
    <button class="tab-btn" onclick="showTab('tabEdge', this)">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>
      ESP32 Edge AI
    </button>
  </nav>

  <!-- TAB 1: DISASTER COMMAND + 3D NETWORK + LIVE CHECK + ALERTS -->
  <div id="tabLive" class="tab-pane active">
    <section id="imdBanner" class="disaster-banner imd-green">
      <div>
        <div style="font-weight:500; font-size:14px;" id="imdTitle">IMD GREEN (NONE) · Assimilation Gate: TRUST_RAW</div>
        <div class="sub" id="imdMsg">Verified AWS telemetry flowing cleanly to early-warning and NWP models.</div>
      </div>
      <div class="controls">
        <span class="hud-pill" id="imdThermal">Heat Index: -- °C · Wet-Bulb: -- °C · Dew Pt: -- °C</span>
      </div>
    </section>

    <section class="row cols-4">
      <div class="card">
        <div class="kpi-lbl">Station health</div>
        <div class="kpi-val" id="kpiHealth"><span class="skeleton"></span></div>
        <div class="meta-text" id="kpiHealthParams">Waiting for telemetry</div>
      </div>
      <div class="card">
        <div class="kpi-lbl">Monitored readings</div>
        <div class="kpi-val" id="kpiObs"><span class="skeleton"></span></div>
        <div class="meta-text" id="kpiAlerts">Syncing alerts</div>
      </div>
      <div class="card">
        <div class="kpi-lbl">Detection F1 / PR-AUC</div>
        <div class="kpi-val" id="kpiPerf"><span class="skeleton"></span></div>
        <div class="meta-text" id="kpiPerfSub">Evaluating model</div>
      </div>
      <div class="card">
        <div class="kpi-lbl">Storm false alarms</div>
        <div class="kpi-val" id="kpiWeatherFA"><span class="skeleton"></span></div>
        <div class="meta-text" id="kpiBaseline">Real weather vs faults</div>
      </div>
    </section>

    <section class="card" style="margin-bottom:16px;">
      <h2>
        <span>Live real-time weather feed (public-apis · Open-Meteo / MET Norway)</span>
        <span class="meta-text mono" id="pubStreamMeta">Inference ready · Waiting for live poll</span>
      </h2>
      <div class="controls" style="justify-content:space-between; align-items:center;">
        <div class="controls">
          <select id="pubClusterSel" aria-label="Public weather cluster" onchange="onPublicClusterChange()" style="min-width:260px;">
            <option value="default">AWS Baseline Network (Station 10637 + 4 Neighbors)</option>
            <option value="bhubaneswar_cyclone">IMD Odisha Coast (Bhubaneswar Cyclone Corridor)</option>
            <option value="delhi_heatwave">IMD Delhi NCR (Heatwave Network)</option>
            <option value="mumbai_monsoon">IMD Konkan Coast (Mumbai Monsoon Network)</option>
            <option value="chennai_coast">IMD Coromandel Coast (Chennai Bay Network)</option>
          </select>
          <button id="btnPollPublic" onclick="pollPublicWeather(false)">Poll live feed</button>
          <button class="danger compact" onclick="pollPublicWeather(true)">Poll + test sensor fault</button>
          <button class="secondary compact" id="btnAutoStream" onclick="togglePublicStream()">Auto-stream (5s): Off</button>
        </div>
        <div class="meta-text mono" id="pubLatencyBadge">Stream p95: -- ms</div>
      </div>
      <div class="row cols-viz" style="margin-top:14px; margin-bottom:0;">
        <div>
          <div class="meta-text" style="margin-bottom:6px;">Live telemetry stream graph (real-time Temperature °C, Pressure hPa &amp; Humidity %)</div>
          <div id="liveStreamChart">
            <div class="result-box" style="margin-top:0;">Click <b>Poll live feed</b> or <b>Auto-stream (5s)</b> to plot live incoming weather readings here in real time.</div>
          </div>
        </div>
        <div>
          <div class="meta-text" style="margin-bottom:6px;">Latest live stream events</div>
          <div class="table-wrap live-log">
            <table>
              <thead><tr><th>Time (UTC)</th><th>Station</th><th>Telemetry</th><th>Status</th></tr></thead>
              <tbody id="liveEventsBody"><tr><td colspan="4" class="meta-text" style="padding:12px;">Waiting for live stream poll...</td></tr></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <section class="row cols-hero">
      <div class="card">
        <h2>
          <span>3D spatial AWS station network</span>
          <span class="meta-text">Drag to orbit · Scroll to zoom</span>
        </h2>
        <div class="viewport-3d" id="scene3d">
          <div class="hud-top">
            <div class="hud-pill"><span class="dot" id="hudDot"></span><span id="hudState">Spatial consensus: NORMAL</span></div>
            <div class="hud-pill" id="hudTelemetry">T: -- °C · P: -- hPa · RH: -- %</div>
          </div>
          <div class="hud-bottom">
            <div class="hud-legend" id="hudLegend">5 AWS Stations (Target + 4 regional neighbors)</div>
            <button class="secondary compact" style="pointer-events:auto;" onclick="resetCamera3D()">Reset view</button>
          </div>
        </div>
      </div>

      <div class="card">
        <h2>Disaster vs sensor fault simulator</h2>
        <div class="presets">
          <button class="ok compact" onclick="runScenario('normal')">Normal</button>
          <button class="warn compact" onclick="runScenario('cyclone_landfall')">Cyclone drop (IMD Red)</button>
          <button class="danger compact" onclick="runScenario('fake_heatwave_spike')">Fake 55°C spike</button>
          <button class="warn compact" onclick="runScenario('severe_heatwave')">Real 44.5°C heatwave</button>
          <button class="secondary compact" onclick="runScenario('comm_blackout')">Comm blackout (-999.9)</button>
        </div>
        <div class="form-grid">
          <div class="field"><label>Station ID</label><input id="obsStation" value="10637" /></div>
          <div class="field"><label>Temp (°C)</label><input id="obsTemp" type="number" step="0.1" value="20.4" /></div>
          <div class="field"><label>Pressure (hPa)</label><input id="obsPres" type="number" step="0.1" value="1014.2" /></div>
          <div class="field"><label>Humidity (%)</label><input id="obsRhum" type="number" step="0.1" value="62.0" /></div>
          <input id="obsTime" type="hidden" />
          <button onclick="submitObservation()">Analyze reading</button>
        </div>
        <div id="obsResult" class="result-box">
          Test a cyclone or heatwave against a faulty sensor spike to see how SkyGuard AI protects early-warning assimilation.
        </div>
      </div>
    </section>

    <section class="card">
      <h2>
        <span>Recent anomaly alerts <span id="alertsCountBadge" class="meta-text mono" style="margin-left:8px;"></span></span>
        <span class="controls">
          <select id="fltScope" aria-label="Filter alert source" onchange="loadAlerts()">
            <option value="all">All (Live first)</option>
            <option value="live">Live / uploaded only</option>
          </select>
          <select id="fltSeverity" aria-label="Filter severity" onchange="loadAlerts()">
            <option value="">All severities</option>
            <option value="critical">Critical</option>
            <option value="high">High</option>
            <option value="medium">Medium</option>
            <option value="low">Low</option>
          </select>
          <select id="fltStatus" aria-label="Filter status" onchange="loadAlerts()">
            <option value="">All statuses</option>
            <option value="new">New</option>
            <option value="acknowledged">Acknowledged</option>
            <option value="resolved">Resolved</option>
          </select>
          <button class="secondary compact" onclick="exportCsv()">Download alerts CSV</button>
        </span>
      </h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>Time (UTC)</th><th>Station</th><th>Severity</th><th>Root cause</th><th>Confidence</th><th>Observed</th><th>Corrected estimate</th><th>Explainable reasoning</th><th>Status</th><th>Action</th></tr>
          </thead>
          <tbody id="alertsBody"></tbody>
        </table>
      </div>
    </section>
  </div>

  <!-- TAB 2: 3D PHASE SPACE, CHARTS & HEALTH -->
  <div id="tabHealth" class="tab-pane">
    <section class="row cols-3" id="healthCards"></section>
    <section class="card" style="margin-bottom:16px;">
      <h2>
        <span>Maintenance guidance</span>
        <a class="btn secondary compact" href="/dashboard" target="_blank">Open 5-panel HTML report</a>
      </h2>
      <ul id="maintList" class="maint-list"><li>Loading station maintenance report...</li></ul>
    </section>
    <section class="row cols-2">
      <div class="card">
        <h2>3D multivariate phase space (Temp × Pressure × Humidity) <span class="meta-text">Drag to rotate</span></h2>
        <div id="phase3dDiv"></div>
      </div>
      <div class="card">
        <h2>Station time series (Observed vs corrected)</h2>
        <div id="chartDiv"></div>
      </div>
    </section>
  </div>

  <!-- TAB 3: CSV UPLOAD, VISUALIZATION & EVALUATION -->
  <div id="tabEval" class="tab-pane">
    <section class="row cols-upload">
      <div class="card">
        <h2>Upload weather CSV</h2>
        <div class="sub">Required columns: <code>timestamp</code>, <code>station_id</code>, <code>temperature_c</code>, <code>pressure_hpa</code>, <code>relative_humidity_pct</code> (or <code>time, station, temp, pres, rhum</code>). Raw observations remain immutable.</div>
        <div class="controls" style="margin-top:16px;">
          <input id="csvFile" type="file" accept=".csv" style="flex:1; min-width:220px;" />
          <button id="btnUploadCsv" onclick="uploadCsv()">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
            Upload &amp; scan CSV
          </button>
        </div>
        <div id="uploadResult" class="result-box">Select a CSV file to detect anomalies, compute self-healed estimates, and visualize all station series below.</div>
        <div class="row cols-4" id="uploadKpis" style="margin-top:16px; margin-bottom:0; display:none;"></div>
      </div>

      <div class="card">
        <h2>Evaluation on anomaly-injected data (H2 2025)</h2>
        <div id="evalSummary" class="eval-grid">
          <div class="eval-item"><div class="kpi-lbl">Benchmark status</div><div class="kpi-val">Loading...</div></div>
        </div>
      </div>
    </section>

    <section class="card" id="uploadVizCard" style="margin-bottom:16px;">
      <h2>
        <span id="uploadVizTitle">Uploaded dataset telemetry &amp; anomaly explorer</span>
        <span class="controls" id="uploadVizControls" style="display:none;">
          <select id="uploadStationSel" aria-label="Uploaded station" onchange="renderUploadedStationChart()"></select>
          <select id="uploadParamSel" aria-label="Parameter view" onchange="renderUploadedStationChart()">
            <option value="temp">Temperature (°C) + Corrected</option>
            <option value="pres">Pressure (hPa) + Corrected</option>
            <option value="rhum">Relative Humidity (%) + Corrected</option>
            <option value="all">All 3 Channels (Z-normalized)</option>
          </select>
        </span>
      </h2>

      <div id="uploadEmptyState" class="result-box" style="margin-top:0;">
        No CSV uploaded in this session yet. Upload a weather CSV above to plot observed vs self-healed telemetry, anomaly markers, root-cause distribution, and station-level summaries.
      </div>

      <div id="uploadVizBody" style="display:none;">
        <div class="row cols-viz" style="margin-bottom:16px;">
          <div>
            <div class="meta-text" style="margin-bottom:8px;">Observed sensor series vs self-healed imputed estimate with flagged anomalies</div>
            <div id="uploadChartDiv"></div>
          </div>
          <div>
            <div class="meta-text" style="margin-bottom:8px;">Root-cause breakdown across uploaded anomalies</div>
            <div id="uploadCauseDiv" class="cause-list"></div>
            <div class="meta-text" style="margin:16px 0 8px;">Uploaded stations summary (click row to inspect)</div>
            <div class="table-wrap" style="max-height:200px;">
              <table>
                <thead><tr><th>Station</th><th>Rows</th><th>Flagged</th><th>Temp (°C)</th></tr></thead>
                <tbody id="uploadStationsBody"></tbody>
              </table>
            </div>
          </div>
        </div>

        <div class="meta-text" style="margin-bottom:8px;">Flagged anomalies in uploaded file</div>
        <div class="table-wrap" style="max-height:260px;">
          <table>
            <thead>
              <tr><th>Time (UTC)</th><th>Station</th><th>Severity</th><th>Root cause</th><th>Conf.</th><th>Observed</th><th>Corrected</th><th>Explanation</th></tr>
            </thead>
            <tbody id="uploadAnomBody"></tbody>
          </table>
        </div>
      </div>
    </section>
  </div>

  <!-- TAB 4: ESP32 EDGE AI -->
  <div id="tabEdge" class="tab-pane">
    <section class="card">
      <h2>
        <span>Low-power Edge AI for ESP32 microcontroller</span>
        <span class="controls">
          <a class="btn" href="/esp32/header" download="skyguard_esp32_model.h">Download C++ header (.h)</a>
          <a class="btn secondary" href="/esp32/sketch" download="esp32_skyguard.ino">Download ESP32 sketch (.ino)</a>
        </span>
      </h2>
      <div id="edgeKpis" class="row cols-4" style="margin-top:12px;"></div>
      <div class="kpi-lbl" style="margin-top:12px;">Generated C++ header preview (skyguard_esp32_model.h)</div>
      <pre id="edgePreview">Loading ESP32 C++ model...</pre>
    </section>
  </div>
</div>

<div id="toastBox"></div>

<script>
// ---------- Boot & Security Utilities ----------
function escHtml(val) {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function safeBadgeClass(val) {
  const s = String(val || '').toLowerCase();
  return ['critical', 'high', 'medium', 'low', 'none', 'healthy', 'degrading'].includes(s) ? s : 'none';
}

function fmtVal(val, fallback = '--') {
  return (val === null || val === undefined || val === '') ? fallback : escHtml(val);
}

async function safeJson(res) {
  try {
    return await res.json();
  } catch (_e) {
    return {};
  }
}

let lastHealthObsRows = null;
let healthChartsDirty = false;

function setBoot(pct, msg) {
  document.getElementById('bootBarFill').style.width = pct + '%';
  document.getElementById('bootStatus').textContent = msg;
}

function finishBoot() {
  setBoot(100, 'Ready');
  setTimeout(() => {
    document.getElementById('preloader').classList.add('is-hidden');
    document.getElementById('appShell').classList.add('is-ready');
  }, 180);
}

function showToast(msg) {
  const box = document.getElementById('toastBox');
  const el = document.createElement('div');
  el.className = 'toast';
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(8px)';
    el.style.transition = 'opacity 220ms cubic-bezier(0.22,1,0.36,1), transform 220ms cubic-bezier(0.22,1,0.36,1)';
    setTimeout(() => el.remove(), 240);
  }, 2600);
}

function animateNumber(el, target, suffix = '', decimals = 0) {
  const startVal = parseFloat(el.dataset.val || '0') || 0;
  const dur = 360;
  const t0 = performance.now();
  function tick(now) {
    const p = Math.min(1, (now - t0) / dur);
    const eased = 1 - Math.pow(1 - p, 3);
    const cur = startVal + (target - startVal) * eased;
    el.textContent = cur.toFixed(decimals) + suffix;
    if (p < 1) requestAnimationFrame(tick);
    else el.dataset.val = String(target);
  }
  requestAnimationFrame(tick);
}

function showTab(id, btn) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  if (id === 'tabLive' && window.Plotly && liveStreamHistory.length) {
    setTimeout(() => {
      try {
        if (document.getElementById('liveStreamChart').data) Plotly.Plots.resize('liveStreamChart');
      } catch (_e) {}
    }, 60);
  }
  if (id === 'tabHealth' && window.Plotly) {
    setTimeout(() => {
      try {
        if (healthChartsDirty && lastHealthObsRows) {
          renderHealthCharts(lastHealthObsRows);
          healthChartsDirty = false;
        } else {
          if (document.getElementById('chartDiv').data) Plotly.Plots.resize('chartDiv');
          if (document.getElementById('phase3dDiv').data) Plotly.Plots.resize('phase3dDiv');
        }
      } catch (_e) {}
    }, 60);
  }
  if (id === 'tabEval' && window.Plotly && uploadVizState.data) {
    setTimeout(() => {
      try {
        if (document.getElementById('uploadChartDiv').data) Plotly.Plots.resize('uploadChartDiv');
      } catch (_e) {}
    }, 60);
  }
}

// ---------- 3D Spatial Station Network (Three.js + Canvas Fallback) ----------
const sceneState = {
  stations: [
    { station_id: '10637', name: 'Frankfurt Airport', latitude: 50.05, longitude: 8.6, elevation: 111, isTarget: true },
    { station_id: 'D1424', name: 'Frankfurt Westend', latitude: 50.1269, longitude: 8.6694, elevation: 124 },
    { station_id: '10640', name: 'Offenbach am Main', latitude: 50.1167, longitude: 8.7333, elevation: 98 },
    { station_id: 'D4090', name: 'Raunheim', latitude: 50.0056, longitude: 8.4291, elevation: 89 },
    { station_id: '10641', name: 'Offenbach Wetterpark', latitude: 50.0894, longitude: 8.7864, elevation: 119 }
  ],
  mode: 'normal',
  activeStationId: '10637',
  livePublicCluster: null,
  anomalyActive: false,
  yaw: 0.45,
  pitch: 0.42,
  zoom: 1.0,
  dragging: false,
  lastX: 0,
  lastY: 0
};

function resetCamera3D() {
  sceneState.yaw = 0.45;
  sceneState.pitch = 0.42;
  sceneState.zoom = 1.0;
}

function set3DMode(mode, readingText) {
  sceneState.mode = mode;
  sceneState.anomalyActive = mode === 'fault';
  const dot = document.getElementById('hudDot');
  const st = document.getElementById('hudState');
  const tel = document.getElementById('hudTelemetry');
  dot.classList.remove('alert');
  dot.style.backgroundColor = '';
  if (mode === 'fault') {
    dot.classList.add('alert');
    st.textContent = 'QUARANTINED: Sensor anomaly blocked';
  } else if (mode === 'emergency') {
    dot.style.backgroundColor = '#f97316';
    st.textContent = 'CONFIRMED EMERGENCY: Multi-station weather event';
  } else {
    st.textContent = 'Spatial consensus: NORMAL';
  }
  if (readingText) tel.textContent = readingText;
}

function updateDisasterBanner(da) {
  if (!da) return;
  const banner = document.getElementById('imdBanner');
  banner.className = 'disaster-banner imd-' + (da.imd_alert_color || 'green');
  document.getElementById('imdTitle').textContent =
    `IMD ${(da.imd_alert_color || 'green').toUpperCase()} (${da.hazard_type || 'NONE'}) · Assimilation Gate: ${da.assimilation_action || 'TRUST_RAW'}`;
  document.getElementById('imdMsg').textContent = da.advisory_message || '';
  if (da.heat_index_c !== undefined) {
    const wt = da.nwp_obs_weight !== undefined ? ` · NWP Weight: ${da.nwp_obs_weight}` : '';
    const reg = da.heat_regime ? ` · ${da.heat_regime}` : '';
    document.getElementById('imdThermal').textContent =
      `Heat Index: ${da.heat_index_c}±${da.hi_uncertainty_c ?? 0.72} °C · Wet-Bulb: ${da.wet_bulb_c} °C · Dew Pt: ${da.dew_point_c} °C${reg}${wt}`;
  }
}

function projectStationsLocal() {
  const list = sceneState.stations || [];
  if (!list.length) return [];
  const avgLat = list.reduce((acc, s) => acc + (Number(s.latitude) || 50.05), 0) / list.length;
  const avgLon = list.reduce((acc, s) => acc + (Number(s.longitude) || 8.6), 0) / list.length;
  const rawPts = list.map((s, idx) => ({
    ...s,
    dx: (Number(s.longitude) || avgLon) - avgLon,
    dz: -((Number(s.latitude) || avgLat) - avgLat),
    y: 0.9 + Math.max(-0.5, Math.min(2.2, ((Number(s.elevation) || 100) - 85) * 0.02)),
    isTarget: sceneState.activeStationId ? s.station_id === sceneState.activeStationId : idx === 0
  }));
  const maxSpan = Math.max(0.05, ...rawPts.map(p => Math.max(Math.abs(p.dx), Math.abs(p.dz))));
  const scale = Math.min(48.0, 5.5 / maxSpan);
  return rawPts.map(p => ({ ...p, x: p.dx * scale, z: p.dz * scale }));
}

function init3DViewport() {
  const container = document.getElementById('scene3d');
  container.addEventListener('pointerdown', e => {
    sceneState.dragging = true;
    sceneState.lastX = e.clientX;
    sceneState.lastY = e.clientY;
  });
  window.addEventListener('pointerup', () => { sceneState.dragging = false; });
  window.addEventListener('pointermove', e => {
    if (!sceneState.dragging) return;
    const dx = e.clientX - sceneState.lastX;
    const dy = e.clientY - sceneState.lastY;
    sceneState.lastX = e.clientX;
    sceneState.lastY = e.clientY;
    sceneState.yaw += dx * 0.008;
    sceneState.pitch = Math.max(0.15, Math.min(1.2, sceneState.pitch + dy * 0.006));
  });
  container.addEventListener('wheel', e => {
    e.preventDefault();
    sceneState.zoom = Math.max(0.65, Math.min(1.65, sceneState.zoom + (e.deltaY > 0 ? 0.06 : -0.06)));
  }, { passive: false });

  if (window.THREE) {
    try {
      initThreeScene(container);
    } catch (_err) {
      initFallbackCanvas3D(container);
    }
  } else {
    initFallbackCanvas3D(container);
  }
}

function initThreeScene(container) {
  const THREE = window.THREE;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(44, container.clientWidth / container.clientHeight, 0.1, 200);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(container.clientWidth, container.clientHeight);
  container.appendChild(renderer.domElement);

  scene.add(new THREE.AmbientLight(0xa3a9b8, 0.95));
  const dirLight = new THREE.DirectionalLight(0x38bdf8, 1.25);
  dirLight.position.set(10, 18, 10);
  scene.add(dirLight);

  const grid = new THREE.GridHelper(22, 22, 0x243047, 0x131926);
  scene.add(grid);

  const domeGeo = new THREE.SphereGeometry(10.5, 24, 14, 0, Math.PI * 2, 0, Math.PI * 0.5);
  const domeMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.06 });
  const dome = new THREE.Mesh(domeGeo, domeMat);
  scene.add(dome);

  const pCount = 200;
  const pPos = new Float32Array(pCount * 3);
  for (let i = 0; i < pCount; i++) {
    pPos[i * 3] = (Math.random() - 0.5) * 18;
    pPos[i * 3 + 1] = 0.6 + Math.random() * 5.2;
    pPos[i * 3 + 2] = (Math.random() - 0.5) * 18;
  }
  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  const pMat = new THREE.PointsMaterial({ color: 0x7dd3fc, size: 0.10, transparent: true, opacity: 0.55 });
  const particles = new THREE.Points(pGeo, pMat);
  scene.add(particles);

  const towersGroup = new THREE.Group();
  scene.add(towersGroup);
  let targetOrbMat = null;
  let linkMat = null;
  let shockwave = null;

  function rebuildStations() {
    while (towersGroup.children.length) {
      const child = towersGroup.children[0];
      if (child.geometry) child.geometry.dispose();
      if (child.material) {
        if (Array.isArray(child.material)) child.material.forEach(m => m.dispose());
        else child.material.dispose();
      }
      towersGroup.remove(child);
    }
    const pts = projectStationsLocal();
    const targetPt = pts.find(p => p.isTarget) || pts[0];
    linkMat = new THREE.LineBasicMaterial({ color: 0x4cc38a, transparent: true, opacity: 0.72 });

    pts.forEach(pt => {
      const h = pt.isTarget ? 2.1 : 1.35;
      const colGeo = new THREE.CylinderGeometry(0.11, 0.22, h, 14);
      const colMat = new THREE.MeshStandardMaterial({
        color: pt.isTarget ? 0x38bdf8 : 0x64748b,
        emissive: pt.isTarget ? 0x075985 : 0x0f172a,
        metalness: 0.45,
        roughness: 0.35
      });
      const tower = new THREE.Mesh(colGeo, colMat);
      tower.position.set(pt.x, h / 2, pt.z);
      towersGroup.add(tower);

      const orbGeo = new THREE.SphereGeometry(pt.isTarget ? 0.30 : 0.20, 16, 16);
      const orbMat = new THREE.MeshBasicMaterial({ color: pt.isTarget ? 0x4cc38a : 0x38bdf8 });
      const orb = new THREE.Mesh(orbGeo, orbMat);
      orb.position.set(pt.x, h + 0.32, pt.z);
      towersGroup.add(orb);
      if (pt.isTarget) targetOrbMat = orbMat;

      if (!pt.isTarget && targetPt) {
        const lineGeo = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(pt.x, h + 0.32, pt.z),
          new THREE.Vector3(targetPt.x, 2.42, targetPt.z)
        ]);
        towersGroup.add(new THREE.Line(lineGeo, linkMat));
      }
    });

    if (targetPt) {
      const ringGeo = new THREE.RingGeometry(0.45, 0.62, 36);
      const ringMat = new THREE.MeshBasicMaterial({ color: 0xe5484d, side: THREE.DoubleSide, transparent: true, opacity: 0.0 });
      shockwave = new THREE.Mesh(ringGeo, ringMat);
      shockwave.rotation.x = -Math.PI / 2;
      shockwave.position.set(targetPt.x, 0.08, targetPt.z);
      towersGroup.add(shockwave);
    }
  }
  rebuildStations();
  window.__rebuild3DStations = rebuildStations;

  window.addEventListener('resize', () => {
    if (!container.clientWidth || !container.clientHeight) return;
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
  });

  let t = 0;
  function animate() {
    requestAnimationFrame(animate);
    const tabEl = document.getElementById('tabLive');
    if (document.hidden || (tabEl && !tabEl.classList.contains('active'))) return;
    t += 0.016;
    if (!sceneState.dragging) sceneState.yaw += 0.002;

    const r = 13.5 * sceneState.zoom;
    camera.position.x = r * Math.cos(sceneState.pitch) * Math.sin(sceneState.yaw);
    camera.position.y = Math.max(2.2, r * Math.sin(sceneState.pitch) + 1.8);
    camera.position.z = r * Math.cos(sceneState.pitch) * Math.cos(sceneState.yaw);
    camera.lookAt(0, 1.0, 0);

    const arr = pGeo.attributes.position.array;
    for (let i = 0; i < pCount; i++) {
      arr[i * 3] += 0.016;
      if (arr[i * 3] > 9) arr[i * 3] = -9;
    }
    pGeo.attributes.position.needsUpdate = true;
    dome.rotation.y += 0.001;

    if (targetOrbMat && linkMat) {
      if (sceneState.mode === 'fault') {
        targetOrbMat.color.setHex(0xe5484d);
        linkMat.color.setHex(0xe5484d);
        if (shockwave) {
          shockwave.material.color.setHex(0xe5484d);
          const s = 1.0 + ((t * 1.8) % 3.5);
          shockwave.scale.set(s, s, 1);
          shockwave.material.opacity = Math.max(0, 0.8 - (s - 1.0) / 3.5);
        }
      } else if (sceneState.mode === 'emergency') {
        targetOrbMat.color.setHex(0xf97316);
        linkMat.color.setHex(0xf97316);
        if (shockwave) {
          shockwave.material.color.setHex(0xf97316);
          const s = 1.0 + ((t * 1.2) % 3.5);
          shockwave.scale.set(s, s, 1);
          shockwave.material.opacity = Math.max(0, 0.65 - (s - 1.0) / 3.5);
        }
      } else {
        targetOrbMat.color.setHex(0x4cc38a);
        linkMat.color.setHex(0x4cc38a);
        if (shockwave) shockwave.material.opacity = 0;
      }
    }
    renderer.render(scene, camera);
  }
  animate();
}

function initFallbackCanvas3D(container) {
  const canvas = document.createElement('canvas');
  container.appendChild(canvas);
  const ctx = canvas.getContext('2d');
  let t = 0;
  function resize() {
    canvas.width = container.clientWidth || 640;
    canvas.height = container.clientHeight || 384;
  }
  resize();
  window.addEventListener('resize', resize);

  function proj(x, y, z) {
    const cy = Math.cos(sceneState.yaw), sy = Math.sin(sceneState.yaw);
    const cp = Math.cos(sceneState.pitch), sp = Math.sin(sceneState.pitch);
    const rx = x * cy - z * sy;
    const rz = x * sy + z * cy;
    const ry = y * cp - rz * sp;
    const dz = y * sp + rz * cp + 15 * sceneState.zoom;
    const f = 380 / Math.max(3, dz);
    return { x: canvas.width / 2 + rx * f, y: canvas.height / 2 + 25 - ry * f, s: f };
  }

  function frame() {
    requestAnimationFrame(frame);
    const tabEl = document.getElementById('tabLive');
    if (document.hidden || (tabEl && !tabEl.classList.contains('active'))) return;
    t += 0.025;
    if (!sceneState.dragging) sceneState.yaw += 0.003;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    ctx.strokeStyle = 'rgba(238,240,245,0.08)';
    ctx.lineWidth = 1;
    for (let g = -8; g <= 8; g += 2) {
      const a = proj(g, 0, -8), b = proj(g, 0, 8);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      const c = proj(-8, 0, g), d = proj(8, 0, g);
      ctx.beginPath(); ctx.moveTo(c.x, c.y); ctx.lineTo(d.x, d.y); ctx.stroke();
    }

    const pts = projectStationsLocal();
    const target = pts.find(p => p.isTarget) || pts[0];
    const tp = proj(target.x, 2.2, target.z);
    pts.forEach(pt => {
      const base = proj(pt.x, 0, pt.z);
      const top = proj(pt.x, pt.isTarget ? 2.2 : 1.4, pt.z);
      if (!pt.isTarget) {
        ctx.strokeStyle = sceneState.mode === 'fault' ? 'rgba(229,72,77,0.75)' : sceneState.mode === 'emergency' ? 'rgba(249,115,22,0.85)' : 'rgba(76,195,138,0.72)';
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(top.x, top.y); ctx.lineTo(tp.x, tp.y); ctx.stroke();
      }
      ctx.strokeStyle = pt.isTarget ? '#38bdf8' : '#7a8296';
      ctx.lineWidth = pt.isTarget ? 3.5 : 2;
      ctx.beginPath(); ctx.moveTo(base.x, base.y); ctx.lineTo(top.x, top.y); ctx.stroke();
      ctx.fillStyle = pt.isTarget ? (sceneState.mode === 'fault' ? '#e5484d' : sceneState.mode === 'emergency' ? '#f97316' : '#4cc38a') : '#38bdf8';
      ctx.beginPath(); ctx.arc(top.x, top.y, pt.isTarget ? 6 : 4.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#a3a9b8';
      ctx.font = '11px IBM Plex Mono, monospace';
      ctx.fillText(pt.station_id, top.x + 8, top.y + 3);
    });

    if (sceneState.mode === 'fault' || sceneState.mode === 'emergency') {
      const rad = 14 + ((t * 28) % 52);
      const rgb = sceneState.mode === 'fault' ? '229,72,77' : '249,115,22';
      ctx.strokeStyle = `rgba(${rgb},${Math.max(0, 1 - rad / 66)})`;
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(tp.x, tp.y + 18, rad, 0, Math.PI * 2); ctx.stroke();
    }
  }
  frame();
}

// ---------- App Data & Interaction ----------
async function runScenario(scenario) {
  const sid = document.getElementById('activeStation').value || '10637';
  const box = document.getElementById('obsResult');
  try {
    const res = await fetch('/disaster/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scenario, station_id: sid })
    });
    const data = await safeJson(res);
    if (!res.ok) {
      showToast('Simulation error: ' + (data.error || res.status));
      return;
    }
    const tEl = document.getElementById('obsTemp');
    const pEl = document.getElementById('obsPres');
    const rEl = document.getElementById('obsRhum');
    if (scenario === 'cyclone_landfall') { tEl.value = 26.8; pEl.value = 989.5; rEl.value = 94.0; }
    else if (scenario === 'fake_heatwave_spike') { tEl.value = 55.0; pEl.value = 985.7; rEl.value = 96.0; }
    else if (scenario === 'severe_heatwave') { tEl.value = 44.5; pEl.value = 1006.5; rEl.value = 42.0; }
    else if (scenario === 'comm_blackout') { tEl.value = -999.9; pEl.value = 1011.0; rEl.value = -999.9; }
    else { tEl.value = 20.4; pEl.value = 1014.2; rEl.value = 62.0; }
    const tVal = parseFloat(tEl.value), pVal = parseFloat(pEl.value), rVal = parseFloat(rEl.value);
    pushLiveStreamEvent({
      timestamp: data.timestamp || new Date().toISOString(),
      station_id: data.station_id || sid,
      temp: tVal,
      pres: pVal,
      rhum: rVal,
      imp_temp: data.imputed_estimates?.temperature_c,
      is_anomaly: Boolean(data.is_anomaly),
      root_cause: data.root_cause || 'NORMAL',
      severity: data.severity || 'none',
      provider: 'Disaster Simulator'
    });
    renderObservationOutcome(data, tVal, pVal, rVal);
    await refreshAll(false, false, sid);
  } catch (err) {
    box.innerHTML = `<span class="badge critical">Simulation failed</span> ${escHtml(err)}`;
    showToast('Simulation error: ' + err);
  }
}

function renderObservationOutcome(data, tVal, pVal, rVal) {
  const box = document.getElementById('obsResult');
  box.classList.remove('flash');
  void box.offsetWidth;
  box.classList.add('flash');

  const da = data.disaster_assessment || {};
  updateDisasterBanner(da);
  const mode = data.is_anomaly ? 'fault' : (da.assimilation_action === 'TRUST_EMERGENCY' ? 'emergency' : 'normal');
  set3DMode(mode, `T: ${tVal} °C · P: ${pVal} hPa · RH: ${rVal} %`);

  const badgeCls = safeBadgeClass(data.is_anomaly ? data.severity : (mode === 'emergency' ? 'high' : 'none'));
  const statusLabel = data.is_anomaly
    ? `QUARANTINED SENSOR FAULT (${String(data.severity || '').toUpperCase()})`
    : (mode === 'emergency' ? `VERIFIED WEATHER EMERGENCY (${da.hazard_type})` : 'NORMAL VERIFIED');
  const imp = data.imputed_estimates || {};
  const ci = data.imputed_uncertainty_ci95 || {};
  const confPct = Math.round((data.confidence_indicator || 0) * 100);
  const confP = typeof data.conformal_p_value === 'number' ? data.conformal_p_value.toFixed(3) : '--';
  const glrVal = typeof data.kf_glr_score === 'number' ? data.kf_glr_score.toFixed(2) : '--';
  const sampMode = data.adaptive_sampling_mode || 'SPARSE_NORMAL';
  const affectedList = (data.affected_parameters || []).map(escHtml).join(', ') || 'None';
  box.innerHTML = `
    <div><span class="badge ${badgeCls}">${escHtml(statusLabel)}</span>
    <strong>${escHtml(data.root_cause)}</strong> &nbsp;·&nbsp; <span class="mono">Conf ${confPct}% · Conformal p=${escHtml(confP)} · KF-GLR ${escHtml(glrVal)} · ${escHtml(data.latency_ms)} ms</span></div>
    <div><strong>Assimilation gate:</strong> <span class="mono">${escHtml(da.assimilation_action || 'TRUST_RAW')}</span> &nbsp;·&nbsp; <strong>Sampling:</strong> <span class="mono">${escHtml(sampMode)}</span> &nbsp;·&nbsp; <strong>Affected:</strong> ${affectedList}</div>
    <div><strong>SHAP / Physics:</strong> ${escHtml(data.explanation)}</div>
    <div><strong>IMD advisory:</strong> ${escHtml(da.advisory_message || '')}</div>
    <div><strong>Self-healed estimate (95% Conformal CI):</strong> <span class="mono">T=${escHtml(imp.temperature_c)}±${escHtml(ci.temperature_c ?? '--')} °C · P=${escHtml(imp.pressure_hpa)}±${escHtml(ci.pressure_hpa ?? '--')} hPa · RH=${escHtml(imp.relative_humidity_pct)}±${escHtml(ci.relative_humidity_pct ?? '--')}%</span></div>
  `;
  showToast(data.is_anomaly ? `Quarantined ${data.root_cause}` : (mode === 'emergency' ? `IMD Warning: ${da.hazard_type}` : 'Telemetry verified normal'));
}

async function submitObservation() {
  document.getElementById('obsTime').value = new Date().toISOString().slice(0, 19) + 'Z';
  const tVal = parseFloat(document.getElementById('obsTemp').value);
  const pVal = parseFloat(document.getElementById('obsPres').value);
  const rVal = parseFloat(document.getElementById('obsRhum').value);
  const payload = {
    station_id: document.getElementById('obsStation').value.trim(),
    timestamp: document.getElementById('obsTime').value.trim(),
    temperature_c: tVal,
    pressure_hpa: pVal,
    relative_humidity_pct: rVal
  };
  const box = document.getElementById('obsResult');
  try {
    const res = await fetch('/observations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await safeJson(res);
    if (!res.ok) {
      box.innerHTML = `<span class="badge critical">Input error</span> ${escHtml(data.error || res.status)}`;
      showToast('Validation error: ' + (data.error || res.status));
      return;
    }
    pushLiveStreamEvent({
      timestamp: data.timestamp || payload.timestamp,
      station_id: data.station_id || payload.station_id,
      temp: tVal,
      pres: pVal,
      rhum: rVal,
      imp_temp: data.imputed_estimates?.temperature_c,
      is_anomaly: Boolean(data.is_anomaly),
      root_cause: data.root_cause || 'NORMAL',
      severity: data.severity || 'none',
      provider: 'Manual Telemetry'
    });
    renderObservationOutcome(data, tVal, pVal, rVal);
    await refreshAll(false, false, payload.station_id);
  } catch (err) {
    box.innerHTML = `<span class="badge critical">Request failed</span> ${escHtml(err)}`;
    showToast('Submission failed: ' + err);
  }
}

let pubStreamActive = false;
let pubStreamTimer = null;
let pubInFlight = false;
let pubStationIdx = 0;

function onPublicClusterChange() {
  pubStationIdx = 0;
  pollPublicWeather(false, false);
}

function scheduleNextStreamTick() {
  if (!pubStreamActive) return;
  clearTimeout(pubStreamTimer);
  pubStreamTimer = setTimeout(() => {
    if (pubStreamActive) pollPublicWeather(false, true);
  }, 5000);
}

function togglePublicStream() {
  const btn = document.getElementById('btnAutoStream');
  if (pubStreamActive) {
    pubStreamActive = false;
    clearTimeout(pubStreamTimer);
    pubStreamTimer = null;
    btn.textContent = 'Auto-stream (5s): Off';
    btn.classList.remove('ok');
    btn.classList.add('secondary');
    showToast('Live public API stream stopped');
  } else {
    pubStreamActive = true;
    pubStationIdx = 0;
    btn.textContent = 'Auto-stream (5s): Live';
    btn.classList.remove('secondary');
    btn.classList.add('ok');
    showToast('Live public API stream started (5s)');
    pollPublicWeather(false, true);
  }
}

const liveStreamHistory = [];

function pushLiveStreamEvent(evt) {
  if (!evt || !evt.timestamp) return;
  const exists = liveStreamHistory.some(x => x.timestamp === evt.timestamp && x.station_id === evt.station_id);
  if (!exists) liveStreamHistory.push(evt);
  while (liveStreamHistory.length > 60) liveStreamHistory.shift();
  renderLiveStreamPanel();
}

function renderLiveStreamPanel() {
  const chartEl = document.getElementById('liveStreamChart');
  const tbody = document.getElementById('liveEventsBody');
  if (!chartEl || !tbody) return;

  if (!liveStreamHistory.length) {
    tbody.innerHTML = '<tr><td colspan="4" class="meta-text" style="padding:12px;">Waiting for live stream poll...</td></tr>';
    return;
  }

  const recentRows = liveStreamHistory.slice(-12).reverse();
  tbody.innerHTML = recentRows.map(r => {
    const cls = r.is_anomaly ? safeBadgeClass(r.severity || 'critical') : 'healthy';
    const label = r.is_anomaly ? (r.root_cause || 'FAULT') : 'NORMAL';
    return `<tr>
      <td class="mono">${escHtml(String(r.timestamp).slice(11, 19))}</td>
      <td class="mono">${escHtml(r.station_id)}</td>
      <td class="mono">${fmtVal(r.temp)}°C / ${fmtVal(r.pres)} / ${fmtVal(r.rhum)}%</td>
      <td><span class="badge ${cls}">${escHtml(label)}</span></td>
    </tr>`;
  }).join('');

  const xs = liveStreamHistory.map(r => r.timestamp);
  const temps = liveStreamHistory.map(r => cleanSensorValue(r.temp, 'temp'));
  const impTemps = liveStreamHistory.map(r => cleanSensorValue(r.imp_temp ?? r.temp, 'temp'));
  const isAnom = liveStreamHistory.map(r => Boolean(r.is_anomaly));
  const labels = liveStreamHistory.map(r => `${r.station_id} (${r.root_cause || 'NORMAL'})`);

  if (!window.Plotly) {
    drawFallbackUploadChart(chartEl, xs, temps, impTemps, isAnom, 'Live Temp (°C)', 280);
    return;
  }

  // Clear static HTML placeholder (.result-box) before mounting Plotly so it never collides with legend text
  clearPlotlyPlaceholder(chartEl);

  // Group Temperature lines per station so round-robin polling across clusters doesn't draw cross-station jumps
  const palette = ['#38bdf8', '#a78bfa', '#f59e0b', '#34d399', '#f472b6'];
  const stationIds = [...new Set(liveStreamHistory.map(r => r.station_id))];
  const traces = stationIds.map((sid, idx) => {
    const sub = liveStreamHistory.filter(r => r.station_id === sid);
    const col = palette[idx % palette.length];
    return {
      x: sub.map(r => r.timestamp),
      y: sub.map(r => cleanSensorValue(r.temp, 'temp')),
      text: sub.map(r => {
        const isValidT = cleanSensorValue(r.temp, 'temp') !== null;
        const tempDesc = isValidT ? `${fmtVal(r.temp)}°C` : `${fmtVal(r.temp)}°C (sentinel)`;
        return `${r.station_id} · T ${tempDesc} · RH ${fmtVal(r.rhum)}% · ${r.root_cause || 'NORMAL'}`;
      }),
      connectgaps: false,
      name: `${sid} (°C)`,
      type: 'scatter',
      mode: 'lines+markers',
      line: { color: col, width: 2 },
      marker: { size: 6, color: col }
    };
  });

  traces.push({
    x: xs,
    y: liveStreamHistory.map(r => cleanSensorValue(r.rhum, 'rhum')),
    name: 'Humidity (%)',
    yaxis: 'y2',
    type: 'scatter',
    mode: 'markers',
    marker: { size: 5, color: '#2dd4bf', opacity: 0.75 }
  });

  const anomIdx = isAnom.map((f, i) => f ? i : -1).filter(i => i >= 0);
  traces.push({
    x: anomIdx.map(i => xs[i]),
    y: anomIdx.map(i => temps[i] ?? impTemps[i]),
    text: anomIdx.map(i => {
      const r = liveStreamHistory[i];
      const sentinelNote = cleanSensorValue(r.temp, 'temp') === null
        ? ` [Raw sentinel ${fmtVal(r.temp)}°C -> Imputed ${fmtVal(impTemps[i])}°C]`
        : ` [${fmtVal(r.temp)}°C]`;
      return `${labels[i]}${sentinelNote}`;
    }),
    name: 'Fault Detected',
    type: 'scatter',
    mode: 'markers',
    marker: { color: '#e5484d', size: 10, symbol: 'diamond' }
  });

  Plotly.react(chartEl, traces, {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: '#07080d',
    font: { color: '#a3a9b8', family: 'IBM Plex Mono, monospace', size: 11 },
    margin: { t: 62, l: 54, r: 54, b: 44 },
    legend: {
      orientation: 'h',
      x: 0,
      xanchor: 'left',
      y: 1.04,
      yanchor: 'bottom',
      bgcolor: 'rgba(7,8,13,0.75)',
      font: { color: '#eef0f5', size: 10 }
    },
    xaxis: { gridcolor: 'rgba(238,240,245,0.06)', zeroline: false, automargin: true },
    yaxis: { title: { text: 'Temp (°C)', standoff: 8 }, gridcolor: 'rgba(238,240,245,0.06)', zeroline: false, automargin: true },
    yaxis2: { title: { text: 'RH (%)', standoff: 8 }, overlaying: 'y', side: 'right', showgrid: false, range: [0, 105], automargin: true }
  }, { responsive: true });
}

async function refreshLiveStreamState(activeSid) {
  const safeFetch = (url) => fetch(url, { cache: 'no-store' }).catch(() => ({ ok: false, json: async () => ({}) }));
  const [sRes, hRes, oRes] = await Promise.all([
    safeFetch('/stations'),
    activeSid ? safeFetch(`/stations/${encodeURIComponent(activeSid)}/health`) : Promise.resolve({ ok: false }),
    activeSid ? safeFetch(`/observations?station_id=${encodeURIComponent(activeSid)}&limit=300`) : Promise.resolve({ ok: false })
  ]);
  if (sRes.ok) {
    const sData = await safeJson(sRes);
    const sel = document.getElementById('activeStation');
    sel.innerHTML = '';
    let totalObs = 0, totalAnom = 0;
    for (const st of (sData.stations || [])) {
      totalObs += st.observation_count;
      totalAnom += st.anomaly_count;
      const opt = document.createElement('option');
      opt.value = st.station_id;
      opt.textContent = `Station ${st.station_id} (${st.observation_count} readings)`;
      sel.appendChild(opt);
    }
    if (activeSid && [...sel.options].some(o => o.value === activeSid)) sel.value = activeSid;
    animateNumber(document.getElementById('kpiObs'), totalObs, '', 0);
    document.getElementById('kpiAlerts').textContent = `${totalAnom} anomalies detected across network`;
  }
  if (hRes.ok) {
    const h = await safeJson(hRes);
    applyStationHealthUi(h);
  }
  if (oRes.ok) {
    const oData = await safeJson(oRes);
    lastHealthObsRows = oData.observations || [];
    if (document.getElementById('tabHealth').classList.contains('active')) {
      renderHealthCharts(lastHealthObsRows);
      healthChartsDirty = false;
    } else {
      healthChartsDirty = true;
    }
  } else {
    healthChartsDirty = true;
  }
  try { await loadAlerts(); } catch (_e) {}
}

async function pollPublicWeather(injectFault = false, advanceStation = false) {
  if (pubInFlight) return;
  pubInFlight = true;
  const btn = document.getElementById('btnPollPublic');
  const meta = document.getElementById('pubStreamMeta');
  const latBadge = document.getElementById('pubLatencyBadge');
  const clusterId = document.getElementById('pubClusterSel').value || 'default';
  const reqIdx = pubStationIdx;
  btn.disabled = true;
  try {
    const res = await fetch('/realtime/poll-public', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ cluster_id: clusterId, inject_fault: injectFault, station_index: reqIdx })
    });
    const data = await safeJson(res);
    if (!res.ok) {
      meta.textContent = data.error || 'Public API unavailable';
      showToast(data.error || 'Public Weather API error');
      return;
    }
    const stationCount = Math.max(1, Number(data.station_count) || (data.public_stations || []).length || 5);
    if (advanceStation) {
      pubStationIdx = (reqIdx + 1) % stationCount;
    }
    if (data.public_stations && data.public_stations.length) {
      sceneState.livePublicCluster = data.cluster_id || clusterId;
      sceneState.activeStationId = data.station_id;
      sceneState.stations = data.public_stations;
      if (window.__rebuild3DStations) window.__rebuild3DStations();
      const idx = Math.max(0, Math.min(data.public_stations.length - 1, Number(data.target_index) || 0));
      const tgt = data.public_stations[idx];
      document.getElementById('hudLegend').textContent = `${data.cluster_label || 'Live Cluster'} · Station: ${tgt.station_id} (${tgt.name || ''})`;
      document.getElementById('obsStation').value = tgt.station_id;
      document.getElementById('obsTemp').value = tgt.temperature_c;
      document.getElementById('obsPres').value = tgt.pressure_hpa;
      document.getElementById('obsRhum').value = tgt.relative_humidity_pct;
      renderObservationOutcome(data, tgt.temperature_c, tgt.pressure_hpa, tgt.relative_humidity_pct);
      pushLiveStreamEvent({
        timestamp: data.timestamp || tgt.timestamp || new Date().toISOString(),
        station_id: tgt.station_id || data.station_id,
        temp: tgt.temperature_c,
        pres: tgt.pressure_hpa,
        rhum: tgt.relative_humidity_pct,
        imp_temp: data.imputed_estimates?.temperature_c,
        is_anomaly: Boolean(data.is_anomaly),
        root_cause: data.root_cause || 'NORMAL',
        severity: data.severity || 'none',
        provider: data.provider || 'Live Feed'
      });
    }
    const rs = data.realtime_stats || {};
    meta.textContent = `${data.provider} · Station ${data.station_id} · Fetch ${data.fetch_ms} ms · Detect ${data.latency_ms} ms`;
    latBadge.textContent = `Stream mean: ${rs.mean_latency_ms ?? data.latency_ms} ms · p95: ${rs.p95_latency_ms ?? data.latency_ms} ms (${rs.total_processed ?? 1} events)`;
    await refreshLiveStreamState(data.station_id);
  } catch (err) {
    meta.textContent = 'Live poll error: ' + err;
  } finally {
    btn.disabled = false;
    pubInFlight = false;
    if (pubStreamActive) scheduleNextStreamTick();
  }
}

// ---------- Uploaded CSV Visualization Studio ----------
const uploadVizState = { data: null };

function cleanSensorValue(v, kind) {
  if (v === null || v === undefined || v === '') return null;
  const n = Number(v);
  if (!Number.isFinite(n)) return null;
  if (kind === 'temp') return (n <= -80 || n >= 85) ? null : n;
  if (kind === 'pres') return (n <= 500 || n >= 1150) ? null : n;
  if (kind === 'rhum') return (n < 0 || n > 105) ? null : n;
  return (n <= -90 || n >= 900) ? null : n;
}

function clearPlotlyPlaceholder(el) {
  if (el && !el.querySelector('.plot-container')) el.innerHTML = '';
}

function zNorm(arr) {
  const nums = arr.filter(v => v !== null && v !== undefined && Number.isFinite(v));
  if (!nums.length) return arr.map(() => null);
  const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
  const variance = nums.reduce((a, b) => a + (b - mean) * (b - mean), 0) / nums.length;
  const std = Math.sqrt(variance) || 1;
  return arr.map(v => (v === null || v === undefined || !Number.isFinite(v)) ? null : Number(((v - mean) / std).toFixed(3)));
}

function drawFallbackUploadChart(container, xLabels, obsVals, impVals, isAnom, unitLabel, heightPx = 350) {
  container.innerHTML = '';
  const canvas = document.createElement('canvas');
  const hCanvas = Number(heightPx) || 350;
  canvas.width = container.clientWidth || 720;
  canvas.height = hCanvas;
  canvas.style.width = '100%';
  canvas.style.height = hCanvas + 'px';
  container.appendChild(canvas);
  const ctx = canvas.getContext('2d');
  const pad = { t: 24, r: 24, b: 32, l: 56 };
  const w = canvas.width - pad.l - pad.r;
  const h = canvas.height - pad.t - pad.b;

  const allVals = [...obsVals, ...impVals].filter(v => v !== null && v !== undefined && Number.isFinite(v));
  if (!allVals.length) return;
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const span = (maxV - minV) || 1;
  const xPos = i => xLabels.length <= 1 ? (pad.l + w * 0.5) : (pad.l + (i / (xLabels.length - 1)) * w);
  const yPos = v => pad.t + (1 - (v - minV) / span) * h;

  ctx.strokeStyle = 'rgba(238,240,245,0.08)';
  ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const yy = pad.t + (k / 4) * h;
    ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(pad.l + w, yy); ctx.stroke();
    const val = (maxV - (k / 4) * span).toFixed(1);
    ctx.fillStyle = '#7a8296';
    ctx.font = '11px IBM Plex Mono, monospace';
    ctx.fillText(val, 6, yy + 4);
  }

  ctx.strokeStyle = '#4cc38a';
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  let impStarted = false;
  impVals.forEach((v, i) => {
    if (v === null || v === undefined || !Number.isFinite(v)) { impStarted = false; return; }
    if (!impStarted) { ctx.moveTo(xPos(i), yPos(v)); impStarted = true; }
    else ctx.lineTo(xPos(i), yPos(v));
  });
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  let started = false;
  obsVals.forEach((v, i) => {
    if (v === null || v === undefined || !Number.isFinite(v)) { started = false; return; }
    if (!started) { ctx.moveTo(xPos(i), yPos(v)); started = true; }
    else ctx.lineTo(xPos(i), yPos(v));
  });
  ctx.stroke();

  if (xLabels.length >= 2) {
    ctx.fillStyle = '#7a8296';
    ctx.font = '10px IBM Plex Mono, monospace';
    ctx.fillText(String(xLabels[0]).slice(0, 16), pad.l, canvas.height - 8);
    const endLbl = String(xLabels[xLabels.length - 1]).slice(0, 16);
    ctx.fillText(endLbl, Math.max(pad.l + 120, pad.l + w - 108), canvas.height - 8);
  }

  if (obsVals.length <= 24) {
    obsVals.forEach((v, i) => {
      if (v === null || !Number.isFinite(v)) return;
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.arc(xPos(i), yPos(v), 3.5, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  isAnom.forEach((flag, i) => {
    if (!flag) return;
    const v = (obsVals[i] !== null && Number.isFinite(obsVals[i])) ? obsVals[i] : impVals[i];
    if (v === null || !Number.isFinite(v)) return;
    ctx.fillStyle = '#e5484d';
    ctx.beginPath();
    ctx.arc(xPos(i), yPos(v), 5, 0, Math.PI * 2);
    ctx.fill();
  });

  ctx.fillStyle = '#a3a9b8';
  ctx.font = '11px IBM Plex Mono, monospace';
  ctx.fillText(unitLabel, pad.l, 14);
}

function selectUploadedStation(sid) {
  const sel = document.getElementById('uploadStationSel');
  if ([...sel.options].some(o => o.value === sid)) {
    sel.value = sid;
    renderUploadedStationChart();
  }
}

function renderUploadedStationChart() {
  const data = uploadVizState.data;
  if (!data || !data.series_by_station) return;
  const sid = document.getElementById('uploadStationSel').value;
  const param = document.getElementById('uploadParamSel').value;
  const s = data.series_by_station[sid];
  if (!s) return;

  // Highlight selected station row
  document.querySelectorAll('#uploadStationsBody tr').forEach(tr => {
    tr.classList.toggle('is-selected', tr.dataset.sid === sid);
  });

  const ts = s.timestamps || [];
  const anomIndices = (s.is_anomaly || []).map((flag, i) => flag ? i : -1).filter(i => i >= 0);
  const anomTs = anomIndices.map(i => ts[i]);
  const anomHover = anomIndices.map(i =>
    `${s.root_cause[i]} (${(s.severity[i] || '').toUpperCase()})<br>Score: ${s.anomaly_score[i]}<br>${s.explanation[i] || ''}`
  );

  const chartEl = document.getElementById('uploadChartDiv');
  const metaMap = {
    temp: {
      obs: (s.temp || []).map(v => cleanSensorValue(v, 'temp')),
      imp: (s.imputed_temp || []).map(v => cleanSensorValue(v, 'temp')),
      label: 'Temperature (°C)',
      impLabel: 'Self-healed Temp (°C)'
    },
    pres: {
      obs: (s.pres || []).map(v => cleanSensorValue(v, 'pres')),
      imp: (s.imputed_pres || []).map(v => cleanSensorValue(v, 'pres')),
      label: 'Pressure (hPa)',
      impLabel: 'Self-healed Pressure (hPa)'
    },
    rhum: {
      obs: (s.rhum || []).map(v => cleanSensorValue(v, 'rhum')),
      imp: (s.imputed_rhum || []).map(v => cleanSensorValue(v, 'rhum')),
      label: 'Relative Humidity (%)',
      impLabel: 'Self-healed Humidity (%)'
    }
  };

  if (!window.Plotly) {
    const info = metaMap[param] || metaMap.temp;
    drawFallbackUploadChart(chartEl, ts, info.obs, info.imp, s.is_anomaly || [], info.label);
    return;
  }

  clearPlotlyPlaceholder(chartEl);

  let traces = [];
  let yTitle = '';
  if (param === 'all') {
    yTitle = 'Z-score (normalized)';
    const zT = zNorm(metaMap.temp.obs);
    const zP = zNorm(metaMap.pres.obs);
    const zR = zNorm(metaMap.rhum.obs);
    traces = [
      { x: ts, y: zT, name: 'Temp (z)', type: 'scatter', mode: 'lines', line: { color: '#38bdf8', width: 1.8 } },
      { x: ts, y: zP, name: 'Pressure (z)', type: 'scatter', mode: 'lines', line: { color: '#a3a9b8', width: 1.4 } },
      { x: ts, y: zR, name: 'Humidity (z)', type: 'scatter', mode: 'lines', line: { color: '#4cc38a', width: 1.4 } },
      {
        x: anomTs,
        y: anomIndices.map(i => zT[i] ?? zP[i] ?? zR[i] ?? 0),
        text: anomHover,
        hoverinfo: 'x+text',
        name: 'Flagged anomaly',
        type: 'scatter',
        mode: 'markers',
        marker: { color: '#e5484d', size: 9, symbol: 'diamond' }
      }
    ];
  } else {
    const info = metaMap[param];
    yTitle = info.label;
    traces = [
      {
        x: ts,
        y: info.obs,
        name: info.label,
        type: 'scatter',
        mode: 'lines',
        line: { color: '#38bdf8', width: 1.8 }
      },
      {
        x: ts,
        y: info.imp,
        name: info.impLabel,
        type: 'scatter',
        mode: 'lines',
        line: { color: '#4cc38a', width: 1.3, dash: 'dot' }
      },
      {
        x: anomTs,
        y: anomIndices.map(i => (info.obs[i] !== null && info.obs[i] !== undefined) ? info.obs[i] : info.imp[i]),
        text: anomHover,
        hoverinfo: 'x+y+text',
        name: 'Flagged anomaly',
        type: 'scatter',
        mode: 'markers',
        marker: { color: '#e5484d', size: 9, symbol: 'diamond' }
      }
    ];
  }

  Plotly.newPlot('uploadChartDiv', traces, {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: '#07080d',
    font: { color: '#a3a9b8', family: 'IBM Plex Mono, monospace', size: 11 },
    margin: { t: 54, l: 56, r: 24, b: 44 },
    legend: { orientation: 'h', x: 0, xanchor: 'left', y: 1.03, yanchor: 'bottom', font: { color: '#eef0f5' } },
    xaxis: { gridcolor: 'rgba(238,240,245,0.06)', zeroline: false, automargin: true },
    yaxis: { title: { text: yTitle, standoff: 8 }, gridcolor: 'rgba(238,240,245,0.06)', zeroline: false, automargin: true }
  }, { responsive: true });
}

function renderUploadVisualization(data) {
  uploadVizState.data = data;
  document.getElementById('uploadEmptyState').style.display = 'none';
  document.getElementById('uploadVizBody').style.display = 'block';
  document.getElementById('uploadVizControls').style.display = 'flex';
  document.getElementById('uploadVizTitle').textContent = `Uploaded telemetry · ${data.source_name || 'dataset.csv'}`;

  // Upload KPI strip
  const ratePct = data.valid_rows ? ((100 * (data.alerts_generated || 0)) / data.valid_rows).toFixed(2) : '0.00';
  const kpiWrap = document.getElementById('uploadKpis');
  kpiWrap.style.display = 'grid';
  kpiWrap.innerHTML = `
    <div class="eval-item"><div class="kpi-lbl">Valid rows</div><div class="kpi-val">${data.valid_rows}</div></div>
    <div class="eval-item"><div class="kpi-lbl">Stations</div><div class="kpi-val">${(data.stations || []).length}</div></div>
    <div class="eval-item"><div class="kpi-lbl">Flagged</div><div class="kpi-val" style="color:${data.alerts_generated ? '#e5484d' : '#4cc38a'};">${data.alerts_generated}</div></div>
    <div class="eval-item"><div class="kpi-lbl">Anomaly rate</div><div class="kpi-val">${ratePct}%</div></div>
  `;

  // Populate uploaded station selector
  const stSel = document.getElementById('uploadStationSel');
  stSel.innerHTML = '';
  for (const sid of (data.stations || [])) {
    const opt = document.createElement('option');
    opt.value = sid;
    opt.textContent = sid;
    stSel.appendChild(opt);
  }

  // Root-cause ranked horizontal bars
  const causeDiv = document.getElementById('uploadCauseDiv');
  const rcEntries = Object.entries(data.root_cause_counts || {}).sort((a, b) => b[1] - a[1]);
  const totalAnom = Math.max(1, rcEntries.reduce((acc, [, cnt]) => acc + cnt, 0));
  if (!rcEntries.length) {
    causeDiv.innerHTML = '<div class="result-box" style="margin-top:0;">No anomalies detected across uploaded observations.</div>';
  } else {
    causeDiv.innerHTML = rcEntries.map(([cause, cnt]) => {
      const pct = Math.round((100 * cnt) / totalAnom);
      return `<div class="cause-item">
        <div class="cause-head"><span>${escHtml(cause)}</span><span class="mono">${cnt} (${pct}%)</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:${pct}%; background-color:#e5484d;"></div></div>
      </div>`;
    }).join('');
  }

  // Per-station summary rows
  const stBody = document.getElementById('uploadStationsBody');
  stBody.innerHTML = (data.station_summaries || []).map(st => `
    <tr class="is-clickable" data-sid="${escHtml(st.station_id)}" onclick="selectUploadedStation(this.dataset.sid)">
      <td class="mono">${escHtml(st.station_id)}</td>
      <td class="mono">${Number(st.row_count) || 0}</td>
      <td class="mono" style="color:${st.anomaly_count ? '#fca5a5' : '#86efac'};">${Number(st.anomaly_count) || 0} (${escHtml(st.anomaly_rate_pct)}%)</td>
      <td class="mono">${escHtml(st.temp_min ?? '--')}..${escHtml(st.temp_max ?? '--')}</td>
    </tr>
  `).join('');

  // Flagged anomalies table for this upload
  const anomBody = document.getElementById('uploadAnomBody');
  const anomList = data.anomalies || [];
  if (!anomList.length) {
    anomBody.innerHTML = '<tr><td colspan="8" class="meta-text">All uploaded readings verified normal.</td></tr>';
  } else {
    anomBody.innerHTML = anomList.map(a => `
      <tr>
        <td class="mono">${escHtml((a.timestamp || '').slice(0, 16).replace('T', ' '))}</td>
        <td class="mono">${escHtml(a.station_id)}</td>
        <td><span class="badge ${safeBadgeClass(a.severity)}">${escHtml(a.severity)}</span></td>
        <td>${escHtml(a.root_cause)}</td>
        <td class="mono">${Math.round((a.confidence || 0) * 100)}%</td>
        <td class="mono">${escHtml(a.temperature_c ?? 'null')}°C / ${escHtml(a.pressure_hpa ?? 'null')} / ${escHtml(a.relative_humidity_pct ?? 'null')}%</td>
        <td class="mono">${escHtml(a.imputed_temperature_c)}°C / ${escHtml(a.imputed_pressure_hpa)} / ${escHtml(a.imputed_relative_humidity_pct)}%</td>
        <td>${escHtml(a.explanation)}</td>
      </tr>
    `).join('');
  }

  // Auto-select station with most anomalies if available
  const topAnomStation = (data.station_summaries || []).slice().sort((a, b) => b.anomaly_count - a.anomaly_count)[0];
  if (topAnomStation && [...stSel.options].some(o => o.value === topAnomStation.station_id)) {
    stSel.value = topAnomStation.station_id;
  }
  renderUploadedStationChart();
}

async function uploadCsv() {
  const fileInput = document.getElementById('csvFile');
  const box = document.getElementById('uploadResult');
  const btn = document.getElementById('btnUploadCsv');
  if (!fileInput.files.length) {
    box.textContent = 'Choose a CSV file first.';
    return;
  }
  const file = fileInput.files[0];
  btn.disabled = true;
  btn.textContent = 'Scanning CSV...';
  try {
    const text = await file.text();
    const res = await fetch('/datasets/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ csv_text: text, source_name: file.name })
    });
    const data = await safeJson(res);
    if (!res.ok) {
      box.innerHTML = `<span class="badge critical">CSV error</span> ${escHtml(data.error || res.status)}`;
      return;
    }
    const stationSummary = (data.stations || []).map(escHtml).join(', ');
    box.innerHTML = `<span class="badge healthy">Done</span> Loaded <b class="mono">${Number(data.valid_rows) || 0}</b> rows across <span class="mono">[${stationSummary}]</span> · Flagged <b class="mono">${Number(data.alerts_generated) || 0}</b> anomalies`;
    renderUploadVisualization(data);
    showToast(`Scanned ${file.name} (${data.valid_rows} rows, ${data.alerts_generated} anomalies)`);
    await refreshAll(false);
  } catch (err) {
    box.innerHTML = `<span class="badge critical">Upload failed</span> ${escHtml(err)}`;
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg> Upload &amp; scan CSV';
  }
}

async function loadMetricsAndStations(preferredStationId = null) {
  const safeFetch = (url) => fetch(url).catch(() => ({ ok: false, json: async () => ({}) }));
  const [mRes, sRes, eRes, metaRes] = await Promise.all([
    safeFetch('/metrics'),
    safeFetch('/stations'),
    safeFetch('/esp32/info'),
    safeFetch('/stations/metadata')
  ]);
  const mData = mRes.ok ? await safeJson(mRes) : {};
  const sData = sRes.ok ? await safeJson(sRes) : {};
  const eData = eRes.ok ? await safeJson(eRes) : {};
  if (metaRes.ok && !sceneState.livePublicCluster) {
    const metaJson = await safeJson(metaRes);
    if (metaJson.stations && metaJson.stations.length) {
      sceneState.stations = metaJson.stations;
      if (window.__rebuild3DStations) window.__rebuild3DStations();
    }
  }

  const inner = mData.metrics || {};
  const m = inner.metrics || inner;
  const b = inner.baseline_comparison || mData.baseline_comparison || {};
  const imp = inner.imputation_rmse || {};
  if (m && typeof m.f1 === 'number') {
    const f1Pct = (m.f1 * 100).toFixed(1);
    const prAuc = typeof m.pr_auc === 'number' ? m.pr_auc.toFixed(2) : '--';
    const precPct = typeof m.precision === 'number' ? (m.precision * 100).toFixed(1) : '--';
    const recPct = typeof m.recall === 'number' ? (m.recall * 100).toFixed(1) : '--';
    const rocAuc = typeof m.roc_auc === 'number' ? m.roc_auc.toFixed(3) : '--';
    const baseF1 = ((b.baseline_f1 || 0) * 100).toFixed(1);
    const deltaF1 = ((m.f1 - (b.baseline_f1 || 0)) * 100).toFixed(1);

    const mccVal = typeof m.mcc === 'number' ? m.mcc.toFixed(3) : '--';
    const f05Val = typeof m.f05 === 'number' ? (m.f05 * 100).toFixed(1) + '%' : '--';
    const f2Val = typeof m.f2 === 'number' ? (m.f2 * 100).toFixed(1) + '%' : '--';
    const prLift = typeof m.pr_auc_lift === 'number' ? `${m.pr_auc_lift}x` : '--';
    const evF1Val = typeof m.event_f1 === 'number' ? (m.event_f1 * 100).toFixed(1) + '%' : '--';
    const evRecVal = typeof m.event_recall === 'number' ? (m.event_recall * 100).toFixed(1) + '%' : '--';
    const oneF1Val = typeof m.oneliner_f1 === 'number' ? (m.oneliner_f1 * 100).toFixed(1) + '%' : '--';

    document.getElementById('kpiPerf').textContent = `${f1Pct}% / ${prAuc}`;
    document.getElementById('kpiPerfSub').textContent = `P ${precPct}% · R ${recPct}% · MCC ${mccVal} · ROC ${rocAuc}`;
    document.getElementById('kpiWeatherFA').textContent = `${m.weather_false_alarms || 0} / ${m.weather_event_hours || 0}`;
    document.getElementById('kpiBaseline').textContent = `Baseline made ${b.baseline_weather_false_alarms || 0} false alarms`;
    document.getElementById('evalSummary').innerHTML = `
      <div class="eval-item"><div class="kpi-lbl">Precision / Recall / F1</div><div class="kpi-val">${precPct}% · ${recPct}% · ${f1Pct}%</div></div>
      <div class="eval-item"><div class="kpi-lbl">MCC / F0.5 / F2</div><div class="kpi-val">${mccVal} · ${f05Val} · ${f2Val}</div></div>
      <div class="eval-item"><div class="kpi-lbl">ROC-AUC / PR-AUC (Lift)</div><div class="kpi-val">${rocAuc} · ${typeof m.pr_auc === 'number' ? m.pr_auc.toFixed(4) : '--'} (${prLift})</div></div>
      <div class="eval-item"><div class="kpi-lbl">Event-Level F1 / Recall (Wu-Keogh)</div><div class="kpi-val">${evF1Val} · ${evRecVal}</div></div>
      <div class="eval-item"><div class="kpi-lbl">vs Threshold / 1-Line Baselines</div><div class="kpi-val">${baseF1}% (+${deltaF1} pts) · 1-Line ${oneF1Val}</div></div>
      <div class="eval-item"><div class="kpi-lbl">Imputation RMSE (T / P / RH)</div><div class="kpi-val">${imp.temp ?? '--'} °C · ${imp.pres ?? '--'} hPa · ${imp.rhum ?? '--'}%</div></div>
    `;
  }

  if (eData && eData.node_count !== undefined) {
    const latText = eData.estimated_latency_us ? `${eData.estimated_latency_us} us · ${eData.estimated_energy_uj ?? '--'} uJ` : 'Local ESP32 node';
    const prText = eData.edge_pr_auc ? `PR-AUC ${Number(eData.edge_pr_auc).toFixed(3)} · MCC ${Number(eData.edge_mcc || 0).toFixed(3)}` : 'Zero dynamic alloc';
    const txSaveText = typeof eData.adaptive_tx_savings_pct === 'number' ? ` · ${eData.adaptive_tx_savings_pct.toFixed(1)}% LoRa/WiFi TX saved` : '';
    const kfTag = eData.kf_glr_enabled ? ' + KF-GLR' : '';
    document.getElementById('edgeKpis').innerHTML = `
      <div class="card"><div class="kpi-lbl">Model footprint</div><div class="kpi-val">${eData.estimated_flash_bytes} B</div><div class="meta-text">Flash${kfTag}</div></div>
      <div class="card"><div class="kpi-lbl">RAM usage</div><div class="kpi-val">${eData.estimated_ram_bytes} B</div><div class="meta-text">${prText}${txSaveText}</div></div>
      <div class="card"><div class="kpi-lbl">Tree size</div><div class="kpi-val">${eData.node_count} nodes</div><div class="meta-text">Max depth ${eData.tree_depth}</div></div>
      <div class="card"><div class="kpi-lbl">Edge held-out F1</div><div class="kpi-val">${(eData.edge_binary_f1 * 100).toFixed(1)}%</div><div class="meta-text">${latText}</div></div>
    `;
    document.getElementById('edgePreview').textContent = eData.header_preview || '';
  }

  const sel = document.getElementById('activeStation');
  const prev = sel.value;
  sel.innerHTML = '';
  let totalObs = 0, totalAnom = 0;
  for (const st of (sData.stations || [])) {
    totalObs += st.observation_count;
    totalAnom += st.anomaly_count;
    const opt = document.createElement('option');
    opt.value = st.station_id;
    opt.textContent = `Station ${st.station_id} (${st.observation_count} readings)`;
    sel.appendChild(opt);
  }
  if (preferredStationId && [...sel.options].some(o => o.value === preferredStationId)) {
    sel.value = preferredStationId;
  } else if (prev && [...sel.options].some(o => o.value === prev)) {
    sel.value = prev;
  }
  sceneState.activeStationId = sel.value || sceneState.activeStationId;
  animateNumber(document.getElementById('kpiObs'), totalObs, '', 0);
  document.getElementById('kpiAlerts').textContent = `${totalAnom} anomalies detected across network`;
}

function applyStationHealthUi(h) {
  if (!h || h.overall_score === undefined) return;
  const cls = h.overall_status === 'HEALTHY' ? 'healthy' : 'degrading';
  document.getElementById('kpiHealth').innerHTML = `${escHtml(h.overall_score)}% <span class="badge ${cls}">${escHtml(h.overall_status)}</span>`;
  const ps = h.parameter_scores || {};
  const minRulTxt = (h.min_rul_hours !== undefined && h.min_rul_hours !== null)
    ? ` · Min RUL ${h.min_rul_hours}h (${h.adaptive_sampling_mode || 'SPARSE_NORMAL'})`
    : '';
  document.getElementById('kpiHealthParams').textContent = `Temp ${ps.temp}% · Pres ${ps.pres}% · Hum ${ps.rhum}%${minRulTxt}`;

  const names = { temp: 'Temperature sensor (°C)', pres: 'Pressure sensor (hPa)', rhum: 'Humidity sensor (%)' };
  const ruls = h.estimated_rul_hours || {};
  document.getElementById('healthCards').innerHTML = ['temp', 'pres', 'rhum'].map(k => {
    const sc = Number(ps[k]) || 0;
    const color = sc >= 85 ? '#4cc38a' : sc >= 65 ? '#eab308' : '#e5484d';
    const st = (h.parameter_statuses || {})[k] || 'HEALTHY';
    const rulVal = ruls[k];
    const rulDisplay = (rulVal !== undefined && rulVal !== null) ? `${escHtml(rulVal)} h` : '--';
    return `<div class="card">
      <div class="kpi-lbl">${names[k]}</div>
      <div class="kpi-val">${sc}% <span class="badge ${st === 'HEALTHY' ? 'healthy' : 'degrading'}">${escHtml(st)}</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${Math.max(0, Math.min(100, sc))}%; background-color:${color};"></div></div>
      <div class="meta-text" style="margin-top:6px;">Kalman-Wiener Est. RUL: <span class="mono">${rulDisplay}</span></div>
    </div>`;
  }).join('');
  document.getElementById('maintList').innerHTML = (h.maintenance_actions || []).map(a => `<li>${escHtml(a)}</li>`).join('');
}

function renderHealthCharts(rows) {
  if (!rows) return;
  const chartDiv = document.getElementById('chartDiv');
  const p3dDiv = document.getElementById('phase3dDiv');
  if (!rows.length) {
    if (chartDiv) chartDiv.innerHTML = '<div class="result-box">No observations stored for this station yet. Poll live feed or run a simulation to stream data.</div>';
    if (p3dDiv) p3dDiv.innerHTML = '<div class="result-box">Waiting for observations on this station to plot 3D phase space.</div>';
    return;
  }
  const ts = rows.map(r => r.timestamp);
  const cleanTemps = rows.map(r => cleanSensorValue(r.temperature_c, 'temp'));
  const cleanImpTemps = rows.map(r => cleanSensorValue(r.imputed_temperature_c, 'temp'));
  const cleanPres = rows.map(r => cleanSensorValue(r.pressure_hpa, 'pres'));
  const cleanRhum = rows.map(r => cleanSensorValue(r.relative_humidity_pct, 'rhum'));

  if (!window.Plotly) {
    drawFallbackUploadChart(
      chartDiv,
      ts,
      cleanTemps,
      cleanImpTemps,
      rows.map(r => Boolean(r.is_anomaly)),
      'Temperature (°C)'
    );
    if (p3dDiv) p3dDiv.innerHTML = '<div class="result-box">3D Plotly library unavailable offline; 2D time-series telemetry rendered above.</div>';
    return;
  }

  clearPlotlyPlaceholder(chartDiv);
  clearPlotlyPlaceholder(p3dDiv);

  const normRows = rows.filter(r =>
    !r.is_anomaly &&
    cleanSensorValue(r.temperature_c, 'temp') !== null &&
    cleanSensorValue(r.pressure_hpa, 'pres') !== null &&
    cleanSensorValue(r.relative_humidity_pct, 'rhum') !== null
  );
  const anomRows = rows.filter(r => r.is_anomaly);
  const traceMode = rows.length <= 48 ? 'lines+markers' : 'lines';

  // Keep right-hand axes hidden until Pressure / Humidity traces are toggled active in legend,
  // and separate yaxis2 / yaxis3 cleanly when both are enabled at once.
  const prevData = chartDiv.data || [];
  const presVisible = prevData[3]?.visible ?? 'legendonly';
  const rhumVisible = prevData[4]?.visible ?? 'legendonly';
  const isShown = (vis) => vis !== 'legendonly' && vis !== false;
  const showP = isShown(presVisible);
  const showR = isShown(rhumVisible);
  const showBothRight = showP && showR;

  Plotly.react('chartDiv', [
    { x: ts, y: cleanTemps, connectgaps: false, name: 'Temp (°C)', type: 'scatter', mode: traceMode, line: { color: '#38bdf8', width: 1.8 }, marker: { size: 5 } },
    {
      x: anomRows.map(r => r.timestamp),
      y: anomRows.map(r => cleanSensorValue(r.temperature_c, 'temp') ?? cleanSensorValue(r.imputed_temperature_c, 'temp')),
      text: anomRows.map(r => `${r.probable_category || 'Anomaly'} · Raw ${fmtVal(r.temperature_c)}°C -> Est ${fmtVal(r.imputed_temperature_c)}°C`),
      name: 'Flagged',
      type: 'scatter',
      mode: 'markers',
      marker: { color: '#e5484d', size: 8, symbol: 'diamond' }
    },
    { x: anomRows.map(r => r.timestamp), y: anomRows.map(r => cleanSensorValue(r.imputed_temperature_c, 'temp')), name: 'Corrected', type: 'scatter', mode: 'markers', marker: { color: '#4cc38a', size: 7 } },
    { x: ts, y: cleanPres, connectgaps: false, name: 'Pressure (hPa)', yaxis: 'y2', type: 'scatter', mode: traceMode, line: { color: '#a3a9b8', width: 1.2 }, marker: { size: 4 }, visible: presVisible },
    { x: ts, y: cleanRhum, connectgaps: false, name: 'Humidity (%)', yaxis: 'y3', type: 'scatter', mode: traceMode, line: { color: '#2dd4bf', width: 1.2 }, marker: { size: 4 }, visible: rhumVisible }
  ], {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: '#07080d',
    font: { color: '#a3a9b8', family: 'IBM Plex Mono, monospace', size: 11 },
    margin: { t: 54, l: 54, r: showBothRight ? 74 : ((showP || showR) ? 62 : 24), b: 48 },
    legend: { orientation: 'h', x: 0, xanchor: 'left', y: 1.03, yanchor: 'bottom', font: { color: '#eef0f5', size: 11 } },
    xaxis: { domain: showBothRight ? [0.0, 0.85] : [0.0, 1.0], gridcolor: 'rgba(238,240,245,0.06)', automargin: true },
    yaxis: { title: { text: 'Temp (°C)', standoff: 8 }, gridcolor: 'rgba(238,240,245,0.06)', automargin: true },
    yaxis2: { title: { text: 'Pressure (hPa)', standoff: 8 }, overlaying: 'y', side: 'right', showgrid: false, visible: showP, titlefont: { color: '#a3a9b8' }, tickfont: { color: '#a3a9b8' }, automargin: true },
    yaxis3: { title: { text: 'Humidity (%)', standoff: 8 }, overlaying: 'y', side: 'right', showgrid: false, visible: showR, anchor: showBothRight ? 'free' : 'x', position: showBothRight ? 0.98 : 1.0, range: [0, 105], titlefont: { color: '#2dd4bf' }, tickfont: { color: '#2dd4bf' }, automargin: true }
  }, { responsive: true });

  if (!chartDiv._skyguardRightAxisHooked && typeof chartDiv.on === 'function') {
    chartDiv._skyguardRightAxisHooked = true;
    chartDiv.on('plotly_restyle', () => {
      const d = chartDiv.data || [];
      const pOn = isShown(d[3]?.visible);
      const rOn = isShown(d[4]?.visible);
      const both = pOn && rOn;
      Plotly.relayout(chartDiv, {
        'xaxis.domain': both ? [0.0, 0.85] : [0.0, 1.0],
        'margin.r': both ? 74 : ((pOn || rOn) ? 62 : 24),
        'yaxis2.visible': pOn,
        'yaxis3.visible': rOn,
        'yaxis3.anchor': both ? 'free' : 'x',
        'yaxis3.position': both ? 0.98 : 1.0
      });
    });
  }

  Plotly.react('phase3dDiv', [
    {
      x: normRows.map(r => cleanSensorValue(r.temperature_c, 'temp')),
      y: normRows.map(r => cleanSensorValue(r.pressure_hpa, 'pres')),
      z: normRows.map(r => cleanSensorValue(r.relative_humidity_pct, 'rhum')),
      mode: 'markers',
      type: 'scatter3d',
      name: 'Normal observations',
      marker: { size: 3.0, color: '#38bdf8', opacity: 0.55 }
    },
    {
      x: anomRows.map(r => cleanSensorValue(r.temperature_c, 'temp') ?? cleanSensorValue(r.imputed_temperature_c, 'temp')),
      y: anomRows.map(r => cleanSensorValue(r.pressure_hpa, 'pres') ?? cleanSensorValue(r.imputed_pressure_hpa, 'pres')),
      z: anomRows.map(r => cleanSensorValue(r.relative_humidity_pct, 'rhum') ?? cleanSensorValue(r.imputed_relative_humidity_pct, 'rhum')),
      text: anomRows.map(r => `${r.probable_category}: ${r.explanation}`),
      mode: 'markers',
      type: 'scatter3d',
      name: 'Detected anomalies',
      marker: { size: 6.0, color: '#e5484d', symbol: 'diamond', opacity: 0.95 }
    },
    {
      x: anomRows.map(r => cleanSensorValue(r.imputed_temperature_c, 'temp')),
      y: anomRows.map(r => cleanSensorValue(r.imputed_pressure_hpa, 'pres')),
      z: anomRows.map(r => cleanSensorValue(r.imputed_relative_humidity_pct, 'rhum')),
      mode: 'markers',
      type: 'scatter3d',
      name: 'Self-healed estimates',
      marker: { size: 4.5, color: '#4cc38a', opacity: 0.85 }
    }
  ], {
    paper_bgcolor: 'rgba(0,0,0,0)',
    font: { color: '#a3a9b8', family: 'IBM Plex Mono, monospace', size: 11 },
    margin: { t: 44, l: 0, r: 0, b: 10 },
    legend: { orientation: 'h', x: 0, xanchor: 'left', y: 1.02, yanchor: 'bottom', font: { color: '#eef0f5' } },
    scene: {
      xaxis: { title: 'Temp (°C)', gridcolor: 'rgba(238,240,245,0.10)', backgroundcolor: '#07080d' },
      yaxis: { title: 'Pressure (hPa)', gridcolor: 'rgba(238,240,245,0.10)', backgroundcolor: '#07080d' },
      zaxis: { title: 'Humidity (%)', gridcolor: 'rgba(238,240,245,0.10)', backgroundcolor: '#07080d' }
    }
  }, { responsive: true });
}

async function refreshStationView(update3d = true) {
  const sid = document.getElementById('activeStation').value;
  if (!sid) return;
  document.getElementById('obsStation').value = sid;
  sceneState.activeStationId = sid;
  if (update3d && window.__rebuild3DStations) window.__rebuild3DStations();
  const safeFetch = (url) => fetch(url).catch(() => ({ ok: false, json: async () => ({}) }));
  const [hRes, oRes, dRes] = await Promise.all([
    safeFetch(`/stations/${encodeURIComponent(sid)}/health`),
    safeFetch(`/observations?station_id=${encodeURIComponent(sid)}&limit=300`),
    safeFetch(`/disaster/status?station_id=${encodeURIComponent(sid)}`)
  ]);
  if (dRes.ok && update3d) {
    const dData = await safeJson(dRes);
    updateDisasterBanner(dData);
  }
  if (hRes.ok) {
    const h = await safeJson(hRes);
    applyStationHealthUi(h);
  }
  if (oRes.ok) {
    const oData = await safeJson(oRes);
    const rows = oData.observations || [];
    lastHealthObsRows = rows;
    if (!liveStreamHistory.length && rows.length) {
      for (const r of rows) {
        if (!String(r.timestamp || '').startsWith('2025-')) {
          liveStreamHistory.push({
            timestamp: r.timestamp,
            station_id: r.station_id || sid,
            temp: r.temperature_c,
            pres: r.pressure_hpa,
            rhum: r.relative_humidity_pct,
            imp_temp: r.imputed_temperature_c,
            is_anomaly: Boolean(r.is_anomaly),
            root_cause: r.root_cause || 'NORMAL',
            severity: r.severity || 'none',
            provider: 'Recorded Stream'
          });
        }
      }
      while (liveStreamHistory.length > 60) liveStreamHistory.shift();
      if (liveStreamHistory.length) renderLiveStreamPanel();
    }
    if (rows.length && update3d) {
      const last = rows[rows.length - 1];
      set3DMode(
        last.is_anomaly ? 'fault' : 'normal',
        `T: ${last.temperature_c ?? '--'} °C · P: ${last.pressure_hpa ?? '--'} hPa · RH: ${last.relative_humidity_pct ?? '--'} %`
      );
    }
    if (document.getElementById('tabHealth').classList.contains('active') && window.Plotly) {
      renderHealthCharts(rows);
      healthChartsDirty = false;
    } else {
      healthChartsDirty = true;
    }
  }
}

function resetAlertFilters() {
  const scopeEl = document.getElementById('fltScope');
  if (scopeEl) scopeEl.value = 'all';
  document.getElementById('fltSeverity').value = '';
  document.getElementById('fltStatus').value = '';
  loadAlerts();
}

async function loadAlerts(retryAttempt = 0) {
  const p = new URLSearchParams();
  const scope = document.getElementById('fltScope')?.value || 'all';
  const sev = document.getElementById('fltSeverity').value;
  const st = document.getElementById('fltStatus').value;
  if (scope === 'live') p.set('live_only', '1');
  if (sev) p.set('severity', sev);
  if (st) p.set('status', st);
  p.set('limit', '50');
  const tbody = document.getElementById('alertsBody');
  const countBadge = document.getElementById('alertsCountBadge');
  try {
    const res = await fetch('/alerts?' + p.toString(), { cache: 'no-store' });
    if (res.status === 503 && retryAttempt < 6) {
      if (countBadge) countBadge.textContent = 'warming up...';
      tbody.innerHTML = '<tr><td colspan="10" class="meta-text" style="padding:16px;text-align:center;">Models warming up on cloud server, loading alerts automatically...</td></tr>';
      setTimeout(() => loadAlerts(retryAttempt + 1), 1500);
      return;
    }
    const data = await safeJson(res);
    if (!res.ok) {
      if (countBadge) countBadge.textContent = 'error loading alerts';
      tbody.innerHTML = `<tr><td colspan="10" class="meta-text" style="padding:16px;text-align:center;">Failed to load alerts (${escHtml(data.error || res.status)}). <button class="secondary compact" style="margin-left:8px;" onclick="loadAlerts()">Retry</button></td></tr>`;
      return;
    }
    const alerts = data.alerts || [];
    const filterParts = [];
    if (scope === 'live') filterParts.push('live only');
    if (sev) filterParts.push(`severity: ${sev}`);
    if (st) filterParts.push(`status: ${st}`);
    if (countBadge) {
      countBadge.textContent = `${alerts.length} shown` + (filterParts.length ? ` (${filterParts.join(', ')})` : '');
    }
    tbody.innerHTML = '';
    if (!alerts.length) {
      const resetBtn = (scope === 'live' || sev || st)
        ? ' <button class="secondary compact" style="margin-left:8px;" onclick="resetAlertFilters()">Show all alerts</button>'
        : '';
      tbody.innerHTML = `<tr><td colspan="10" class="meta-text" style="padding:18px;text-align:center;">No anomaly alerts found${filterParts.length ? ' for ' + escHtml(filterParts.join(' & ')) : ' yet'}.${resetBtn}</td></tr>`;
      return;
    }
    for (const a of alerts) {
      const obs = a.observed_values || {};
      const imp = a.imputed_values || {};
      const tsStr = String(a.timestamp || '');
      const isArchive = tsStr.startsWith('2025-');
      const originBadge = isArchive
        ? '<span class="badge none" style="margin-left:6px;opacity:0.65;">2025 archive</span>'
        : '<span class="badge low" style="margin-left:6px;">LIVE</span>';
      const statusLower = String(a.status || 'new').toLowerCase();
      const canAck = statusLower === 'new';
      const canResolve = statusLower !== 'resolved';
      const statusCls = statusLower === 'resolved' ? 'healthy' : (statusLower === 'acknowledged' ? 'low' : 'medium');
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td class="mono">${escHtml(tsStr.slice(0, 16).replace('T', ' '))}${originBadge}</td>
        <td class="mono">${escHtml(a.station_id)}</td>
        <td><span class="badge ${safeBadgeClass(a.severity)}">${escHtml(a.severity)}</span></td>
        <td>${escHtml(a.root_cause)}</td>
        <td class="mono">${Math.round((a.confidence || 0) * 100)}%</td>
        <td class="mono">${fmtVal(obs.temperature_c)}°C / ${fmtVal(obs.pressure_hpa)} / ${fmtVal(obs.relative_humidity_pct)}%</td>
        <td class="mono">${fmtVal(imp.temperature_c)}°C / ${fmtVal(imp.pressure_hpa)} / ${fmtVal(imp.relative_humidity_pct)}%</td>
        <td>${escHtml(a.explanation)}</td>
        <td><span class="badge ${statusCls}">${escHtml(statusLower)}</span></td>
        <td style="white-space:nowrap;">
          <button class="secondary compact" ${canAck ? '' : 'disabled'} onclick="updateAlert(${Number(a.alert_id)}, 'acknowledged')">Ack</button>
          <button class="ok compact" ${canResolve ? '' : 'disabled'} onclick="updateAlert(${Number(a.alert_id)}, 'resolved')">Resolve</button>
        </td>`;
      tbody.appendChild(tr);
    }
  } catch (err) {
    if (countBadge) countBadge.textContent = 'offline';
    tbody.innerHTML = `<tr><td colspan="10" class="meta-text" style="padding:16px;text-align:center;">Could not fetch alerts (${escHtml(err)}). <button class="secondary compact" style="margin-left:8px;" onclick="loadAlerts()">Retry</button></td></tr>`;
  }
}

async function updateAlert(id, status) {
  try {
    const res = await fetch('/alerts/' + id, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status, operator_note: 'Updated in SkyGuard AI' })
    });
    const data = await safeJson(res);
    if (!res.ok) {
      showToast('Alert update error: ' + (data.error || res.status));
      return;
    }
    showToast(`Alert #${id} marked ${status}`);
    await loadAlerts();
  } catch (err) {
    showToast('Alert update failed: ' + err);
  }
}

function exportCsv() {
  const p = new URLSearchParams();
  const scope = document.getElementById('fltScope')?.value || 'all';
  const sev = document.getElementById('fltSeverity').value;
  const st = document.getElementById('fltStatus').value;
  if (scope === 'live') p.set('live_only', '1');
  if (sev) p.set('severity', sev);
  if (st) p.set('status', st);
  window.location = '/alerts/export?' + p.toString();
}

async function refreshAll(notify = false, update3d = true, preferredStationId = null) {
  await Promise.allSettled([
    loadAlerts().catch(err => console.error('Failed loading alerts:', err)),
    (async () => {
      try {
        await loadMetricsAndStations(preferredStationId);
      } catch (err) {
        console.error('Failed loading metrics/stations:', err);
      }
      try {
        await refreshStationView(update3d);
      } catch (err) {
        console.error('Failed refreshing station view:', err);
      }
    })()
  ]);
  if (notify) showToast('Telemetry refreshed');
}

async function boot() {
  const bootFailsafe = setTimeout(() => finishBoot(), 4000);
  try {
    setBoot(25, 'Initializing spatial mesh...');
    try {
      init3DViewport();
    } catch (err) {
      console.error('3D viewport init fallback:', err);
    }
    setBoot(60, 'Loading station health & telemetry...');
    await refreshAll(false);
    setBoot(90, 'Ready');
  } catch (err) {
    console.error('Startup error:', err);
  } finally {
    clearTimeout(bootFailsafe);
    finishBoot();
  }
}
if (document.readyState === 'loading') {
  window.addEventListener('DOMContentLoaded', () => { boot(); });
} else {
  boot();
}
</script>
</body>
</html>
"""
