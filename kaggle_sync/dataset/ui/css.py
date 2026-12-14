"""Pure custom CSS for AI Courtroom Arena (zero visible Gradio UI chrome, system fonts, high contrast)."""

import gradio as gr

COURTROOM_THEME = gr.themes.Base(
    primary_hue="amber",
    neutral_hue="slate",
    font=["system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
).set(
    body_background_fill="#0f1420",
    body_text_color="#eef1f7",
)

COURTROOM_CSS = """
:root {
  --bg-navy: #0f1420;
  --surface: #141c2c;
  --surface-2: #182236;
  --input-bg: #0b101a;
  --brass: #b8925a;
  --brass-bright: #f3c677;
  --parchment: #f4ead2;
  --ink: #1a1d24;
  --burgundy: #8b2e2e;
  --defence-blue: #2e4a7a;
  --text-main: #eef1f7;
  --text-muted: #c5ccd9;
  --border-subtle: rgba(184, 146, 90, 0.28);
}

/* Strip all Gradio outer chrome, padding, borders, and footer */
html, body, gradio-app, .gradio-container, .gradio-container > .main,
.gradio-container .wrap, .gradio-container .contain,
#courtroom-app-root, #courtroom-app-root > .prose {
  background: var(--bg-navy) !important;
  color: var(--text-main) !important;
  margin: 0 !important;
  padding: 0 !important;
  max-width: 100% !important;
  width: 100% !important;
  border: none !important;
  box-shadow: none !important;
}

footer {
  display: none !important;
}

.gr-bridge-hidden {
  position: fixed !important;
  left: -9999px !important;
  top: -9999px !important;
  width: 0 !important;
  height: 0 !important;
  max-height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  border: 0 !important;
  overflow: hidden !important;
  opacity: 0 !important;
  pointer-events: none !important;
  user-select: none !important;
  clip-path: inset(50%) !important;
}

/* Custom App Shell */
.ca-shell {
  min-height: 100vh;
  background: var(--bg-navy);
  color: var(--text-main);
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  font-size: 16px;
  line-height: 1.55;
}

.ca-shell *, .ca-shell *::before, .ca-shell *::after {
  box-sizing: border-box;
}

.ca-shell button:focus-visible,
.ca-shell input:focus-visible,
.ca-shell textarea:focus-visible,
.ca-shell select:focus-visible,
.ca-shell summary:focus-visible,
.ca-shell [tabindex]:focus-visible {
  outline: 3px solid var(--brass);
  outline-offset: 2px;
}

/* Header */
.court-header {
  background: radial-gradient(ellipse at 50% 0%, rgba(184, 146, 90, 0.18) 0%, rgba(15, 20, 32, 0) 70%), #131a29;
  border-bottom: 2px solid var(--brass);
  padding: 14px 28px;
}

.ca-header-inner {
  max-width: 1440px;
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px 24px;
}

.court-header-title {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.5rem;
  font-weight: 700;
  color: var(--brass);
  letter-spacing: 0.03em;
}

.court-header-tagline {
  color: var(--text-main);
  font-size: 1rem;
}

.court-disclaimer {
  color: var(--text-muted);
  font-size: 0.88rem;
}

/* Custom Top Nav */
.ca-nav-wrap {
  background: #111826;
  border-bottom: 1px solid var(--border-subtle);
  padding: 0 28px;
}

.ca-nav {
  max-width: 1440px;
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.ca-tab-btn {
  background: transparent;
  border: none;
  border-bottom: 3px solid transparent;
  color: var(--text-muted);
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1rem;
  padding: 12px 18px;
  cursor: pointer;
  transition: color 150ms ease, border-color 150ms ease;
}

.ca-tab-btn:hover {
  color: var(--text-main);
}

.ca-tab-btn.active {
  color: var(--brass-bright);
  border-bottom-color: var(--brass);
  font-weight: 700;
}

/* Main Content */
.ca-main {
  max-width: 1440px;
  margin: 0 auto;
  padding: 18px 28px 36px 28px;
}

.ca-tab-panel {
  display: none;
}

.ca-tab-panel.active {
  display: block;
}

.ca-tab-disclaimer {
  color: var(--text-muted);
  font-size: 0.9rem;
  margin: 0 0 14px 0;
}

/* 3-Column Trial Grid */
.ca-trial-grid {
  display: grid;
  grid-template-columns: 330px minmax(0, 1fr) 310px;
  gap: 18px;
  align-items: start;
}

@media (max-width: 1080px) {
  .ca-trial-grid {
    grid-template-columns: 1fr;
  }
}

.ca-panel {
  background: var(--surface);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 16px;
}

.ca-panel h2, .ca-panel h3, .ca-section-title {
  font-family: Georgia, "Times New Roman", serif;
  color: var(--brass);
  margin: 0 0 12px 0;
  font-size: 1.15rem;
}

/* Form Controls */
.ca-label {
  display: block;
  color: var(--brass);
  font-size: 0.9rem;
  font-weight: 600;
  margin: 10px 0 6px 0;
}

.ca-select, .ca-textarea, .ca-input {
  width: 100%;
  background: var(--input-bg);
  color: var(--text-main);
  border: 1px solid rgba(184, 146, 90, 0.38);
  border-radius: 6px;
  padding: 10px 12px;
  font-family: inherit;
  font-size: 1rem;
}

.ca-textarea {
  resize: vertical;
  min-height: 92px;
}

.ca-char-count {
  text-align: right;
  font-size: 0.85rem;
  color: var(--text-muted);
  margin-top: 4px;
}

.ca-note {
  color: var(--text-muted);
  font-size: 0.9rem;
  margin: 8px 0;
}

/* Buttons */
.ca-btn-primary {
  width: 100%;
  background: var(--brass);
  color: var(--bg-navy);
  border: 1px solid var(--brass-bright);
  border-radius: 6px;
  padding: 11px 16px;
  font-size: 1rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  cursor: pointer;
  margin-top: 8px;
}

.ca-btn-primary:hover:not(:disabled) {
  background: #c8a269;
}

.ca-btn-primary:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.ca-btn-secondary {
  background: var(--surface-2);
  color: var(--text-main);
  border: 1px solid rgba(184, 146, 90, 0.45);
  border-radius: 6px;
  padding: 9px 14px;
  font-size: 0.95rem;
  cursor: pointer;
}

.ca-btn-secondary:hover:not(:disabled) {
  background: #202c44;
}

.ca-btn-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 10px;
}

.ca-radio-group {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin-top: 6px;
}

.ca-radio-opt {
  display: flex;
  align-items: center;
  gap: 8px;
  background: var(--input-bg);
  border: 1px solid rgba(184, 146, 90, 0.25);
  border-radius: 6px;
  padding: 7px 10px;
  cursor: pointer;
  font-size: 0.95rem;
}

.ca-stack-meta {
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid var(--border-subtle);
  font-size: 0.88rem;
  color: var(--text-muted);
}

.ca-stack-meta code {
  color: var(--brass-bright);
}

/* Stage Progress */
.stage-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 10px 12px;
  background: var(--input-bg);
  border: 1px solid var(--border-subtle);
  border-radius: 6px;
  margin-bottom: 12px;
}

.stage-step {
  padding: 4px 10px;
  border-radius: 4px;
  font-size: 0.88rem;
  border: 1px solid rgba(197, 204, 217, 0.28);
  color: var(--text-muted);
}

.stage-step.done {
  border-color: var(--brass);
  color: var(--brass-bright);
  font-weight: 600;
}

.stage-step.failed {
  border-color: #e06c75;
  color: #ffb3b8;
  font-weight: 600;
}

/* Exhibits, Arguments, Judge's Bench, Court Record */
.exhibit-card {
  background: var(--parchment) !important;
  color: var(--ink) !important;
  border: 1px solid var(--brass);
  border-radius: 6px;
  padding: 12px 14px;
  margin-bottom: 10px;
  overflow-wrap: anywhere;
  word-break: break-word;
}

.exhibit-card p,
.exhibit-card div,
.exhibit-card span,
.exhibit-card strong,
.exhibit-card summary,
.exhibit-card details {
  color: var(--ink) !important;
}

.exhibit-card code {
  color: #8b2e2e !important;
  background: rgba(26, 29, 36, 0.08) !important;
  padding: 1px 5px;
  border-radius: 3px;
}

.exhibit-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  margin-bottom: 6px;
  font-size: 0.9rem;
}

.exhibit-badge {
  background: var(--ink) !important;
  color: var(--parchment) !important;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 4px;
}

.exhibit-cited-pill {
  background: var(--defence-blue) !important;
  color: #ffffff !important;
  padding: 2px 8px;
  border-radius: 4px;
  font-size: 0.85rem;
  font-weight: 600;
}

.exhibit-uncited-pill {
  background: #4a505c !important;
  color: #ffffff !important;
  padding: 2px 8px;
  border-radius: 4px;
  font-size: 0.85rem;
}

.arg-card {
  background: var(--surface-2);
  color: var(--text-main);
  padding: 12px 14px;
  border-radius: 6px;
  margin-bottom: 10px;
  overflow-wrap: anywhere;
}

.arg-prosecution {
  border-left: 5px solid var(--burgundy);
}

.arg-defence {
  border-left: 5px solid var(--defence-blue);
}

.arg-badge-pros {
  display: inline-block;
  background: var(--burgundy);
  color: #ffffff;
  font-weight: 700;
  padding: 2px 10px;
  border-radius: 4px;
  margin-bottom: 6px;
}

.arg-badge-def {
  display: inline-block;
  background: var(--defence-blue);
  color: #ffffff;
  font-weight: 700;
  padding: 2px 10px;
  border-radius: 4px;
  margin-bottom: 6px;
}

.judges-bench {
  background: var(--surface-2);
  border: 2px solid var(--brass);
  border-radius: 6px;
  padding: 14px;
  margin-bottom: 12px;
}

@keyframes verdictFadeIn {
  from { opacity: 0; }
  to { opacity: 1; }
}

.verdict-stamp {
  display: inline-block;
  padding: 6px 14px;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.15rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  color: var(--brass-bright);
  background: var(--bg-navy);
  margin-bottom: 8px;
  animation: verdictFadeIn 300ms ease-out;
}

.verdict-supported { border: 3px solid var(--brass); }
.verdict-contradicted { border: 5px double var(--brass); }
.verdict-insufficient { border: 3px dashed var(--brass); }

@media (prefers-reduced-motion: reduce) {
  .verdict-stamp { animation: none !important; }
}

.gold-label-box {
  background: var(--input-bg);
  border: 1px dashed var(--brass);
  border-radius: 6px;
  padding: 10px 14px;
  color: var(--text-main);
  margin: 10px 0;
}

.court-record-box {
  background: var(--surface-2);
  border: 1px solid var(--border-subtle);
  border-radius: 6px;
  padding: 12px 14px;
  font-size: 0.94rem;
  overflow-wrap: anywhere;
  margin-bottom: 10px;
}

.banner-warn {
  background: #231d18;
  border-left: 4px solid var(--brass);
  color: var(--text-main);
  padding: 10px 12px;
  border-radius: 4px;
  margin-bottom: 10px;
}

.locker-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.95rem;
  margin-bottom: 14px;
}

.locker-table th, .locker-table td {
  border: 1px solid rgba(184, 146, 90, 0.35);
  padding: 8px 10px;
  text-align: left;
}

.locker-table th {
  background: #111826;
  color: var(--brass);
}

.ca-steps-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}

.ca-step-card {
  background: var(--surface-2);
  border: 1px solid var(--border-subtle);
  border-radius: 6px;
  padding: 12px 14px;
}

.ca-step-card strong {
  color: var(--brass);
  font-family: Georgia, "Times New Roman", serif;
}

/* Anime Courtroom Stage & Visual-Novel Dialogue Box */
.ca-stage {
  background: radial-gradient(ellipse at 50% 25%, rgba(184, 146, 90, 0.14) 0%, rgba(11, 16, 26, 0.95) 75%), #0b101a;
  border: 2px solid var(--brass);
  border-radius: 8px;
  padding: 14px;
  margin-bottom: 14px;
}

.ca-stage-top {
  display: flex;
  justify-content: center;
  margin-bottom: 10px;
}

.ca-stage-duel {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  margin-bottom: 12px;
}

.ca-actor {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  padding: 8px;
  border-radius: 8px;
  border: 1px solid rgba(184, 146, 90, 0.22);
  background: rgba(20, 28, 44, 0.72);
  transition: transform 220ms ease, opacity 220ms ease, box-shadow 220ms ease, border-color 220ms ease;
  opacity: 0.65;
}

.ca-actor.is-speaking {
  opacity: 1;
  transform: translateY(-3px) scale(1.02);
}

.ca-actor-judge.is-speaking {
  border-color: var(--brass-bright);
  box-shadow: 0 0 18px rgba(184, 146, 90, 0.35);
}

.ca-actor-pros.is-speaking {
  border-color: #c94a4a;
  box-shadow: 0 0 18px rgba(139, 46, 46, 0.45);
}

.ca-actor-def.is-speaking {
  border-color: #4f7bc4;
  box-shadow: 0 0 18px rgba(46, 74, 122, 0.45);
}

.ca-portrait {
  width: 112px;
  height: 112px;
  border-radius: 8px;
  object-fit: cover;
  border: 2px solid rgba(184, 146, 90, 0.55);
  margin-bottom: 6px;
}

.ca-actor-name {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 0.9rem;
  font-weight: 700;
  color: var(--brass-bright);
}

.ca-vn-box {
  background: rgba(10, 14, 24, 0.94);
  border: 2px solid var(--brass);
  border-radius: 8px;
  padding: 12px 14px;
  min-height: 108px;
}

.ca-vn-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}

.ca-vn-speaker {
  font-family: Georgia, "Times New Roman", serif;
  font-weight: 700;
  font-size: 0.95rem;
  padding: 2px 10px;
  border-radius: 4px;
  background: var(--brass);
  color: var(--bg-navy);
}

.ca-vn-speaker.pros { background: var(--burgundy); color: #ffffff; }
.ca-vn-speaker.def { background: var(--defence-blue); color: #ffffff; }
.ca-vn-speaker.judge { background: var(--brass); color: var(--bg-navy); }

.ca-vn-controls {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.ca-vn-btn {
  background: var(--surface-2);
  color: var(--text-main);
  border: 1px solid rgba(184, 146, 90, 0.45);
  border-radius: 4px;
  padding: 4px 10px;
  font-size: 0.85rem;
  cursor: pointer;
}

.ca-vn-btn:hover {
  background: #23304a;
}

.ca-vn-text {
  font-size: 1.02rem;
  line-height: 1.6;
  color: var(--text-main);
  min-height: 48px;
  overflow-wrap: anywhere;
}

.ca-vn-cursor {
  display: inline-block;
  width: 8px;
  height: 1.05em;
  background: var(--brass-bright);
  vertical-align: text-bottom;
  margin-left: 2px;
  animation: vnBlink 750ms steps(1) infinite;
}

@keyframes vnBlink {
  50% { opacity: 0; }
}

@media (prefers-reduced-motion: reduce) {
  .ca-actor { transition: none !important; transform: none !important; }
  .ca-vn-cursor { animation: none !important; display: none; }
  .ca-show-stage, .ca-show-portrait, .ca-show-stamp { animation: none !important; transition: none !important; }
}

/* Fullscreen Anime Courtroom Show Overlay */
.ca-show-overlay {
  position: fixed;
  inset: 0;
  z-index: 9999;
  background: #070a12;
  display: none;
  flex-direction: column;
  justify-content: space-between;
  padding: 0;
  overflow: hidden;
}

.ca-show-overlay.open {
  display: flex;
}

@keyframes camZoomPros {
  0% { opacity: 0.75; transform: scale(1.06); }
  100% { opacity: 1; transform: scale(1.0); }
}

@keyframes camZoomDef {
  0% { opacity: 0.75; transform: scale(1.06); }
  100% { opacity: 1; transform: scale(1.0); }
}

@keyframes camZoomJudge {
  0% { opacity: 0.75; transform: scale(1.0); }
  100% { opacity: 1; transform: scale(1.05); }
}

@keyframes speedLinesPulse {
  0% { opacity: 0.55; transform: scale(1); }
  50% { opacity: 0.25; transform: scale(1.06) rotate(2deg); }
  100% { opacity: 0.55; transform: scale(1); }
}

@keyframes calloutFlash {
  0% { opacity: 0; transform: scale(1.6) rotate(-4deg); }
  25% { opacity: 1; transform: scale(1) rotate(-1deg); }
  80% { opacity: 1; transform: scale(1) rotate(0deg); }
  100% { opacity: 0; transform: scale(0.95); }
}

.ca-show-bg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
  object-position: center center;
  z-index: 0;
  animation: camZoomJudge 6s ease-out forwards;
}

.ca-show-bg.cam-pros {
  object-position: center 35%;
  animation: camZoomPros 4s ease-out forwards;
}

.ca-show-bg.cam-def {
  object-position: center 35%;
  animation: camZoomDef 4s ease-out forwards;
}

.ca-show-bg.talking {
  filter: contrast(1.06) saturate(1.08);
}

.ca-show-speedlines {
  position: absolute;
  inset: -15%;
  z-index: 1;
  pointer-events: none;
  opacity: 0;
  background: repeating-conic-gradient(
    from 0deg at 50% 45%,
    rgba(255, 255, 255, 0.14) 0deg 1.2deg,
    transparent 1.2deg 9deg
  );
  mask-image: radial-gradient(circle at 50% 45%, transparent 28%, black 75%);
  -webkit-mask-image: radial-gradient(circle at 50% 45%, transparent 28%, black 75%);
}

.ca-show-speedlines.active {
  opacity: 0.45;
  animation: speedLinesPulse 450ms steps(2) infinite;
}

.ca-show-callout {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 2.2rem;
  font-weight: 900;
  letter-spacing: 0.1em;
  color: var(--brass-bright);
  text-shadow: 0 4px 18px rgba(0, 0, 0, 0.9), 0 0 12px rgba(184, 146, 90, 0.6);
  padding: 8px 24px;
  border: 3px solid var(--brass-bright);
  background: rgba(15, 20, 32, 0.85);
  animation: calloutFlash 1100ms ease-out forwards;
  pointer-events: none;
}

.ca-show-vignette {
  display: none !important;
}

.ca-show-topbar {
  position: relative;
  z-index: 2;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 14px 26px;
  border-bottom: 1px solid rgba(184, 146, 90, 0.35);
  background: rgba(7, 10, 18, 0.65);
}

.ca-show-scene-tag {
  font-family: Georgia, "Times New Roman", serif;
  color: var(--brass-bright);
  font-size: 1rem;
  font-weight: 700;
  letter-spacing: 0.08em;
}

.ca-show-stage {
  position: relative;
  z-index: 2;
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  width: 100%;
  padding: 18px 24px;
  background: transparent;
}

.ca-show-stage.scene-evidence {
  justify-content: flex-end;
  padding-bottom: 10px;
}

@keyframes camSlideIn {
  from { opacity: 0; transform: translateX(36px) scale(0.97); }
  to { opacity: 1; transform: translateX(0) scale(1); }
}

@keyframes talkBob {
  0%, 100% { transform: translateY(0); }
  50% { transform: translateY(-4px); }
}

@keyframes stampSlam {
  0% { opacity: 0; transform: scale(2.1) rotate(-6deg); }
  70% { opacity: 1; transform: scale(0.95) rotate(1deg); }
  100% { opacity: 1; transform: scale(1) rotate(0deg); }
}

.ca-show-portrait {
  width: 240px;
  height: 240px;
  border-radius: 12px;
  object-fit: cover;
  border: 3px solid var(--brass);
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.65);
  animation: camSlideIn 300ms ease-out;
}

.ca-show-portrait.talking {
  animation: camSlideIn 300ms ease-out, talkBob 320ms ease-in-out infinite;
}

.ca-show-stamp {
  margin-top: 14px;
  padding: 10px 26px;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.8rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--brass-bright);
  background: #0f1420;
  border: 4px solid var(--brass);
  animation: stampSlam 340ms cubic-bezier(0.2, 0.9, 0.3, 1.1);
}

.ca-show-stamp.verdict-contradicted { border-style: double; border-width: 6px; }
.ca-show-stamp.verdict-insufficient { border-style: dashed; }

.ca-show-exhibit-callout {
  max-width: 820px;
  width: 100%;
  margin-top: auto;
  margin-bottom: 4px;
  max-height: 210px;
  overflow-y: auto;
  background: var(--parchment);
  color: var(--ink);
  border: 2px solid var(--brass);
  border-radius: 8px;
  padding: 14px 18px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
  animation: camSlideIn 280ms ease-out;
}

.ca-show-exhibit-callout * {
  color: var(--ink) !important;
}

.ca-show-dialogue {
  position: relative;
  z-index: 2;
  width: 100%;
  margin: 0;
  background: rgba(8, 12, 22, 0.86);
  border-top: 2px solid var(--brass);
  border-radius: 0;
  padding: 14px 36px 20px 36px;
  min-height: 118px;
}

.ca-show-text {
  font-size: 1.2rem;
  line-height: 1.6;
  color: var(--text-main);
  margin-top: 8px;
}


"""
