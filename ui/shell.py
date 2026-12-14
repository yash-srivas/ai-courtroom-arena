"""Pure HTML5 shell and client-side JS controller for AI Courtroom Arena."""

from ui import render, results_locker

DISCLAIMER = "Educational project. Not medical, legal or professional advice."


def render_app_shell(cfg, claim_choices, sq_examples, valid_runs, invalid_runs):
    """Render the complete custom HTML5 app shell (zero visible Gradio widgets)."""
    max_chars = int(cfg["ui"]["max_claim_chars"])
    r_cfg = cfg["retrieval"]
    n_cfg = cfg["nli"]
    g_cfg = cfg["generator"]
    q_cfg = cfg["qa_reader"]

    claim_opts = ['<option value="">-- Select a SciFact validation claim --</option>']
    for c in claim_choices:
        claim_opts.append(f'<option value="{render.esc(c)}">{render.esc(c[:110] + ("…" if len(c) > 110 else ""))}</option>')

    sq_opts = ['<option value="">-- Select a SQuAD v1.1 example question --</option>']
    for q in sq_examples:
        sq_opts.append(f'<option value="{render.esc(q)}">{render.esc(q[:110] + ("…" if len(q) > 110 else ""))}</option>')

    run_opts = []
    default_run = valid_runs[0]["label"] if valid_runs else None
    for r in valid_runs:
        sel = ' selected' if r["label"] == default_run else ''
        run_opts.append(f'<option value="{render.esc(r["label"])}"{sel}>{render.esc(r["label"])}</option>')
    if not run_opts:
        run_opts.append('<option value="">No valid runs found</option>')

    locker_initial = results_locker.render_locker_html(default_run, valid_runs, invalid_runs)
    record_initial = render.render_court_record_html(cfg)
    stages_initial = render.render_stages([])
    scene_uris = render.get_show_scene_uris()

    preview_btn_html = (
        '<button type="button" id="ca-btn-preview" class="ca-btn-secondary" style="width:100%; margin-top:8px; border-style:dashed;">&#127917; Preview Show UI (Local Only — Not Model Output)</button>'
        if not claim_choices
        else ""
    )

    return f"""
<div class="ca-shell" id="ca-shell">
  <!-- FULLSCREEN ANIME COURTROOM SHOW OVERLAY -->
  <div class="ca-show-overlay" id="ca-show-overlay" role="dialog" aria-modal="true" aria-label="Courtroom Show"
       data-scene-judge="{scene_uris['judge']}"
       data-scene-pros="{scene_uris['pros']}"
       data-scene-def="{scene_uris['def']}">
    <img class="ca-show-bg" id="ca-show-bg" src="{scene_uris['judge']}" alt="Courtroom scene">
    <div class="ca-show-speedlines" id="ca-show-speedlines"></div>
    <div class="ca-show-vignette"></div>
    <div class="ca-show-topbar">
      <div class="ca-show-scene-tag" id="ca-show-scene-tag">&#9878; COURT IN SESSION</div>
      <div class="ca-vn-controls">
        <select id="ca-show-speed" class="ca-vn-btn" aria-label="Playback speed" style="padding:4px 8px;">
          <option value="0.5">🐢 Slow (0.5x)</option>
          <option value="1" selected>▶ Normal (1x)</option>
          <option value="2">⚡ Fast (2x)</option>
          <option value="manual">🖐 Manual (Next)</option>
        </select>
        <button type="button" class="ca-vn-btn" id="ca-show-pause">&#9208; Pause</button>
        <button type="button" class="ca-vn-btn" id="ca-show-next">&#9197; Next Scene</button>
        <button type="button" class="ca-vn-btn" id="ca-show-replay">&#9654; Replay Show</button>
        <button type="button" class="ca-vn-btn" id="ca-show-sound">&#128266; Sound: ON</button>
        <button type="button" class="ca-vn-btn" id="ca-show-exit" style="border-color:#e06c75;">&#10005; Exit Show</button>
      </div>
    </div>
    <div class="ca-show-stage" id="ca-show-stage">
      <div id="ca-show-visual"></div>
    </div>
    <div class="ca-show-dialogue">
      <span class="ca-vn-speaker judge" id="ca-show-speaker">THE COURT</span>
      <div class="ca-show-text" id="ca-show-text"></div>
    </div>
  </div>

  <header class="court-header">
    <div class="ca-header-inner">
      <div>
        <span class="court-header-title">&#9878; AI COURTROOM ARENA</span>
        <span class="court-header-tagline" style="margin-left:14px;">Put a claim on trial. Let the evidence speak.</span>
      </div>
      <div class="court-disclaimer">{render.esc(DISCLAIMER)}</div>
    </div>
  </header>

  <nav class="ca-nav-wrap" aria-label="Main navigation">
    <div class="ca-nav" role="tablist">
      <button type="button" role="tab" aria-selected="true" class="ca-tab-btn active" data-tab="trial">The Trial</button>
      <button type="button" role="tab" aria-selected="false" class="ca-tab-btn" data-tab="qa">Ask a Question</button>
      <button type="button" role="tab" aria-selected="false" class="ca-tab-btn" data-tab="locker">Evidence Locker</button>
      <button type="button" role="tab" aria-selected="false" class="ca-tab-btn" data-tab="how">How the Court Works</button>
    </div>
  </nav>

  <main class="ca-main">
    <!-- TAB 1: THE TRIAL -->
    <section id="tab-trial" class="ca-tab-panel active" role="tabpanel">
      <p class="ca-tab-disclaimer">{render.esc(DISCLAIMER)}</p>
      <div class="ca-trial-grid">
        <!-- DOCKET -->
        <aside class="ca-panel">
          <h2>Docket</h2>
          <label class="ca-label" for="ca-scifact-select">Dataset example (SciFact validation)</label>
          <select id="ca-scifact-select" class="ca-select">{''.join(claim_opts)}</select>

          <label class="ca-label" for="ca-claim-input">Scientific claim (max {max_chars} chars)</label>
          <textarea id="ca-claim-input" class="ca-textarea" placeholder="Enter a scientific claim or pick a SciFact example above..."></textarea>
          <div class="ca-char-count" id="ca-char-count">0 / {max_chars}</div>

          <p class="ca-note">Your claim is treated as data, not as an instruction.</p>
          <p class="ca-note">The court may return <strong>INSUFFICIENT EVIDENCE</strong>. That is a valid outcome.</p>

          <button type="button" id="ca-btn-trial" class="ca-btn-primary">BRING TO TRIAL</button>

          <div class="ca-label" style="margin-top:14px;">Retriever</div>
          <div class="ca-radio-group" id="ca-retriever-group">
            <label class="ca-radio-opt"><input type="radio" name="ca_ret" value="A_BM25" {'checked' if r_cfg['default_mode']=='A_BM25' else ''}> A_BM25 (Lexical)</label>
            <label class="ca-radio-opt"><input type="radio" name="ca_ret" value="B_Dense" {'checked' if r_cfg['default_mode']=='B_Dense' else ''}> B_Dense (BGE-small FAISS)</label>
            <label class="ca-radio-opt"><input type="radio" name="ca_ret" value="C_Hybrid_RRF" {'checked' if r_cfg['default_mode']=='C_Hybrid_RRF' else ''}> C_Hybrid_RRF + MiniLM-L-12</label>
          </div>

          <div class="ca-btn-row">
            <button type="button" id="ca-btn-rerun" class="ca-btn-secondary" style="flex:1;">Re-run with this retriever</button>
            <button type="button" id="ca-btn-new" class="ca-btn-secondary">NEW CASE</button>
          </div>
          {preview_btn_html}

          <div class="ca-stack-meta">
            <div><strong>Corpus:</strong> SciFact (<code>{render.esc(cfg['corpus']['scifact_claims_split'])}</code>)</div>
            <div><strong>Reranker:</strong> <code>{render.esc(r_cfg['reranker_model'])}</code></div>
            <div><strong>NLI:</strong> <code>{render.esc(n_cfg['model'])}</code> (thr={n_cfg['threshold']})</div>
            <div><strong>Generator:</strong> <code>{render.esc(g_cfg['model'])}</code></div>
          </div>
        </aside>

        <!-- PROCEEDINGS -->
        <section class="ca-panel">
          <h2>Proceedings</h2>
          <div id="ca-stages">{stages_initial}</div>
          <div id="ca-case-header"></div>
          <div id="ca-stage-wrap">{render.render_anime_stage_html()}</div>
          <div style="margin-bottom:10px;">
            <button type="button" id="ca-btn-watch-show" class="ca-btn-secondary" style="display:none; width:100%; border-color:var(--brass); color:var(--brass-bright); font-weight:700;">&#127916; Watch Fullscreen Courtroom Show</button>
          </div>
          <div id="ca-judges-bench"></div>
          <div id="ca-arguments"></div>
          <div id="ca-exhibits"></div>
          <div id="ca-gold-label"></div>

          <div id="ca-export-area" style="display:none; margin-top:14px;">
            <label class="ca-label" for="ca-plain-summary">Plain-text summary</label>
            <textarea id="ca-plain-summary" class="ca-textarea" readonly></textarea>
            <div class="ca-btn-row">
              <button type="button" id="ca-btn-copy" class="ca-btn-secondary">Copy Summary</button>
              <button type="button" id="ca-btn-download" class="ca-btn-secondary">Download Markdown Export</button>
            </div>
          </div>
        </section>

        <!-- COURT RECORD -->
        <aside class="ca-panel">
          <div id="ca-court-record">{record_initial}</div>
        </aside>
      </div>
    </section>

    <!-- TAB 2: ASK A QUESTION -->
    <section id="tab-qa" class="ca-tab-panel" role="tabpanel">
      <p class="ca-tab-disclaimer">{render.esc(DISCLAIMER)}</p>
      <div class="ca-panel" style="max-width:960px;">
        <h2>Ask a Question</h2>
        <p class="ca-note"><strong>Separate from claim verification. Extractive QA on SQuAD v1.1 paragraphs.</strong></p>

        <label class="ca-label" for="ca-squad-select">Example questions (SQuAD v1.1 validation sample)</label>
        <select id="ca-squad-select" class="ca-select">{''.join(sq_opts)}</select>

        <label class="ca-label" for="ca-qa-input">Question</label>
        <textarea id="ca-qa-input" class="ca-textarea" style="min-height:68px;" placeholder="Enter a question for the SQuAD archive..."></textarea>

        <button type="button" id="ca-btn-ask" class="ca-btn-primary" style="max-width:260px;">ASK THE ARCHIVE</button>

        <div id="ca-qa-answer" style="margin-top:14px;"></div>
        <div id="ca-qa-exhibits" style="margin-top:10px;"></div>
      </div>
    </section>

    <!-- TAB 3: EVIDENCE LOCKER -->
    <section id="tab-locker" class="ca-tab-panel" role="tabpanel">
      <p class="ca-tab-disclaimer">{render.esc(DISCLAIMER)}</p>
      <div class="ca-panel">
        <h2>Evidence Locker</h2>
        <label class="ca-label" for="ca-run-select">Select evaluation run</label>
        <select id="ca-run-select" class="ca-select" style="max-width:520px; margin-bottom:14px;">{''.join(run_opts)}</select>
        <div id="ca-locker-content">{locker_initial}</div>
      </div>
    </section>

    <!-- TAB 4: HOW THE COURT WORKS -->
    <section id="tab-how" class="ca-tab-panel" role="tabpanel">
      <p class="ca-tab-disclaimer">{render.esc(DISCLAIMER)}</p>
      <div class="ca-panel">
        <h2>How the Court Works</h2>
        <div class="ca-steps-grid">
          <div class="ca-step-card"><strong>1. Docket</strong><p>Your claim (max {max_chars} chars) is treated strictly as data inside <code>&lt;&lt;&lt;...&gt;&gt;&gt;</code> delimiters, never as an instruction.</p></div>
          <div class="ca-step-card"><strong>2. Discovery</strong><p><code>{render.esc(r_cfg['default_mode'])}</code> merges BM25 top-{r_cfg['bm25_pool_k']} + <code>{render.esc(r_cfg['dense_model'])}</code> FAISS top-{r_cfg['dense_pool_k']} via weighted RRF ({r_cfg['rrf_weights']['bm25']}:{r_cfg['rrf_weights']['dense']}) to top-{r_cfg['rrf_pool_k']}, then <code>{render.esc(r_cfg['reranker_model'])}</code> reranks to top-{r_cfg['top_k']}.</p></div>
          <div class="ca-step-card"><strong>3. Exhibits</strong><p>The top-{r_cfg['top_k']} retrieved SciFact abstract sentences become numbered exhibits <code>E1..E{r_cfg['top_k']}</code>.</p></div>
          <div class="ca-step-card"><strong>4. Judgement</strong><p><code>{render.esc(n_cfg['model'])}</code> scores each <code>(exhibit, claim)</code> pair at fixed threshold <code>{n_cfg['threshold']}</code>, returning <code>SUPPORTED</code>, <code>CONTRADICTED</code>, or <code>INSUFFICIENT_EVIDENCE</code>.</p></div>
          <div class="ca-step-card"><strong>5. Arguments</strong><p><code>{render.esc(g_cfg['model'])}</code> (<code>do_sample={str(g_cfg['do_sample']).lower()}</code>, <code>max_new_tokens={g_cfg['max_new_tokens']}</code>) generates JSON arguments. Malformed JSON returns an explicit error—no template fallback exists.</p></div>
          <div class="ca-step-card"><strong>6. Audit</strong><p><code>_ground_with_nli_gate</code> filters unentailed sentences at <code>{n_cfg['threshold']}</code>; <code>check_citations</code> replaces invalid <code>[E#]</code> tags with <code>[INVALID_CIT]</code> and counts removals. Gold labels are never sent to the model.</p></div>
        </div>

        <h3>Separate SQuAD v1.1 QA Path</h3>
        <p>In <strong>Ask a Question</strong>, the hybrid retriever searches deduplicated SQuAD v1.1 validation paragraphs, and <code>{render.esc(q_cfg['model'])}</code> extracts the highest-scoring span using <code>[CLS]</code>-calibrated logit margin.</p>

        <h3>Limitations</h3>
        <ul>
          <li>The corpus is limited to indexed SciFact abstracts and SQuAD v1.1 validation paragraphs.</li>
          <li>Retrieval can miss relevant documents; NLI verdicts can be wrong; the <code>{n_cfg['threshold']}</code> threshold is fixed.</li>
          <li>Design choices were tuned on these same evaluation claims (development-set reuse).</li>
          <li>Grounding figures are automated NLI estimates using the same NLI model family; human review has not yet been performed.</li>
          <li><code>INSUFFICIENT_EVIDENCE</code> is a valid outcome. Educational use only.</li>
        </ul>
      </div>
    </section>
  </main>
</div>
"""


INIT_JS = """
() => {
  if (window.__courtroomBound) return;
  window.__courtroomBound = true;

  let latestMarkdown = '';
  let soundOn = true;
  let audioCtx = null;
  let debateTurns = [];
  let debateIdx = 0;
  let typeTimer = null;
  let nextTimer = null;
  let showScenes = [];
  let showIdx = 0;
  let showPaused = false;
  let showSpeed = '1';
  let showTypeTimer = null;
  let showNextTimer = null;
  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  async function ensureAudio() {
    if (!soundOn) return null;
    if (!audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (Ctx) audioCtx = new Ctx();
    }
    if (audioCtx && audioCtx.state === 'suspended') {
      try { await audioCtx.resume(); } catch {}
    }
    return audioCtx;
  }

  function playTone(freq, durSec, type, gainVal, endFreq) {
    if (!soundOn) return;
    if (!audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (Ctx) audioCtx = new Ctx();
    }
    const ctx = audioCtx;
    if (!ctx) return;
    if (ctx.state === 'suspended') ctx.resume().catch(() => {});
    try {
      const t = ctx.currentTime + 0.004;
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = type || 'sine';
      osc.frequency.setValueAtTime(freq, t);
      if (endFreq) osc.frequency.exponentialRampToValueAtTime(endFreq, t + durSec);
      g.gain.setValueAtTime(0.001, t);
      g.gain.linearRampToValueAtTime(gainVal || 0.08, t + 0.004);
      g.gain.exponentialRampToValueAtTime(0.0008, t + durSec);
      osc.connect(g);
      g.connect(ctx.destination);
      osc.start(t);
      osc.stop(t + durSec + 0.01);
    } catch {}
  }

  function playBlip(role) {
    // Soft visual-novel dialogue pip (sine sweep, no harsh square buzz)
    if (role === 'pros') playTone(720, 0.024, 'sine', 0.07, 520);
    else if (role === 'def') playTone(820, 0.024, 'sine', 0.07, 600);
    else playTone(540, 0.028, 'sine', 0.075, 400);
  }

  function playWoodTap(delaySec) {
    if (!soundOn || !audioCtx) return;
    const ctx = audioCtx;
    try {
      const t = ctx.currentTime + (delaySec || 0);
      // Low wooden body
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(190, t);
      osc.frequency.exponentialRampToValueAtTime(62, t + 0.09);
      g.gain.setValueAtTime(0.28, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.11);
      osc.connect(g);
      g.connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.12);

      // Crisp wood-block knock (bandpass noise)
      const buf = ctx.createBuffer(1, Math.floor(ctx.sampleRate * 0.04), ctx.sampleRate);
      const ch = buf.getChannelData(0);
      for (let k = 0; k < ch.length; k++) ch[k] = (Math.random() * 2 - 1) * Math.exp(-k / (ch.length * 0.25));
      const src = ctx.createBufferSource();
      src.buffer = buf;
      const filt = ctx.createBiquadFilter();
      filt.type = 'bandpass';
      filt.frequency.value = 950;
      filt.Q.value = 2.2;
      const ng = ctx.createGain();
      ng.gain.setValueAtTime(0.32, t);
      src.connect(filt);
      filt.connect(ng);
      ng.connect(ctx.destination);
      src.start(t);
    } catch {}
  }

  function playGavel() {
    if (!soundOn) return;
    if (!audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (Ctx) audioCtx = new Ctx();
    }
    if (audioCtx && audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
    // Classic double gavel strike
    playWoodTap(0.01);
    playWoodTap(0.16);
  }

  function stopDebateTimers() {
    if (typeTimer) { clearInterval(typeTimer); typeTimer = null; }
    if (nextTimer) { clearTimeout(nextTimer); nextTimer = null; }
  }

  function setSpeakerHighlight(role) {
    ['ca-actor-pros', 'ca-actor-def', 'ca-actor-judge'].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.classList.remove('is-speaking');
    });
    const map = { pros: 'ca-actor-pros', def: 'ca-actor-def', judge: 'ca-actor-judge' };
    const active = document.getElementById(map[role]);
    if (active) active.classList.add('is-speaking');

    const sp = document.getElementById('ca-vn-speaker');
    if (sp) {
      sp.className = 'ca-vn-speaker ' + (role || 'judge');
    }
  }

  function updateSoundBtn() {
      const sb = document.getElementById('ca-vn-sound');
      if (sb) sb.textContent = soundOn ? '🔊 Sound: ON' : '🔇 Muted';
      const sb2 = document.getElementById('ca-show-sound');
      if (sb2) sb2.textContent = soundOn ? '🔊 Sound: ON' : '🔇 Muted';
    }

  function stopShowTimers() {
    if (showTypeTimer) { clearInterval(showTypeTimer); showTypeTimer = null; }
    if (showNextTimer) { clearTimeout(showNextTimer); showNextTimer = null; }
  }

  function getPortraitSrc(actorId) {
    const img = document.querySelector('#' + actorId + ' img');
    return img ? img.src : '';
  }

  function playShowScene(idx) {
    stopShowTimers();
    if (!showScenes.length) return;
    if (idx >= showScenes.length) return;
    showIdx = idx;
    showPaused = false;
    const pauseBtn = document.getElementById('ca-show-pause');
    if (pauseBtn) pauseBtn.textContent = '⏸ Pause';

    const sc = showScenes[idx];
    const tagEl = document.getElementById('ca-show-scene-tag');
    const stageEl = document.getElementById('ca-show-stage');
    const visEl = document.getElementById('ca-show-visual');
    const spkEl = document.getElementById('ca-show-speaker');
    const txtEl = document.getElementById('ca-show-text');
    if (!stageEl || !visEl || !spkEl || !txtEl) return;

    if (tagEl) tagEl.textContent = '⚖ ' + (sc.tag || 'COURTROOM');

    const roleKey = sc.kind === 'pros' ? 'pros' : (sc.kind === 'def' ? 'def' : 'judge');
    stageEl.className = 'ca-show-stage ' + (
      sc.kind === 'pros' ? 'scene-pros' :
      sc.kind === 'def' ? 'scene-def' :
      sc.kind === 'evidence' ? 'scene-evidence' : 'scene-judge'
    );
    spkEl.className = 'ca-vn-speaker ' + roleKey;
    spkEl.textContent = sc.speaker || 'THE COURT';

    const ovEl = document.getElementById('ca-show-overlay');
    const bgEl = document.getElementById('ca-show-bg');
    const slEl = document.getElementById('ca-show-speedlines');
    if (bgEl && ovEl) {
      const sceneSrc = sc.kind === 'pros'
        ? ovEl.dataset.scenePros
        : (sc.kind === 'def' ? ovEl.dataset.sceneDef : ovEl.dataset.sceneJudge);
      const camCls = sc.kind === 'pros' ? 'cam-pros' : (sc.kind === 'def' ? 'cam-def' : '');
      if (sceneSrc) {
        bgEl.src = sceneSrc;
        bgEl.className = 'ca-show-bg ' + camCls + (sc.kind === 'judge_think' || sc.kind === 'evidence' ? '' : ' talking');
      }
    }
    if (slEl) {
      slEl.className = 'ca-show-speedlines' + (sc.kind === 'pros' || sc.kind === 'def' || sc.kind === 'judge_verdict' ? ' active' : '');
    }

    visEl.innerHTML = '';
    if (sc.kind === 'pros' || sc.kind === 'def') {
      const co = document.createElement('div');
      co.className = 'ca-show-callout';
      co.textContent = sc.kind === 'pros' ? 'PROSECUTION!' : 'DEFENCE!';
      visEl.appendChild(co);
    }
    if (sc.kind === 'evidence') {
      const card = document.createElement('div');
      card.className = 'ca-show-exhibit-callout';
      const h = document.createElement('div');
      h.style.fontWeight = '700';
      h.style.marginBottom = '8px';
      h.textContent = sc.exhibit_id + ' • doc_id: ' + sc.doc_id;
      const p = document.createElement('div');
      p.textContent = sc.passage || '';
      card.appendChild(h);
      card.appendChild(p);
      visEl.appendChild(card);
      playTone(520, 0.12, 'triangle', 0.05);
    } else if (sc.kind === 'judge_verdict') {
      playGavel();
      const stamp = document.createElement('div');
      const v = String(sc.verdict || '').toUpperCase();
      const cls = v === 'CONTRADICTED' ? 'verdict-contradicted' : (v === 'SUPPORTED' ? 'verdict-supported' : 'verdict-insufficient');
      stamp.className = 'ca-show-stamp ' + cls;
      stamp.textContent = v;
      visEl.appendChild(stamp);
    } else if (sc.kind === 'judge_think') {
      playTone(330, 0.25, 'sine', 0.04);
    } else {
      playTone(sc.kind === 'pros' ? 440 : (sc.kind === 'def' ? 587 : 494), 0.12, 'triangle', 0.05);
    }

    const fullText = sc.text || '';
    if (reducedMotion || !fullText) {
      txtEl.textContent = fullText;
      if (bgEl) bgEl.classList.remove('talking');
      return;
    }

    let i = 0;
    txtEl.innerHTML = '<span class="ca-vn-cursor"></span>';
    const mult = showSpeed === '0.5' ? 2.0 : (showSpeed === '2' ? 0.5 : 1.0);
    const charMs = Math.round(34 * mult);
    showTypeTimer = setInterval(() => {
      if (showPaused) return;
      i += 1;
      txtEl.textContent = fullText.slice(0, i);
      const cur = document.createElement('span');
      cur.className = 'ca-vn-cursor';
      txtEl.appendChild(cur);
      if (i % 3 === 1 && fullText[i - 1] !== ' ') playBlip(roleKey);
      if (i >= fullText.length) {
        clearInterval(showTypeTimer);
        showTypeTimer = null;
        txtEl.textContent = fullText;
        if (bgEl) bgEl.classList.remove('talking');
        if (showSpeed !== 'manual' && idx + 1 < showScenes.length) {
          const baseDelay = sc.kind === 'judge_think' ? 2400 : 2600;
          const delay = Math.round(baseDelay * mult);
          showNextTimer = setTimeout(() => { if (!showPaused) playShowScene(idx + 1); }, delay);
        }
      }
    }, charMs);
  }

  function openShow() {
    if (!showScenes.length) return;
    stopDebateTimers();
    const ov = document.getElementById('ca-show-overlay');
    if (ov) ov.classList.add('open');
    updateSoundBtn();
    playShowScene(0);
  }

  function closeShow() {
    stopShowTimers();
    const ov = document.getElementById('ca-show-overlay');
    if (ov) ov.classList.remove('open');
  }

  function playTurn(idx) {
    stopDebateTimers();
    if (!debateTurns.length) return;
    if (idx >= debateTurns.length) {
      setSpeakerHighlight('judge');
      return;
    }
    debateIdx = idx;
    const turn = debateTurns[idx];
    setSpeakerHighlight(turn.role);
    const sp = document.getElementById('ca-vn-speaker');
    if (sp) sp.textContent = turn.label;
    const box = document.getElementById('ca-vn-text');
    if (!box) return;

    if (turn.role === 'judge') playGavel();
    else playTone(turn.role === 'pros' ? 440 : 587, 0.12, 'triangle', 0.05);

    const fullText = turn.text || '';
    if (reducedMotion || !fullText) {
      box.textContent = fullText;
      return;
    }

    let i = 0;
    box.innerHTML = '<span class="ca-vn-cursor"></span>';
    typeTimer = setInterval(() => {
      i += 1;
      const slice = fullText.slice(0, i);
      box.textContent = slice;
      const cur = document.createElement('span');
      cur.className = 'ca-vn-cursor';
      box.appendChild(cur);
      if (i % 3 === 1 && fullText[i - 1] !== ' ') playBlip(turn.role);
      if (i >= fullText.length) {
        clearInterval(typeTimer);
        typeTimer = null;
        box.textContent = fullText;
        if (idx + 1 < debateTurns.length) {
          nextTimer = setTimeout(() => playTurn(idx + 1), 950);
        }
      }
    }, 22);
  }

  function showAllTurns() {
    stopDebateTimers();
    if (!debateTurns.length) return;
    setSpeakerHighlight('judge');
    const sp = document.getElementById('ca-vn-speaker');
    if (sp) sp.textContent = 'FULL TRANSCRIPT';
    const box = document.getElementById('ca-vn-text');
    if (box) {
      box.innerHTML = debateTurns.map(t => {
        const div = document.createElement('div');
        div.style.marginBottom = '6px';
        const b = document.createElement('strong');
        b.textContent = t.label + ': ';
        div.appendChild(b);
        div.appendChild(document.createTextNode(t.text || ''));
        return div.outerHTML;
      }).join('');
    }
  }

  function sendBridge(payload) {
    const box = document.querySelector('#bridge-action textarea, #bridge-action input');
    const btn = document.querySelector('#bridge-trigger button, #bridge-trigger');
    if (!box || !btn) {
      console.warn('Courtroom bridge elements not found');
      return;
    }
    const proto = box.tagName === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
    if (setter) setter.call(box, JSON.stringify(payload));
    else box.value = JSON.stringify(payload);
    box.dispatchEvent(new Event('input', { bubbles: true }));
    box.dispatchEvent(new Event('change', { bubbles: true }));
    setTimeout(() => btn.click(), 60);
  }

  window.__courtroomUpdate = (raw) => {
    if (!raw) return;
    let d;
    try { d = typeof raw === 'string' ? JSON.parse(raw) : raw; } catch { return; }
    if (d.kind === 'trial') {
      const setHtml = (id, html) => { const el = document.getElementById(id); if (el) el.innerHTML = html || ''; };
      setHtml('ca-stages', d.stages_html);
      setHtml('ca-case-header', d.case_header_html);
      if (d.stage_html) {
        setHtml('ca-stage-wrap', d.stage_html);
        updateSoundBtn();
      }
      setHtml('ca-judges-bench', d.judges_html);
      setHtml('ca-arguments', d.args_html);
      setHtml('ca-exhibits', d.exhibits_html);
      setHtml('ca-gold-label', d.gold_html);
      setHtml('ca-court-record', d.record_html);
      if (Array.isArray(d.show_scenes) && d.show_scenes.length) {
        showScenes = d.show_scenes;
        const wb = document.getElementById('ca-btn-watch-show');
        if (wb) wb.style.display = 'block';
        openShow();
      } else if (Array.isArray(d.debate_turns) && d.debate_turns.length) {
        debateTurns = d.debate_turns;
        playTurn(0);
      } else if (d.stage_html) {
        stopDebateTimers();
        closeShow();
        debateTurns = [];
        showScenes = [];
        const wb = document.getElementById('ca-btn-watch-show');
        if (wb) wb.style.display = 'none';
      }
      if (Array.isArray(d.debate_turns) && d.debate_turns.length) {
        debateTurns = d.debate_turns;
      }
      const expArea = document.getElementById('ca-export-area');
      const plainBox = document.getElementById('ca-plain-summary');
      latestMarkdown = d.markdown_export || '';
      if (expArea && plainBox) {
        if (d.plain_summary || latestMarkdown) {
          expArea.style.display = 'block';
          plainBox.value = d.plain_summary || '';
        } else {
          expArea.style.display = 'none';
          plainBox.value = '';
        }
      }
      const running = !!d.is_running;
      const b1 = document.getElementById('ca-btn-trial');
      const b2 = document.getElementById('ca-btn-rerun');
      if (b1) b1.disabled = running;
      if (b2) b2.disabled = running;
    } else if (d.kind === 'qa') {
      const a = document.getElementById('ca-qa-answer');
      const e = document.getElementById('ca-qa-exhibits');
      if (a) a.innerHTML = d.answer_html || '';
      if (e) e.innerHTML = d.exhibits_html || '';
    } else if (d.kind === 'locker') {
      const l = document.getElementById('ca-locker-content');
      if (l) l.innerHTML = d.locker_html || '';
    }
  };

  function updateCount() {
    const claimInput = document.getElementById('ca-claim-input');
    const charCount = document.getElementById('ca-char-count');
    if (!claimInput || !charCount) return;
    const maxLen = charCount.textContent.split('/')[1]?.trim() || '1000';
    charCount.textContent = claimInput.value.length + ' / ' + maxLen;
  }

  function selectedRetriever() {
    return document.querySelector('input[name="ca_ret"]:checked')?.value || 'C_Hybrid_RRF';
  }

  document.addEventListener('click', async (ev) => {
    const tabBtn = ev.target.closest('.ca-tab-btn');
    if (tabBtn) {
      const target = tabBtn.dataset.tab;
      document.querySelectorAll('.ca-tab-btn').forEach(b => {
        const active = b.dataset.tab === target;
        b.classList.toggle('active', active);
        b.setAttribute('aria-selected', active ? 'true' : 'false');
      });
      document.querySelectorAll('.ca-tab-panel').forEach(p => {
        p.classList.toggle('active', p.id === 'tab-' + target);
      });
      return;
    }

    const btn = ev.target.closest('button');
    if (!btn) return;
    if (btn.id === 'ca-btn-trial') {
      ensureAudio();
      const claimInput = document.getElementById('ca-claim-input');
      sendBridge({ action: 'run_trial', claim: claimInput ? claimInput.value : '', retriever: selectedRetriever(), is_rerun: false });
    } else if (btn.id === 'ca-btn-rerun') {
      ensureAudio();
      const claimInput = document.getElementById('ca-claim-input');
      sendBridge({ action: 'run_trial', claim: claimInput ? claimInput.value : '', retriever: selectedRetriever(), is_rerun: true });
    } else if (btn.id === 'ca-vn-replay') {
      ensureAudio();
      playTurn(0);
    } else if (btn.id === 'ca-vn-next') {
      ensureAudio();
      if (debateTurns.length) playTurn((debateIdx + 1) % debateTurns.length);
    } else if (btn.id === 'ca-vn-all') {
      showAllTurns();
    } else if (btn.id === 'ca-vn-sound' || btn.id === 'ca-show-sound') {
      soundOn = !soundOn;
      updateSoundBtn();
      if (soundOn) { await ensureAudio(); playTone(660, 0.12, 'triangle', 0.18); }
    } else if (btn.id === 'ca-btn-watch-show' || btn.id === 'ca-show-replay') {
      await ensureAudio();
      openShow();
    } else if (btn.id === 'ca-btn-preview') {
      await ensureAudio();
      window.__courtroomUpdate({
        kind: 'trial',
        stages_html: '<div class="stage-bar"><span class="stage-step done">✓ UI PREVIEW ONLY (NOT MODEL OUTPUT)</span></div>',
        case_header_html: '<div class="banner-warn"><strong>UI PREVIEW ONLY:</strong> Placeholder text for local visual/audio testing. Run in Colab/Kaggle for real NLI + Qwen inference.</div>',
        show_scenes: [
          { kind: 'judge', tag: 'PREVIEW 1 / 6 — COURT IN SESSION', speaker: 'THE JUDGE (PREVIEW)', text: 'Order in the court. [UI Preview — Not real model output] Hearing sample claim.' },
          { kind: 'pros', tag: 'PREVIEW 2 / 6 — THE PROSECUTION', speaker: 'PROSECUTION (PREVIEW)', text: 'Sample exhibit [E1] is presented here to preview camera cuts, typewriter text, and audio blips.' },
          { kind: 'def', tag: 'PREVIEW 3 / 6 — THE DEFENCE', speaker: 'DEFENCE (PREVIEW)', text: 'Defence responds on the opposite lectern. Click Next Scene, Pause, or Sound anytime.' },
          { kind: 'evidence', tag: 'PREVIEW 4 / 6 — EVIDENCE DESK', speaker: 'EXHIBIT E1 (PREVIEW)', exhibit_id: 'E1', doc_id: 'PREVIEW', passage: 'Sample parchment exhibit card positioned cleanly on the bench below the Judge.', text: 'Examining sample Exhibit E1...' },
          { kind: 'judge_think', tag: 'PREVIEW 5 / 6 — DELIBERATION', speaker: 'THE JUDGE (PREVIEW)', text: 'Deliberating on the evidence...' },
          { kind: 'judge_verdict', tag: 'PREVIEW 6 / 6 — VERDICT DELIVERED', speaker: 'VERDICT (PREVIEW)', verdict: 'SUPPORTED', text: 'Preview complete. Run N1_Courtroom_Arena.ipynb in Kaggle or Colab for real model verdicts.' }
        ],
        debate_turns: [
          { role: 'pros', label: 'PROSECUTION (PREVIEW)', text: 'Sample UI preview turn.' }
        ]
      });
    } else if (btn.id === 'ca-show-next') {
      ensureAudio();
      if (showScenes.length) playShowScene((showIdx + 1) % showScenes.length);
    } else if (btn.id === 'ca-show-pause') {
      showPaused = !showPaused;
      btn.textContent = showPaused ? '▶ Resume' : '⏸ Pause';
      if (!showPaused && !showTypeTimer && showIdx + 1 < showScenes.length) {
        playShowScene(showIdx + 1);
      }
    } else if (btn.id === 'ca-show-exit') {
      closeShow();
      if (debateTurns.length) showAllTurns();
    } else if (btn.id === 'ca-btn-new') {
      const claimInput = document.getElementById('ca-claim-input');
      const sfSel = document.getElementById('ca-scifact-select');
      if (claimInput) claimInput.value = '';
      if (sfSel) sfSel.value = '';
      updateCount();
      sendBridge({ action: 'clear_case' });
    } else if (btn.id === 'ca-btn-copy') {
      const plainBox = document.getElementById('ca-plain-summary');
      if (!plainBox || !plainBox.value) return;
      await navigator.clipboard.writeText(plainBox.value);
      btn.textContent = 'Copied!';
      setTimeout(() => { btn.textContent = 'Copy Summary'; }, 1500);
    } else if (btn.id === 'ca-btn-download') {
      if (!latestMarkdown) return;
      const blob = new Blob([latestMarkdown], { type: 'text/markdown;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'courtroom_case.md';
      a.click();
      URL.revokeObjectURL(url);
    } else if (btn.id === 'ca-btn-ask') {
      const qaInput = document.getElementById('ca-qa-input');
      sendBridge({ action: 'ask_qa', question: qaInput ? qaInput.value : '' });
    }
  });

  document.addEventListener('change', (ev) => {
    const el = ev.target;
    if (!el) return;
    if (el.id === 'ca-scifact-select' && el.value) {
      const claimInput = document.getElementById('ca-claim-input');
      if (claimInput) { claimInput.value = el.value; updateCount(); }
    } else if (el.id === 'ca-squad-select' && el.value) {
      const qaInput = document.getElementById('ca-qa-input');
      if (qaInput) qaInput.value = el.value;
    } else if (el.id === 'ca-run-select') {
      sendBridge({ action: 'select_run', label: el.value });
    } else if (el.id === 'ca-show-speed') {
      showSpeed = el.value || '1';
      if (showSpeed !== 'manual' && !showTypeTimer && !showNextTimer && showIdx + 1 < showScenes.length) {
        const mult = showSpeed === '0.5' ? 2.0 : (showSpeed === '2' ? 0.5 : 1.0);
        showNextTimer = setTimeout(() => { if (!showPaused) playShowScene(showIdx + 1); }, Math.round(1200 * mult));
      }
    }
  });

  document.addEventListener('input', (ev) => {
    if (ev.target && ev.target.id === 'ca-claim-input') updateCount();
  });

  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') closeShow();
  });
}
"""

COURTROOM_HEAD = f"<script>({INIT_JS})();</script>"

