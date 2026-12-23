// LinguaForge app.js — vanilla JS, no framework, no build step

// ── Utilities ─────────────────────────────────────────────────────────────────
let _speechSource = null;
let _translationEvidence = null;
function speechEvidenceNote() {
  if (_speechSource?.method === 'local_translation') return 'Unverified model-generated text. Further analysis does not verify its meaning or fidelity to the original source. Automatic learning cards are unavailable; add manually checked material in Flashcards.';
  return _speechSource ? 'Unverified speech-derived text. Analysis and translation describe the supplied transcript, not verified speech content. Check names, numbers, negation and word boundaries against the recording. Automatic learning cards are unavailable for this input; add manually checked material in Flashcards.' : '';
}
function escHtml(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

// One badge style for where a piece of content comes from.
// kind: "checked" (attested or rule-checked), "predicted" (model output), "guess" (heuristic).
// The detail text is already escaped HTML and opens on click.
function evBadge(kind, label, detailHtml) {
  const k = ["checked", "predicted", "guess"].includes(kind) ? kind : "predicted";
  if (!detailHtml) return `<span class="ev ev-${k}"><span class="ev-label">${escHtml(label)}</span></span>`;
  return `<details class="ev ev-${k}"><summary><span class="ev-label">${escHtml(label)}</span></summary><div class="ev-detail">${detailHtml}</div></details>`;
}

async function api(url, body) {
  const opts = body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : {};
  const r = await fetch(url, opts);
  const d = await r.json();
  if (!r.ok) throw new Error(d.error || `${url} failed`);
  return d;
}
function el(tag, cls, html) {
  const n = document.createElement(tag);
  if (cls)  n.className = cls;
  if (html) n.innerHTML = html;
  return n;
}

// ── State ─────────────────────────────────────────────────────────────────────
let _allLangs   = [];
let _srcCode    = "";        // "" = auto-detect
let _srcName    = "Auto-detect";
let _tgtCode    = "en";
let _tgtName    = "English";
let _reviewQ    = [];
let _reviewIdx  = 0;

const CONTENT_POS   = new Set(["NOUN","PROPN","VERB","ADJ","ADV"]);
const POS_PLAIN     = { NOUN:"noun", PROPN:"proper noun", VERB:"verb", AUX:"aux. verb", ADJ:"adjective", ADV:"adverb", DET:"article", PREP:"preposition", ADP:"adposition", CONJ:"conjunction", CCONJ:"conjunction", SCONJ:"conjunction", PRON:"pronoun" };
const POS_CSS       = { NOUN:"noun", PROPN:"noun", VERB:"verb", AUX:"verb", ADJ:"adj", ADV:"adv" };
const SPEECH_TAGS   = { en:"en-US", es:"es-ES", fr:"fr-FR", de:"de-DE", ja:"ja-JP", ar:"ar-SA", ru:"ru-RU", zh:"zh-CN", ko:"ko-KR", pt:"pt-BR", it:"it-IT", nl:"nl-NL", pl:"pl-PL", tr:"tr-TR", sv:"sv-SE", nb:"nb-NO", nn:"nn-NO" };

// ── Language picker ───────────────────────────────────────────────────────────
// Creates a reusable picker component. allowAuto adds the "Auto-detect" row.
function LangPicker({ btnId, dropdownId, nameId, allowAuto, onChange }) {
  const btn  = document.getElementById(btnId);
  const dd   = document.getElementById(dropdownId);
  const name = document.getElementById(nameId);
  let isOpen = false;

  function setLabel(code, n) {
    name.textContent = n;
    onChange(code, n);
  }

  function fillList(list, query) {
    list.innerHTML = "";
    const q = query.toLowerCase();
    const shown = _allLangs.filter(l => !q || l.code.includes(q) || l.name.toLowerCase().includes(q) || l.script.toLowerCase().includes(q));
    if (!shown.length) {
      list.appendChild(el("div", "lp-empty", "No match"));
      return;
    }
    if (q) {
      for (const l of shown) list.appendChild(makeRow(l));
    } else {
      const groups = {};
      for (const l of shown) (groups[l.script] = groups[l.script] || []).push(l);
      for (const [script, langs] of Object.entries(groups)) {
        const lbl = el("div", "lp-group-label"); lbl.textContent = script; list.appendChild(lbl);
        for (const l of langs) list.appendChild(makeRow(l));
      }
    }
  }

  function makeRow(l) {
    const b = el("button", "lp-item");
    b.type = "button";
    b.innerHTML = `<span class="lp-item-code">${escHtml(l.code)}</span><span class="lp-item-name">${escHtml(l.name)}</span>${l.caps?.morphology ? '<span class="lp-item-deep" title="Morphology evidence available">morph</span>' : ""}`;
    b.addEventListener("click", () => { close(); setLabel(l.code, l.name); });
    return b;
  }

  function open() {
    isOpen = true;
    dd.innerHTML = "";
    btn.classList.add("open");

    if (allowAuto) {
      const a = el("button", "lp-auto"); a.type = "button";
      a.innerHTML = `<span class="lp-auto-code">auto</span><span class="lp-auto-name">Auto-detect</span><span class="lp-auto-tag">recommended</span>`;
      a.addEventListener("click", () => { close(); setLabel("", "Auto-detect"); });
      dd.appendChild(a);
    }

    const sw = el("div", "lp-search-wrap");
    const si = el("input"); si.type = "text"; si.placeholder = `Search ${_allLangs.length || 148} languages…`; si.autocomplete = "off";
    sw.appendChild(si); dd.appendChild(sw);

    const list = el("div", "lp-list"); dd.appendChild(list);
    dd.appendChild(el("div", "lp-footer", "<i>morph</i> marks languages with morphology evidence. It does not indicate translation support."));

    fillList(list, "");
    si.setAttribute("aria-label", "Search languages");
    si.addEventListener("input", () => fillList(list, si.value));
    si.addEventListener("keydown", e => { if (e.key === "Escape") { close(); btn.focus(); } });

    dd.classList.remove("hidden");
    requestAnimationFrame(() => si.focus());
  }

  function close() {
    isOpen = false;
    dd.classList.add("hidden");
    btn.classList.remove("open");
  }

  btn.addEventListener("click", (e) => { e.stopPropagation(); isOpen ? close() : open(); });
  document.addEventListener("click", (e) => { if (isOpen && !btn.contains(e.target) && !dd.contains(e.target)) close(); });

  return { setLabel };
}

// Wire up the two pickers
const srcPicker = LangPicker({ btnId:"src-btn", dropdownId:"src-dropdown", nameId:"src-name", allowAuto:true, onChange:(c,n)=>{ _srcCode=c; _srcName=n; document.getElementById("results").classList.add("hidden"); } });
const tgtPicker = LangPicker({ btnId:"tgt-btn", dropdownId:"tgt-dropdown", nameId:"tgt-name", allowAuto:false, onChange:(c,n)=>{ _tgtCode=c; _tgtName=n; document.getElementById("results").classList.add("hidden"); } });

// Swap source ↔ target languages
document.getElementById("swap-btn").addEventListener("click", () => {
  // Can't swap when source is auto-detect (nothing concrete to put in target)
  if (!_srcCode) return;
  const hadVisibleResult = !document.getElementById('results').classList.contains('hidden');
  const transText = document.querySelector(".trans-text");
  const [prevSrcCode, prevSrcName, prevTgtCode, prevTgtName] =
        [_srcCode, _srcName, _tgtCode, _tgtName];
  srcPicker.setLabel(prevTgtCode, prevTgtName);
  tgtPicker.setLabel(prevSrcCode, prevSrcName);
  // Also swap the textarea content with the last translation if present
  if (transText && transText.textContent.trim() && hadVisibleResult) {
    document.getElementById("main-input").value = transText.textContent.trim();
    if (_translationEvidence) _speechSource = {..._translationEvidence};
    document.getElementById("results").classList.add("hidden");
  }
});

// Load language list from server
(async () => {
  try {
    const data = await api("/api/languages");
    _allLangs = data.languages;
    const cardLanguages = document.getElementById("add-lang");
    cardLanguages.innerHTML = "";
    for (const language of _allLangs) {
      const option = document.createElement("option");
      option.value = language.code; option.textContent = `${language.name} (${language.code})`;
      cardLanguages.appendChild(option);
    }
    cardLanguages.value = "en";
  } catch {
    document.getElementById("src-name").textContent = "Language list unavailable. Reload the page.";
  }
})();

// ── Main pipeline ─────────────────────────────────────────────────────────────
document.getElementById("go-btn").addEventListener("click", runTranslate);
document.getElementById('main-input').addEventListener('input', () => {
  // Editing a predicted transcript cannot establish fidelity to the recording.
  // Clearing the input begins a new, independent typed-text workflow.
  if (!document.getElementById('main-input').value.trim() && _speechSource) {
    _speechSource = null;
    document.getElementById('local-speech-status').textContent = 'Generated input cleared. New typed text starts an independent analysis.';
  } else if (_speechSource) {
    document.getElementById('local-speech-status').textContent = _speechSource.method==='local_translation'
      ? 'Edited model-generated text remains unverified; check it against the source.'
      : 'Edited speech-derived text remains unverified; check it against the recording.';
  }
  document.getElementById('results').classList.add('hidden');
});
document.getElementById("main-input").addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") runTranslate();
});

async function runTranslate() {
  const sourceCode = _srcCode, targetCode = _tgtCode;
  const text = document.getElementById("main-input").value.trim();
  const sourceEvidence = _speechSource ? {..._speechSource} : null;
  if (!text) return;

  const goBtn     = document.getElementById("go-btn");
  if (goBtn.disabled) return;
  const goLabel   = document.getElementById("go-label");
  const goSpinner = document.getElementById("go-spinner");
  goBtn.disabled = true;
  goLabel.textContent = "Analyzing…";
  goSpinner.classList.remove("hidden");

  try {
    const analysis = await api("/api/analyze", { text, lang: sourceCode || "auto",input_evidence:sourceEvidence, target: targetCode });
    const detectResult = analysis.detection;
    const effectiveSrc = analysis.lang;
    const morph = analysis.morphology;
    const gram = analysis.grammar;
    let trans;
    try {
      if (effectiveSrc.toLowerCase() === targetCode.toLowerCase()) {
        trans = {translation:text,raw_translation:text,method:"identity",attention:null,
          model_status:"Source and target selections match; showing your original text. No translation or correction was performed."};
      } else {
        trans = await api("/api/translate", { text, direction: `${effectiveSrc}→${targetCode}`, beam: 4,input_evidence:sourceEvidence });
      }
    } catch (error) {
      trans = { error: error.message || "Unavailable" };
    }

    if (_srcCode !== sourceCode || _tgtCode !== targetCode || document.getElementById("main-input").value.trim() !== text) return;
    if (JSON.stringify(_speechSource)!==JSON.stringify(sourceEvidence)) return;
    renderDetect(detectResult, effectiveSrc, sourceEvidence);
    const speechNote = speechEvidenceNote();
    if (speechNote) document.getElementById('detect-card').innerHTML += `<div class="det-input">${evBadge('predicted', sourceEvidence?.method==='local_translation' ? 'model-generated input' : 'transcribed input', escHtml(speechNote))}</div>`;
    renderTranslation(trans, effectiveSrc);
    renderWords(morph, effectiveSrc);
    renderGrammar(gram, effectiveSrc);
    document.getElementById("body-grammar").innerHTML += renderRegister(analysis.register);
    renderVocab(morph, effectiveSrc, analysis);
    renderAdvanced(morph, effectiveSrc);
    renderAttention(trans?.attention || null);

    // Badge for Words
    if (morph) {
      const words = (morph.tokens||[]).filter(t => t.pos !== "PUNCT" && t.surface.trim());
      setBadge("badge-words", `${words.length} ${morph.capabilities?.tokenization === "characters" ? "character tokens" : "tokens"}`);
    }

    const results = document.getElementById("results");
    results.classList.remove("hidden");
    results.scrollIntoView({ behavior: "smooth", block: "nearest" });

  } catch (e) {
    for (const id of ["trans-card","body-words","body-grammar","body-vocab","body-advanced","body-attention"]) {
      document.getElementById(id).innerHTML = "";
    }
    for (const id of ["badge-words","badge-grammar","badge-vocab"]) setBadge(id, "");
    document.getElementById("detect-card").innerHTML = `<div class="low-conf-warn">${escHtml(e.message)}</div>`;
    document.getElementById("results").classList.remove("hidden");
  } finally {
    goBtn.disabled = false;
    goLabel.textContent = "Analyze";
    goSpinner.classList.add("hidden");
  }
}

function setBadge(id, text, color) {
  const b = document.getElementById(id);
  if (!b) return;
  b.textContent = text;
  b.classList?.toggle("is-alert", !!color);
}

// ── Render: language detection ────────────────────────────────────────────────
function renderDetect(r, analysisLang, sourceEvidence) {
  const generated = !!sourceEvidence || r.evidence_scope === 'generated_text';
  const pct = Math.round(r.confidence * 100);
  const disagrees = analysisLang && analysisLang.split('-')[0] !== r.language.split('-')[0];
  const used = escHtml(analysisLang || r.language);
  const score = generated
    ? evBadge('predicted', 'Transcript/text hypothesis',
        `Language detection examines generated text, not the original audio. Its ranking cannot verify the spoken language. Analysis language: ${used}.`)
    : evBadge(r.confidence < 0.3 ? 'guess' : 'predicted', `detected, score ${pct}%`,
        `Detection score ${pct}% (uncalibrated). Detection scores do not measure linguistic correctness. Analysis language: ${used}.`);

  document.getElementById("detect-card").innerHTML = `
    <div class="det-row">
      <span class="det-code">${escHtml(r.language)}</span>
      <span class="det-name">${escHtml(r.name)}</span>
      <span class="det-meta">${escHtml(r.script)} script${r.regional_cues?.points_to?.length ? `, regional vocabulary cues: ${escHtml(r.regional_cues.points_to.join(" / "))} (${escHtml(r.regional_cues.strength)})` : ""}${r.is_mixed ? `, <span class="det-mixed">mixed script</span>` : ""}</span>
      ${score}
    </div>
    ${disagrees ? `<div class="low-conf-warn">Automatic detection says ${escHtml(r.language)}, but you selected ${used}. Analysis uses your selection; check that it matches the text.</div>` : ''}
    ${!generated && r.confidence < 0.3 ? `<div class="low-conf-warn">Weak detection evidence. Check the source language.</div>` : ""}`;
}

// ── Render: translation ───────────────────────────────────────────────────────
function renderTranslation(r, srcLang) {
  _translationEvidence = r && !r.error && r.method!=='identity'
    ? (r.output_evidence || {method:'local_translation',language:_tgtCode}) : null;
  const card = document.getElementById("trans-card");

  if (r.error) {
    const noModel = r.error.includes("No trained model") || r.error.includes("no such endpoint");
    card.innerHTML = `
      <div class="trans-header"><span class="trans-dir-label">Translation into ${escHtml(_tgtName)}</span></div>
      <div class="trans-unavail">
        ${noModel
          ? `<p>No translation model is installed for <b>${escHtml(srcLang)}</b> to <b>${escHtml(_tgtCode)}</b>.</p>
             <p class="muted-sm">${escHtml(r.error)}</p>`
          : `<p>${escHtml(r.error)}</p>`
        }
      </div>`;
    return;
  }

  const identity = r.method === "identity";
  const status = escHtml(r.model_status || 'Local Transformer; quality unverified.');
  const badge = identity
    ? evBadge('checked', 'your text', status)
    : r.low_confidence
      ? evBadge('guess', 'review recommended', `${status} The review flag is a heuristic signal, not a calibrated probability of correctness.`)
      : evBadge('predicted', 'model translation', status);

  const normalizedNote = r.normalized_input
    ? `<p class="trans-normalized">Normalized input: <em>${escHtml(r.normalized_input)}</em></p>`
    : "";

  const literalBlock = r.literal_fallback
    ? `<div class="trans-literal">
         <span class="trans-literal-label">Unverified word-by-word alternative (not a correction):</span>
         <span class="trans-literal-text">${escHtml(r.literal_fallback)}</span>
       </div>`
    : "";

  const coverageNote = r.coverage_warnings?.length
    ? `<div class="low-conf-warn">Review source numbers or amounts not matched in the output: ${r.coverage_warnings.map(escHtml).join(', ')}. This check is heuristic; values may be written differently.</div>`
    : "";

  card.innerHTML = `
    <div class="trans-header">
      <span class="trans-dir-label">${identity ? `Original text, ${escHtml(srcLang)}` : `Translation, ${escHtml(srcLang)} to ${escHtml(_tgtCode)}`}</span>
      ${badge}
      <button class="tts-btn" id="tts-btn" type="button">Listen</button>
    </div>
    ${normalizedNote}
    ${r.translation ? `<p class="trans-text">${escHtml(r.translation)}</p>` : `<p class="trans-empty">No output</p>`}
    ${coverageNote}
    ${literalBlock}`;

  const ttsBtn = document.getElementById("tts-btn");
  if (!window.speechSynthesis || typeof SpeechSynthesisUtterance === "undefined") {
    ttsBtn.disabled = true; ttsBtn.textContent = "Browser audio unavailable"; return;
  }
  ttsBtn.title = "Uses browser speech synthesis, not a LinguaForge voice model";
  ttsBtn.addEventListener("click", () => {
    if (window.speechSynthesis.speaking) {
      window.speechSynthesis.cancel();
      ttsBtn.classList.remove("playing"); ttsBtn.textContent = "Listen";
      return;
    }
    const u = new SpeechSynthesisUtterance(r.translation || "");
    u.lang = SPEECH_TAGS[_tgtCode] || _tgtCode;
    u.onstart = () => { ttsBtn.classList.add("playing"); ttsBtn.textContent = "Stop"; };
    u.onend   = () => { ttsBtn.classList.remove("playing"); ttsBtn.textContent = "Listen"; };
    u.onerror = () => { ttsBtn.classList.remove("playing"); ttsBtn.textContent = "Audio unavailable. Retry"; };
    window.speechSynthesis.speak(u);
  });
}

// ── Render: word-by-word breakdown ────────────────────────────────────────────
function feats(f) {
  const p = [];
  if ((f.Tense || f.tense) === "Past") p.push("past");
  if ((f.Tense || f.tense) === "Pres") p.push("present");
  if ((f.Number || f.number) === "Plur") p.push("plural");
  if ((f.Gender || f.gender) === "Fem") p.push("feminine");
  if ((f.Gender || f.gender) === "Masc") p.push("masculine");
  return p.join(" · ");
}

function analysisLabel(t) {
  return t.method === "corpus_context" ? "Context prediction" :
    t.method === "corpus_lookup" ? "Corpus-attested" :
    t.method === "corpus_ambiguous" ? "Ambiguous corpus matches" :
    t.method === "english_affix_rules" ? "Heuristic affix rules" :
    t.method === "structural" ? "Punctuation / number" : "Morphology unavailable";
}

function renderPosUncertainty(t) {
  const evidence = t.pos_uncertainty;
  if (!evidence || !evidence.applies_to_returned_pos) return "";
  const calibration = evidence.calibration;
  const estimate = calibration && !calibration.outside_observed_bins
    ? `POS reliability estimate: ${Math.round(calibration.accuracy_estimate * 100)}% on development data · ${calibration.development_observations} supporting observations.`
    : "POS model score is uncalibrated for this input.";
  return `<div class="limited-note">${escHtml(estimate)} Assumes correct token and sentence boundaries; it does not verify the lemma or meaning.</div>`;
}

function renderEvidence(t) {
  if (!t.candidates?.length) return "";
  const entries = t.candidates.map((c, index) => {
    const featureText = Object.entries(c.features || {}).map(([k,v]) => `${k}=${v}`).join(", ");
    const examples = (c.examples || []).map(e => `${e.sentence_id}, token ${e.token_id}, line ${e.line}`).join("; ");
    const source = c.source || {};
    let sourceLabel = escHtml(source.name || "Source");
    try {
      const url = new URL(source.url);
      if (["http:", "https:"].includes(url.protocol)) sourceLabel = `<a href="${escHtml(url.href)}" target="_blank" rel="noopener noreferrer">${sourceLabel}</a>`;
    } catch (_) { /* Retain source text when it has no usable public URL. */ }
    const selected = t.method === "corpus_context" && t.selected_candidate_indices?.includes(index) ? " · selected by context model" : "";
    return `<li><b>${escHtml(c.lemma)}</b> · ${escHtml(c.pos)} ${escHtml(featureText)}${selected}<br>
      ${c.observations} corpus observation${c.observations === 1 ? "" : "s"} · ${sourceLabel}<br>
      ${escHtml(examples)} · ${escHtml(source.declared_license || "")}</li>`;
  }).join("");
  return `<details><summary>${t.candidates.length} attested interpretation${t.candidates.length === 1 ? "" : "s"}</summary><ul>${entries}</ul></details>`;
}

// Visible text is kept short; the full label is read by screen readers and shown on hover.
function glossMark(cls, mark, full, shown) {
  return `<span class="${cls} mk-${mark}" title="${escHtml(full)}"><span class="sr">${escHtml(full)}</span><span aria-hidden="true">${escHtml(shown)}</span></span>`;
}

function renderWords(r, lang) {
  const body = document.getElementById("body-words");
  if (!r) { body.innerHTML = `<div class="unavail-note">Word breakdown unavailable.</div>`; return; }

  const tokens = (r.tokens || []).filter(t => t.pos !== "PUNCT" && t.surface.trim());

  let html = `<div class="gloss${r.limited ? " is-limited" : ""}">`;
  for (const t of tokens) {
    const isContent = CONTENT_POS.has(t.pos);
    const posLabel  = POS_PLAIN[t.pos];
    const posCls    = POS_CSS[t.pos] || "other";
    const ft        = feats(t.features || {});
    const showRoot  = t.root && ["heuristic", "corpus_attested", "predicted"].includes(t.root_status) && t.root !== t.surface;
    const isVerb    = (t.pos === "VERB" || t.pos === "AUX") && lang.split("-")[0] === "es";
    const verbForm  = isVerb ? (t.root || t.surface) : null;
    const tag       = isVerb ? "button" : "div";
    const rootMark  = t.root_status === "corpus_attested" ? "checked" : t.root_status === "predicted" ? "predicted" : "guess";
    const rootName  = t.root_status === "corpus_attested" ? "Corpus lemma" : t.root_status === "predicted" ? "Predicted lemma" : "Heuristic stem";
    const posMark   = t.pos_status === "corpus_attested" ? "checked" : t.pos_status === "predicted" ? "predicted" : "guess";
    const flags = [];
    if (t.method === "corpus_ambiguous") flags.push(glossMark("g-flag", "guess", `${t.candidates.length} possible analyses`, `${t.candidates.length} readings`));
    if (t.grammar_issue_indices?.length) flags.push(glossMark("g-flag is-rule", "checked", "Rule finding · see grammar notes", "rule finding"));
    if (t.pos_review_recommended) flags.push(glossMark("g-flag", "guess", "POS needs extra review", "check tag"));
    if (isVerb) flags.push(`<span class="g-flag wc-conj-hint">conjugate</span>`);

    html += `<${tag} class="g-word ${isContent ? "is-content" : "is-function"}${isVerb ? ' is-verb-clickable' : ''}"${isVerb ? ` type="button" data-verb="${escHtml(verbForm)}" aria-expanded="false" title="Show the conjugation table"` : ""}>
      <span class="g-surface">${escHtml(t.surface)}</span>
      ${showRoot ? glossMark("g-lemma", rootMark, `${rootName}: ${t.root}`, t.root) : `<span class="g-lemma g-empty" aria-hidden="true"></span>`}
      ${posLabel ? glossMark(`g-pos pos-${posCls}`, posMark, `${t.pos_status === "corpus_attested" ? "Attested" : "Predicted"} ${posLabel}`, posLabel) : `<span class="g-pos g-empty" aria-hidden="true"></span>`}
      ${ft && !r.limited ? `<span class="g-feats">${escHtml(ft)}</span>` : ""}
      ${flags.join("")}
    </${tag}>`;
  }
  html += `</div>`;

  const notes = [r.limited ? escHtml(r.limited_note || "Linguistic morphology is unavailable for this language.") : "",
    escHtml(r.analysis_note || "Analyses are heuristic and need review.")].filter(Boolean).join(" ");
  const typology = r.typology
    ? evBadge("checked", `${r.typology} morphology`, r.typology_note ? escHtml(r.typology_note) : "")
    : "";
  html += `<div class="gloss-key">
    ${typology}
    <span class="mk-sample mk-checked">attested</span>
    <span class="mk-sample mk-predicted">predicted</span>
    <span class="mk-sample mk-guess">heuristic</span>
    ${evBadge(r.limited ? "guess" : "predicted", r.limited ? "limited coverage" : "how to read this", notes)}
  </div>`;
  html += `<div id="conj-panel" class="conj-panel" style="display:none"></div>`;
  body.innerHTML = html;

  // Verb columns open the conjugation table below the gloss.
  body.querySelectorAll(".is-verb-clickable").forEach(chip => {
    chip.addEventListener("click", async () => {
      const verb = chip.dataset.verb;
      const panel = document.getElementById("conj-panel");
      body.querySelectorAll(".is-verb-clickable").forEach(other => other.setAttribute("aria-expanded", "false"));
      if (panel.dataset.verb === verb && panel.style.display !== "none") {
        panel.style.display = "none";
        panel.dataset.verb = "";
        return;
      }
      chip.setAttribute("aria-expanded", "true");
      panel.dataset.verb = verb;
      panel.style.display = "block";
      panel.innerHTML = `<div class="conj-loading">Loading conjugation for <b>${escHtml(verb)}</b>…</div>`;
      try {
        const d = await api("/api/conjugate", { verb });
        panel.innerHTML = renderConjugationTable(d);
      } catch (e) {
        panel.innerHTML = `<div class="conj-error">${escHtml(e.message)}</div>`;
      }
    });
  });
}

function renderConjugationTable(d) {
  const TENSE_ORDER = ["present","preterite","imperfect","future","conditional","subjunctive"];
  // Predicted tables come from the learned inflection model (or the regular pattern without it).
  const conf = d.confidence == null ? "" : ` Lowest cell confidence ${Math.round(d.confidence * 100)}%; ${d.low_confidence_cells || 0} forms below ${Math.round((d.confidence_threshold || 0) * 100)}% are marked ?.`;
  const badge = d.predicted
    ? evBadge("predicted", "predicted forms", `${escHtml(d.verb_class || "predicted")}. These forms have not been checked against a reference.${conf}`)
    : d.is_regular
      ? `<span class="conj-badge regular">regular ${escHtml(d.verb_class)}</span>`
      : `<span class="conj-badge irregular">irregular</span>`;
  const notes = d.person_notes || {};
  const personCell = (f) => {
    const key = f.person_es.includes("usted") ? "usted" : f.person_es === "vosotros" ? "vosotros" : "";
    const label = escHtml(f.person_es) + (key === "vosotros" ? "<sup>Spain</sup>" : "");
    return key && notes[key] ? `<td class="cp-es" title="${escHtml(notes[key])}">${label}</td>` : `<td class="cp-es">${label}</td>`;
  };
  const formCell = (f) => {
    const form = f.form ? escHtml(f.form) : "—";
    const low = f.low_confidence
      ? `<sup class="cp-low" title="Model confidence ${Math.round((f.confidence || 0) * 100)}%">?</sup>` : "";
    return `${form}${low}`;
  };
  const tenseBlock = (t, rows) => `<div class="conj-tense">
      <div class="conj-tense-name"${t.note ? ` title="${escHtml(t.note)}"` : ""}>${escHtml(t.name)}</div>
      <table class="conj-table">${rows}</table></div>`;

  let html = `<div class="conj-header">
    <span class="conj-inf">${escHtml(d.infinitive)}</span>
    <span class="conj-en">${escHtml(d.english)}</span>
    ${badge}
  </div>
  <dl class="conj-forms-meta">
    <div><dt>Gerund</dt><dd><b>${escHtml(d.gerund_es)}</b> (${escHtml(d.gerund_en)})</dd></div>
    <div><dt>Past participle</dt><dd><b>${escHtml(d.participle_es)}</b> (${escHtml(d.participle_en)})</dd></div>
  </dl>`;

  if (d.notes && d.notes.length) {
    html += `<ul class="conj-notes">${d.notes.map(n => `<li>${escHtml(n)}</li>`).join("")}</ul>`;
  }

  html += `<div class="conj-tense-grid">`;
  for (const tk of TENSE_ORDER) {
    const t = d.tenses[tk];
    if (!t) continue;
    html += tenseBlock(t, t.forms.map(f => `<tr>
        ${personCell(f)}
        <td class="cp-en">${escHtml(f.person_en)}</td>
        <td class="cp-form">${formCell(f)}</td>
      </tr>`).join(""));
  }
  // Imperfect subjunctive: -ra and -se side by side.
  const ra = d.tenses.imperfect_subjunctive, se = d.tenses.imperfect_subjunctive_se;
  if (ra) {
    html += tenseBlock({...ra, name: "Imperfect subjunctive (-ra / -se)", note: se ? se.note : ra.note},
      ra.forms.map((f, i) => `<tr>${personCell(f)}
        <td class="cp-form">${formCell(f)}${se ? ` / ${formCell(se.forms[i])}` : ""}</td></tr>`).join(""));
  }
  const imp = d.tenses.imperative;
  if (imp) {
    html += tenseBlock(imp, imp.forms.filter(f => f.form).map(f => `<tr>${personCell(f)}
        <td class="cp-form">${formCell(f)}</td></tr>`).join("") +
      `<tr><td colspan="2" class="cp-en">Negative: no + present subjunctive</td></tr>`);
  }
  // Compound tenses: haber in three tenses + the participle.
  const compound = ["present_perfect", "pluperfect", "future_perfect"].filter(k => d.tenses[k]);
  if (compound.length) {
    const aux = (k, i) => escHtml(d.tenses[k].forms[i].form.split(" ")[0]);
    html += `<div class="conj-tense conj-compound">
      <div class="conj-tense-name" title="haber + past participle">Compound tenses: haber + <b>${escHtml(d.participle_es)}</b></div>
      <table class="conj-table"><tr><td></td>${compound.map(k => `<td class="cp-en">${escHtml(d.tenses[k].name.split(" (")[0])}</td>`).join("")}</tr>
      ${d.tenses[compound[0]].forms.map((f, i) => `<tr>${personCell(f)}${compound.map(k => `<td class="cp-form">${aux(k, i)}</td>`).join("")}</tr>`).join("")}
      </table></div>`;
  }
  html += `</div>`;
  if (notes.vosotros) html += `<p class="conj-notes">${escHtml(notes.vosotros)} ${escHtml(notes.usted || "")}</p>`;
  return html;
}

// ── Render: grammar notes ─────────────────────────────────────────────────────
function renderGrammar(r, lang) {
  const body = document.getElementById("body-grammar");

  if (!r) {
    body.innerHTML = `<p class="unavail-note">Grammar checking is available for <b>English, Spanish, and French</b>. Detected: <b>${escHtml(lang.toUpperCase())}</b>.</p>`;
    setBadge("badge-grammar", "");
    return;
  }
  const footnote = `<p class="unavail-note">${escHtml(r.analysis_note || "Rule findings are heuristics.")}</p>`;
  if (!r.errors || !r.errors.length) {
    body.innerHTML = `<p class="grammar-ok">${r.limited ? escHtml(r.limited_note || "Limited grammar coverage.") : "No issues found by the available rules."}</p>${footnote}`;
    setBadge("badge-grammar", r.limited ? "Limited coverage" : "No rule findings");
    return;
  }

  setBadge("badge-grammar", `${r.errors.length} issue${r.errors.length > 1 ? "s" : ""}`, "alert");
  body.innerHTML = `<ol class="grammar-list">${r.errors.map(e => `
    <li class="grammar-issue ${["error", "warning", "style"].includes(e.severity) ? e.severity : "warning"}">
      <span class="gi-sev">${escHtml(e.severity)}</span> <span class="gi-cat">${escHtml(e.category)}</span>
      <p>${escHtml(e.message)}</p>
      ${e.suggestion ? `<p class="gi-fix">Suggestion: ${escHtml(e.suggestion)}</p>` : ""}
    </li>`).join("")}</ol>${footnote}`;
  if (r.limited_note) body.innerHTML += `<p class="unavail-note">${escHtml(r.limited_note)}</p>`;
}

// Formal / informal "you" notes (rule-based, from the analysis "register" field).
function renderRegister(reg) {
  const notes = reg?.notes || [];
  if (!notes.length) return "";
  return `<ol class="grammar-list gloss-section">${notes.map(n => `
    <li class="grammar-issue style">
      <span class="gi-sev">formal / informal you</span> <span class="gi-cat">${escHtml((n.surfaces || []).join(", "))}</span>
      ${evBadge("checked", "grammar rule", escHtml(reg.note || ""))}
      <p>${escHtml(n.note)}</p>
    </li>`).join("")}</ol>`;
}

// ── Render: key vocabulary ────────────────────────────────────────────────────
function vocabularyEvidence(token, morphology, analysis) {
  if (!analysis) return token;
  const index = morphology.tokens.indexOf(token);
  const syntax = morphology.syntax;
  return {...token, occurrences:[{token_index:index,surface:token.surface,span:token.span,analysis:{...token}}],
    context:{language_selection:analysis.language_selection,
      input_evidence:analysis.input_evidence || null,
      grammar_status:analysis.grammar?.status,
      grammar_findings:(token.grammar_issue_indices || []).map(i=>analysis.grammar.errors[i]),
      failed_rules:analysis.grammar?.failed_rules || [],
      sentences:(morphology.sentences || []).filter(s=>index>=s.token_range[0] && index<s.token_range[1]),
      form_relationships:(morphology.relationships || []).filter(link=>link.token_indices.includes(index)),
      syntax:syntax ? {...syntax,arcs:syntax.arcs.filter(arc=>arc.token_index===index || arc.head_token_index===index)
        .map(arc=>({...arc,surface:morphology.tokens[arc.token_index].surface,
          head_surface:arc.head_token_index == null ? null : morphology.tokens[arc.head_token_index].surface}))} : null}};
}

function renderVocab(r, lang, analysis) {
  const body = document.getElementById("body-vocab");

  if (speechEvidenceNote() || analysis?.input_evidence) {
    setBadge('badge-vocab',(analysis?.input_evidence || _speechSource)?.method==='local_translation' ? 'Review source first' : 'Review transcript first');
    body.innerHTML = `<p class="unavail-note">Automatic vocabulary cards are unavailable for model-generated input. Add manually checked material in Flashcards.</p>`;
    return;
  }

  if (!r || r.capabilities?.pos === "default_heuristic") {
    body.innerHTML = `<p class="unavail-note">
      Suggested vocabulary needs language-specific POS rules. Add words manually for this language.
      <a href="#" id="open-fc-link">Open flashcards</a>
    </p>`;
    document.getElementById("open-fc-link")?.addEventListener("click", e => { e.preventDefault(); openFlashcards(); });
    return;
  }

  const words = (r.tokens || []).filter(t => CONTENT_POS.has(t.pos) && t.surface.trim().length > 1);
  if (!words.length) { body.innerHTML = `<p class="unavail-note">No content words found.</p>`; return; }

  setBadge("badge-vocab", `${words.length} words`);
  let html = `<div class="vocab-grid">`;
  for (const t of words) {
    const info = [POS_PLAIN[t.pos] ? `${t.pos_status === "corpus_attested" ? "Corpus-attested" : "Predicted"} ${POS_PLAIN[t.pos]}` : "", feats(t.features || {})].filter(Boolean).join(" · ");
    const root = ["heuristic", "corpus_attested"].includes(t.root_status) && t.root !== t.surface ? ` · ${t.root_status === "corpus_attested" ? "lemma" : "heuristic stem"}: <i>${escHtml(t.root)}</i>` : "";
    const rootInfo = t.root !== t.surface && ["heuristic", "corpus_attested", "predicted"].includes(t.root_status)
      ? ` · ${t.root_status === "corpus_attested" ? "lemma" : t.root_status === "predicted" ? "predicted lemma" : "heuristic stem"}: ${t.root}` : "";
    html += `<div class="vocab-row">
      <span class="vr-word">${escHtml(t.surface)}</span>
      <span class="vr-info">${escHtml(info)}${root}</span>
      <button class="vr-save" type="button" data-surface="${escHtml(t.surface)}" data-info="${escHtml(info + rootInfo)}" data-lang="${escHtml(lang)}" data-analysis="${escHtml(JSON.stringify(vocabularyEvidence(t,r,analysis)))}" aria-label="Save ${escHtml(t.surface)} to flashcards">Save</button>
    </div>`;
  }
  html += `</div><p class="unavail-note">Saving stores this analysis on a flashcard, not a verified translation. Add meanings yourself in Flashcards.</p>`;
  body.innerHTML = html;

  body.querySelectorAll(".vr-save").forEach(b => {
    b.addEventListener("click", async () => {
      if (b.classList.contains("saved")) return;
      b.disabled = true;
      try {
        await api("/api/add_card", { front: b.dataset.surface, back: b.dataset.info, lang: b.dataset.lang,
          analysis: JSON.parse(b.dataset.analysis), example: r.text });
        b.textContent = "Saved"; b.classList.add("saved");
      } catch (error) {
        b.textContent = "Save failed. Retry"; b.title = error.message;
      } finally { b.disabled = false; }
    });
  });
}

// ── Render: advanced / morphology ─────────────────────────────────────────────
function renderFormRelationships(r) {
  const links = r.relationships || [];
  if (!links.length) return "";
  return `<details><summary>Related forms in context (${links.length})</summary><ul>${links.map(link => {
    const surfaces = link.token_indices.map(i => r.tokens[i]?.surface || "").join(" ↔ ");
    const contrasts = link.contrasts.map(c => `${c.feature}: ${c.left} → ${c.right}. ${c.interpretation}`).join(" ");
    return `<li>${escHtml(surfaces)} · ${escHtml(link.lemma)} · ${escHtml(link.status)}<br>${escHtml(contrasts || "No differing shared feature annotations.")}<br>${escHtml(link.note)}</li>`;
  }).join("")}</ul></details>`;
}

function renderSyntax(r) {
  const syntax = r.syntax;
  if (!syntax || syntax.status === "unavailable") return `<p class="adv-limited">Syntax unavailable: no local dependency model for this language.</p>`;
  return `<details><summary>Experimental sentence structure</summary><p>${escHtml(syntax.note)}</p><ul>${syntax.arcs.map(arc => {
    const word = r.tokens[arc.token_index]?.surface || "";
    const head = arc.head_token_index == null ? "ROOT" : r.tokens[arc.head_token_index]?.surface || "";
    return `<li>${arc.sentence_index == null ? "" : `Sentence ${arc.sentence_index + 1} · `}${escHtml(head)} → ${escHtml(word)}: ${escHtml(arc.relation)} (predicted)</li>`;
  }).join("")}</ul>${syntax.skipped_sentences.length ? `<p>Some sentences exceeded the parser's token limit.</p>` : ""}</details>`;
}

// Tense, aspect, voice and a voice-normalised frame per clause, read off the parse by rules.
function renderClauses(r) {
  const info = r.clauses;
  if (!info || info.status === "unavailable") return "";
  const items = (info.sentences || []).flatMap(s => s.clauses.map(c => {
    const args = (c.arguments || []).filter(a => a.function !== "clausal complement")
      .map(a => `${escHtml(a.function)}: ${escHtml(a.text)}${a.via ? ` (shared through ${escHtml(a.via)})` : ""}`).join(" · ");
    const notes = (c.constructions || []).map(escHtml).join("; ");
    return `<li><b>${escHtml(c.form)}</b> · ${escHtml(c.label)}<br>${escHtml(c.explanation)}${args ? `<br>${args}` : ""}${notes ? `<br>${notes}` : ""}</li>`;
  }));
  if (!items.length) return "";
  const kind = info.status === "rule" ? "checked" : "predicted";
  const label = info.status === "rule" ? "rules over a checked parse" : "rules over a predicted parse";
  return `<details><summary>Clauses: tense, aspect and who did what (${items.length})</summary>${evBadge(kind, label, escHtml(info.note))}<ul>${items.join("")}</ul></details>`;
}

function renderAdvanced(r, lang) {
  const body = document.getElementById("body-advanced");
  if (!r) { body.innerHTML = `<p class="adv-limited">No data.</p>`; return; }

  const rows = (r.tokens || []).map(t => {
    const f = Object.entries(Object.keys(t.ud_features || {}).length ? t.ud_features : (t.features || {})).map(([k,v])=>`${k}=${v}`).join(", ");
    return `<tr>
      <td class="at-surface">${escHtml(t.surface)}</td>
      <td class="at-lemma">${["heuristic", "corpus_attested", "predicted"].includes(t.root_status) ? escHtml(t.root) : "—"}</td>
      <td><span class="pos-pill pos-${escHtml(t.pos)}">${escHtml(t.pos)}</span></td>
      <td class="at-code">${escHtml((t.morphemes||[]).join(" + "))||"—"}</td>
      <td class="at-code">${escHtml(f)||"—"}</td>
      <td class="at-code">${escHtml((t.subwords||[]).join(" + "))||"—"}</td>
      <td class="at-evidence">${analysisLabel(t)}${renderPosUncertainty(t)}${renderEvidence(t)}</td>
    </tr>`;
  }).join("");

  body.innerHTML = `${r.capabilities?.tokenization === "characters" ? `<p class="adv-limited">Character-level tokenization: these are not validated words or morphemes. POS labels use limited heuristics.</p>` : ""}<div class="adv-table-wrap"><table>
    <thead><tr><th>Surface</th><th>Lemma / proposed stem</th><th>POS</th><th>Proposed morphemes</th><th>Features</th><th>BPE subwords</th><th>Analysis &amp; evidence</th></tr></thead>
    <tbody>${rows}</tbody>
  </table></div>${renderFormRelationships(r)}${renderSyntax(r)}${renderClauses(r)}
  <div class="adv-limited">${escHtml(r.analysis_note || "Analyses need review.")} ${r.limited ? escHtml(r.limited_note || "") : ""}</div>`;
}

// ── Render: attention heatmap ─────────────────────────────────────────────────
function renderAttention(attn) {
  const body   = document.getElementById("body-attention");
  const badge  = document.getElementById("attn-badge");
  if (!attn || !attn.matrix || attn.matrix.length === 0) {
    body.innerHTML = `<p class="adv-limited">No attention data. It appears after a model translation.</p>`;
    if (badge) badge.textContent = "Source to output alignment";
    return;
  }

  const { matrix, src_tokens, tgt_tokens, entropy } = attn;
  const T_out = matrix.length;
  const T_src = src_tokens.length;

  // Clean BPE tokens for display: strip </w> marker, join subwords
  const cleanSrc = src_tokens.map(t => t.replace(/<\/w>$/, ""));
  const cleanTgt = tgt_tokens.map(t => t.replace(/<\/w>$/, ""));

  if (badge) badge.textContent = `${T_src} source × ${T_out} output tokens`;

  // Cell size — shrink for large sequences
  const cellW = Math.max(18, Math.min(42, Math.floor(560 / T_src)));
  const cellH = Math.max(18, Math.min(36, Math.floor(400 / T_out)));
  const labelW = 90;
  const headerH = 56;
  const svgW = labelW + T_src * cellW + 4 + headerH;
  const svgH = headerH + T_out * cellH + 4;

  // Build SVG heatmap
  let cells = "";
  for (let r = 0; r < T_out; r++) {
    for (let c = 0; c < T_src; c++) {
      const val = matrix[r][c];
      const alpha = Math.pow(val, 0.5);   // gamma-correct for perceptual linearity
      const x = labelW + c * cellW;
      const y = headerH + r * cellH;
      cells += `<rect x="${x}" y="${y}" width="${cellW - 1}" height="${cellH - 1}"
        class="hm-cell" fill-opacity="${alpha.toFixed(3)}"/>`;
    }
  }

  // Source token labels (rotated, top)
  let srcLabels = "";
  for (let c = 0; c < T_src; c++) {
    const x = labelW + c * cellW + cellW / 2;
    srcLabels += `<text x="${x}" y="${headerH - 6}" text-anchor="start"
      transform="rotate(-45 ${x} ${headerH - 6})"
      class="hm-src">${escHtml(cleanSrc[c])}</text>`;
  }

  // Target token labels (left side) + confidence bar
  let tgtLabels = "";
  for (let r = 0; r < T_out; r++) {
    const y = headerH + r * cellH + cellH / 2 + 4;
    const conf = entropy ? (1 - entropy[r]) : 1;
    const barW = Math.round(conf * 20);
    tgtLabels += `<text x="${labelW - 26}" y="${y}" text-anchor="end"
      class="hm-tgt">${escHtml(cleanTgt[r])}</text>
      <rect x="${labelW - 24}" y="${y - 7}" width="20" height="5" class="hm-bar-track"/>
      <rect x="${labelW - 24}" y="${y - 7}" width="${barW}" height="5" class="hm-bar"/>`;
  }

  // Peak attention marker — brightest cell in each row gets a dot
  let peaks = "";
  for (let r = 0; r < T_out; r++) {
    const row = matrix[r];
    const peak = row.indexOf(Math.max(...row));
    const px = labelW + peak * cellW + cellW / 2;
    const py = headerH + r * cellH + cellH / 2;
    peaks += `<circle cx="${px}" cy="${py}" r="2.5" class="hm-peak"/>`;
  }

  const svg = `<svg xmlns="http://www.w3.org/2000/svg"
    width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}">
    ${srcLabels}
    ${cells}
    ${peaks}
    ${tgtLabels}
  </svg>`;

  // Entropy legend
  const avgConf = entropy
    ? Math.round((1 - entropy.reduce((a, b) => a + b, 0) / entropy.length) * 100)
    : null;

  body.innerHTML = `
    <p class="attn-explainer">
      Rows are output tokens and columns are source tokens. Darker cells got more of the model's attention.
      The ringed cell in each row is its peak. The bar beside each output token shows how concentrated
      its attention is (longer is more focused).
      ${avgConf !== null ? `Average concentration: <b>${avgConf}%</b>.` : ""}
    </p>
    <div class="attn-heatmap-wrap">
      ${svg}
    </div>
    <p class="attn-note">
      Cross-attention from the last decoder layer, averaged over 4 heads.
      Attention patterns are model diagnostics, not verified word alignments or probabilities of correctness.
    </p>`;
}

// ── Speech input: your local CTC model, from a WAV file or the microphone ───────
const localAudio = document.getElementById('local-audio');
const localTranscribe = document.getElementById('local-transcribe');
const localSpeechStatus = document.getElementById('local-speech-status');
const saveCorrection = document.getElementById('save-correction');
// The last transcribed recording, kept so a fixed transcript can be saved for training.
let _lastLocalAudio = null;
let _localSpeechReady = false;

// 16-bit PCM mono WAV, the format /api/transcribe takes.
function encodeWav(samples, rate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const text = (offset, value) => { for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i)); };
  text(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true); text(8, 'WAVE');
  text(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, 'data'); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const value = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, value < 0 ? value * 0x8000 : value * 0x7fff, true);
  }
  return buffer;
}

// Runs the local model on a WAV and puts the transcript in the text box. say() reports progress.
async function transcribeLocally(file, say) {
  const initialText = document.getElementById('main-input').value;
  const initialSource = _srcCode;
  say('Running your local CTC model…');
  const response = await fetch('/api/transcribe', {method: 'POST', headers: {'Content-Type': 'audio/wav'}, body: file});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Transcription failed');
  if (!result.transcript) { say('The local model produced no transcript; no text was replaced.'); return; }
  const shown = result.display || result.transcript;
  if (document.getElementById('main-input').value !== initialText || _srcCode !== initialSource) {
    say(`The text box changed while this recording was being transcribed, so your text was kept. Transcript of the recording: ${shown}`);
    return;
  }
  document.getElementById('main-input').value = shown;
  _speechSource = result.input_evidence || {method:'local_ctc', language:result.language};
  srcPicker.setLabel(result.language, (_allLangs.find(lang => lang.code === result.language) || {}).name || result.language);
  document.getElementById('results').classList.add('hidden');
  say(`Local CTC transcript (audio: ${result.duration_s.toFixed(2)} s) using the ${result.language} model${result.checkpoint_name ? ' · '+result.checkpoint_name : ''}. Accuracy is unverified: fix any mistakes in the box, then select Save transcript for training.`);
  _lastLocalAudio = {file, transcript: result.transcript, display: shown};
  saveCorrection?.classList.remove('hidden');
}

if (localTranscribe && localSpeechStatus && localAudio) {
  localAudio.addEventListener('change', () => {
    _lastLocalAudio = null;
    saveCorrection?.classList.add('hidden');
  });
  api('/api/speech').then(status => {
    localSpeechStatus.textContent = `${status.message}${status.checkpoint_name ? ' Checkpoint: '+status.checkpoint_name+'.' : ''} Model language: ${status.language || "unspecified"}. Format: ${status.format}`;
    localTranscribe.disabled = !status.available;
    _localSpeechReady = Boolean(status.available);
  }).catch(error => {
    localSpeechStatus.textContent = `Local speech status unavailable: ${error.message}`;
    localTranscribe.disabled = true;
  });
  localTranscribe.addEventListener('click', async () => {
    const file = localAudio.files[0];
    if (!file) { localSpeechStatus.textContent = 'Choose a 16 kHz PCM WAV first.'; return; }
    if (file.size > 2000000) { localSpeechStatus.textContent = 'WAV exceeds the 2 MB limit.'; return; }
    localTranscribe.disabled = true;
    try {
      await transcribeLocally(file, text => { localSpeechStatus.textContent = text; });
    } catch (error) {
      localSpeechStatus.textContent = `Local transcription unavailable: ${error.message}`;
    } finally { localTranscribe.disabled = false; }
  });
  saveCorrection?.addEventListener('click', async () => {
    if (!_lastLocalAudio) return;
    const corrected = document.getElementById('main-input').value.trim();
    if (!corrected) { localSpeechStatus.textContent = 'Type what was actually said in the box first.'; return; }
    const bytes = new Uint8Array(await _lastLocalAudio.file.arrayBuffer());
    let binary = '';
    for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    saveCorrection.disabled = true;
    try {
      const result = await api('/api/speech_correction', {
        audio_base64: btoa(binary),
        model_transcript: _lastLocalAudio.transcript,
        displayed: _lastLocalAudio.display,
        corrected,
      });
      const fixed = corrected !== _lastLocalAudio.display;
      const message = `${fixed ? 'Correction' : 'Transcript'} saved on this computer for the next training run (${result.total} saved so far).`;
      localSpeechStatus.textContent = message;
      const status = document.getElementById('mic-status');
      if (status) status.textContent = message;
      _lastLocalAudio = null;
      saveCorrection.classList.add('hidden');
    } catch (error) {
      localSpeechStatus.textContent = `Could not save: ${error.message}`;
    } finally { saveCorrection.disabled = false; }
  });
}

// The microphone records here in the browser and sends the audio only to the
// local server, which runs your own model. Browser noise suppression and gain
// control are off so the audio resembles what the model was trained on.
const micBtn    = document.getElementById("mic-btn");
const micStatus = document.getElementById("mic-status");
const MAX_RECORDING_S = 29;  // the server takes clips of at most 30 s
let _recorder = null;
let _micTimer = null;
let _transcribing = false;  // one recording at a time, so transcripts can't overwrite each other

async function toMono16k(blob) {
  const context = new AudioContext();
  let decoded;
  try { decoded = await context.decodeAudioData(await blob.arrayBuffer()); }
  finally { context.close?.(); }
  const offline = new OfflineAudioContext(1, Math.max(1, Math.ceil(decoded.duration * 16000)), 16000);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  return (await offline.startRendering()).getChannelData(0);
}

function showMic(text) { micStatus.textContent = text; micStatus.classList.remove("hidden"); }

if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
  micBtn.classList.add("is-unsupported");
  micBtn.title = "This browser cannot record audio here; use Transcribe a WAV under Audio input";
  micBtn.addEventListener("click", () => showMic("This browser cannot record audio. Use Transcribe a WAV under Audio input instead."));
} else {
  micBtn.addEventListener("click", async () => {
    if (_recorder) { _recorder.stop(); return; }
    if (_transcribing) { showMic("Still transcribing the last recording. Wait for its text, then record again."); return; }
    if (!_localSpeechReady) { showMic("Your local speech model is not available. See Audio input for details."); return; }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({audio: {channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false}});
    } catch (error) { showMic(`Microphone unavailable: ${error.message}`); return; }
    const chunks = [];
    const recorder = new MediaRecorder(stream);
    _recorder = recorder;
    recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
    recorder.onstop = async () => {
      clearTimeout(_micTimer);
      stream.getTracks().forEach(track => track.stop());
      _recorder = null;
      micBtn.classList.remove("recording");
      micStatus.classList.remove("is-recording");
      _transcribing = true;
      micBtn.disabled = true;
      try {
        const samples = await toMono16k(new Blob(chunks, {type: chunks[0]?.type || recorder.mimeType}));
        if (samples.length < 16000 * 0.3) throw new Error("the recording is too short");
        const wav = new Blob([encodeWav(samples, 16000)], {type: "audio/wav"});
        await transcribeLocally(wav, text => { showMic(text); if (localSpeechStatus) localSpeechStatus.textContent = text; });
      } catch (error) { showMic(`Could not transcribe: ${error.message}`); }
      finally { _transcribing = false; micBtn.disabled = false; }
    };
    recorder.start();
    micBtn.classList.add("recording");
    micStatus.classList.add("is-recording");
    showMic(`Recording with your local model (up to ${MAX_RECORDING_S} s). Select the microphone again to stop.`);
    _micTimer = setTimeout(() => { if (recorder.state === "recording") recorder.stop(); }, MAX_RECORDING_S * 1000);
  });
}

// ── Flashcard drawer ──────────────────────────────────────────────────────────
function openFlashcards() {
  document.getElementById("fc-drawer").classList.remove("hidden");
  document.getElementById("fc-overlay").classList.remove("hidden");
  refreshDeck().catch(error => {
    document.getElementById("deck-stats-inline").textContent = `(unavailable: ${error.message})`;
    document.getElementById("review-area").textContent = `Cannot load cards: ${error.message}`;
  });
}
function closeFlashcards() {
  document.getElementById("fc-drawer").classList.add("hidden");
  document.getElementById("fc-overlay").classList.add("hidden");
}

document.getElementById("open-flashcards").addEventListener("click", openFlashcards);
document.getElementById("close-flashcards").addEventListener("click", closeFlashcards);
document.getElementById("fc-overlay").addEventListener("click", closeFlashcards);

document.getElementById("add-btn").addEventListener("click", async () => {
  const front = document.getElementById("add-front").value.trim();
  const back  = document.getElementById("add-back").value.trim();
  const lang  = document.getElementById("add-lang").value;
  if (!front || !back) return;
  const button = document.getElementById("add-btn"); button.disabled = true;
  try {
    await api("/api/add_card", { front, back, lang });
    document.getElementById("add-front").value = "";
    document.getElementById("add-back").value  = "";
    button.textContent = "Add";
    await refreshDeck();
  } catch (error) { button.textContent = "Save failed. Retry"; button.title = error.message; }
  finally { button.disabled = false; }
});

function renderCardContext(card) {
  const context = card.analysis?.context;
  if (!context) return "";
  const findings = context.grammar_findings || [];
  const note = findings.length ? `${findings.length} heuristic rule finding(s) in this word's context` :
    context.grammar_status === "incomplete" ? "Source grammar checks incomplete" : "No linked rule findings; correctness is not established";
  const comparisons = (context.form_relationships || []).flatMap(link => link.contrasts.map(c => `${link.lemma}: ${c.feature} ${c.left} → ${c.right} (${link.status})`)).join("; ");
  const syntax = context.syntax;
  const arcs = (syntax?.arcs || []).map(arc => `${arc.head_surface || "ROOT"} → ${arc.surface}: ${arc.relation}`).join("; ");
  const sentences = (context.sentences || []).map(s => s.text).filter(Boolean).join(" · ");
  return `<div class="muted-sm">${escHtml(sentences || card.example || "")}<br>${escHtml(note)}${comparisons ? `<br>Related form annotations: ${escHtml(comparisons)}` : ""}${arcs ? `<br>Experimental syntax predictions: ${escHtml(arcs)}. Uncalibrated; grammatical links do not establish meaning.` : ""}</div>`;
}

async function refreshDeck(preserveReview = false) {
  const data = await api("/api/deck");
  const s    = data.stats;
  document.getElementById("deck-stats-inline").textContent = `${s.cards} cards, ${s.due} due`;

  const tbody = document.querySelector("#deck-table tbody");
  tbody.innerHTML = "";
  for (const c of data.cards) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${escHtml(c.front)}</td>
      <td>${escHtml(c.back)}${renderCardContext(c)}</td>
      <td class="dim">${escHtml(c.lang)}</td>
      <td>${c.is_due ? `<span class="due-pill">due</span>` : escHtml(c.srs.due_date)}</td>
      <td class="num">${c.srs.ease_factor}</td>
      <td class="num">${c.srs.interval}d</td>
      <td></td>`;
    const d = document.createElement("button");
    d.className = "btn-del btn-small"; d.textContent = "Delete";
    d.setAttribute("aria-label", `Delete card: ${c.front}`);
    d.addEventListener("click", async () => { await api("/api/delete_card", { card_id: c.id }); refreshDeck(); });
    tr.querySelector("td:last-child").appendChild(d);
    tbody.appendChild(tr);
  }

  if (!preserveReview) {
    _reviewQ   = data.cards.filter(c => c.is_due);
    _reviewIdx = 0;
  }
  renderReview();
  const chooser = document.getElementById("exercise-card");
  if (chooser) {
    const previous = chooser.value;
    chooser.innerHTML = "";
    for (const card of data.cards) {
      const option = document.createElement("option");
      option.value = card.id; option.textContent = `${card.front} (${card.lang})`;
      chooser.appendChild(option);
    }
    if (data.cards.some(card => card.id === previous)) chooser.value = previous;
    document.getElementById("exercise-start").disabled = !data.cards.length;
  }
}

function renderExercise(exercise) {
  const area = document.getElementById("exercise-area");
  const prompt = exercise.prompt || (exercise.scrambled || []).join(" ");
  area.innerHTML = `<p>${escHtml(prompt)}</p>${exercise.kind === "mcq"
    ? `<label for="practice-response">Your choice</label><select id="practice-response"><option value="">Choose…</option>${exercise.choices.map((choice,index)=>`<option value="${index}">${escHtml(choice)}</option>`).join("")}</select>`
    : `<label for="practice-response">Your response</label><input id="practice-response" autocomplete="off">`}
    <button class="btn-secondary" id="exercise-reveal" type="button">Show saved answer</button><p id="exercise-answer"></p>`;
  document.getElementById("exercise-reveal").addEventListener("click", () => {
    const answer = exercise.kind === "mcq" ? exercise.choices[exercise.answer_index] : exercise.answer;
    document.getElementById("exercise-answer").textContent = `Saved reference: ${answer}. Compare with your response; other valid expressions may exist.`;
  });
}

document.getElementById("exercise-start")?.addEventListener("click", async () => {
  const card_id = document.getElementById("exercise-card").value;
  if (!card_id) return;
  const button = document.getElementById("exercise-start"); button.disabled = true;
  try {
    renderExercise(await api("/api/exercise", {card_id,kind:document.getElementById("exercise-kind").value}));
  } catch (error) {
    document.getElementById("exercise-area").textContent = `Exercise unavailable: ${error.message}`;
  } finally { button.disabled = false; }
});

function renderReview() {
  const area = document.getElementById("review-area");
  if (!_reviewQ.length) {
    area.innerHTML = `<p class="muted-sm">Nothing is due. Add cards or come back later.</p>`;
    return;
  }
  if (_reviewIdx >= _reviewQ.length) {
    area.innerHTML = `<p class="muted-sm">Session done. ${_reviewQ.length} card${_reviewQ.length>1?"s":""} reviewed.</p>`;
    return;
  }
  const card = _reviewQ[_reviewIdx];
  area.innerHTML = `
    <div class="rc-wrap">
      <div class="rc-front">${escHtml(card.front)}</div>
      <button class="btn-secondary" id="reveal" type="button">Show answer</button>
    </div>`;
  document.getElementById("reveal").addEventListener("click", () => {
    area.innerHTML = `
      <div class="rc-wrap">
        <div class="rc-front">${escHtml(card.front)}</div>
        <div class="rc-back">${escHtml(card.back)}</div>
        ${renderCardContext(card)}
        <div class="rc-grade">
          <button data-btn="again" type="button">Again</button>
          <button data-btn="hard"  type="button">Hard</button>
          <button data-btn="good"  type="button">Good</button>
          <button data-btn="easy"  type="button">Easy</button>
        </div>
        <p class="rc-prog">${_reviewIdx + 1} / ${_reviewQ.length}</p>
      </div>`;
    area.querySelectorAll(".rc-grade button").forEach(b => {
      b.addEventListener("click", async () => {
        const buttons = area.querySelectorAll(".rc-grade button");
        buttons.forEach(button => { button.disabled = true; });
        try { await api("/api/review", { card_id: card.id, button: b.dataset.btn }); }
        catch (error) {
          buttons.forEach(button => { button.disabled = false; });
          b.textContent = "Review failed. Retry"; b.title = error.message; return;
        }
        _reviewIdx++; renderReview();
        refreshDeck(true).catch(error => {
          document.getElementById("deck-stats-inline").textContent = `(refresh unavailable: ${error.message})`;
        });
      });
    });
  });
}

refreshDeck().catch(error => {
  document.getElementById("deck-stats-inline").textContent = `(unavailable: ${error.message})`;
});
