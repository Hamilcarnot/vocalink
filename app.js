// ================================================================
// VOCALINK — app.js  (v2)
//
// Architecture overview:
//   • Audio recording via Web Audio API / MediaRecorder
//   • MFCC extraction: pure JS, no dependencies
//   • Matching: multidimensional DTW (all MFCC channels at once)
//   • Storage: IndexedDB (persists between sessions, works offline)
//   • TTS: Web Speech API (built into iOS Safari)
//
// Screens:
//   1. setup      — enter / edit the vocabulary (words + output phrases)
//   2. train      — record samples of each spoken prompt
//   3. recognize  — live recognition, confirmation, correction, TTS output
//   4. add-word   — on-the-fly single-word addition reachable from recognize
//
// Key improvements over v1:
//   • Vocabulary is unlimited (stored as a JSON array in IndexedDB meta,
//     no hard-coded cap).  The setup screen shows 20 rows by default and
//     grows dynamically.
//   • Training samples raised to 8 per word (better accuracy).
//   • "No" on a wrong match now offers a word picker so the utterance is
//     saved against the CORRECT word rather than discarded — every
//     recording becomes training data.
//   • "Add Word" button on the recognize screen opens a mini training flow
//     (type a word → type the output phrase → record 8 samples) without
//     leaving the app.
//   • Inline guidance text on every screen explains the input/output model
//     so it's clear that spoken prompt and spoken output are separate.
//   • Tooltip titles on every interactive element.
//   • DB version bumped to 2; migration preserves all v1 audio data.
//
// NOTE on negative-example training:
//   Collecting explicit "this is NOT word X" samples and using them to
//   raise per-word rejection thresholds is theoretically attractive but
//   requires many rejection examples before it helps and can hurt accuracy
//   with sparse data.  The more effective path for this dataset size is
//   simply more correctly-labelled positive examples, which the corrected-
//   assignment flow provides.
// ================================================================


// ── Constants ────────────────────────────────────────────────────

const SAMPLE_RATE    = 16000;
const N_MFCC         = 13;
const FRAME_SIZE     = 512;
const HOP_SIZE       = 160;
const RECORD_MS      = 10000;   // 10 s max recording window
const COUNTDOWN_SEC  = 3;
const TRAIN_SAMPLES  = 8;       // raised from 5 — meaningfully improves DTW accuracy
const SILENCE_THRESH = 0.015;
const DB_NAME        = "vocalink";
const DB_VERSION     = 2;       // bumped; onupgradeneeded handles migration


// ── Global state ─────────────────────────────────────────────────

let words         = [];   // [{ prompt: "bathroom", output: "Hello, I would like to use…" }, …]
let db            = null;
let references    = {};   // { wordIndex: [mfcc_matrix, …] }
let audioCtx      = null;
let mediaStream   = null;
let analyserNode  = null;
let meterRAF      = null;
let activeRecorder = null;


// ── IndexedDB ────────────────────────────────────────────────────
// audio store  key: `${wordIndex}-${sampleIndex}`  value: Float32Array
// meta  store  key: "words"                        value: JSON string

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = (e) => {
      const d = e.target.result;
      if (!d.objectStoreNames.contains("audio")) d.createObjectStore("audio");
      if (!d.objectStoreNames.contains("meta"))  d.createObjectStore("meta");
      // v1 → v2 migration: words were stored as a plain string array.
      // We leave audio keys unchanged; loadWords() handles the shape upgrade.
    };
    req.onsuccess = (e) => resolve(e.target.result);
    req.onerror   = (e) => reject(e.target.error);
  });
}

function dbPut(store, key, value) {
  return new Promise((resolve, reject) => {
    const tx  = db.transaction(store, "readwrite");
    const req = tx.objectStore(store).put(value, key);
    req.onsuccess = () => resolve();
    req.onerror   = (e) => reject(e.target.error);
  });
}

function dbGet(store, key) {
  return new Promise((resolve, reject) => {
    const tx  = db.transaction(store, "readonly");
    const req = tx.objectStore(store).get(key);
    req.onsuccess = (e) => resolve(e.target.result);
    req.onerror   = (e) => reject(e.target.error);
  });
}

function dbGetAllKeys(store) {
  return new Promise((resolve, reject) => {
    const tx  = db.transaction(store, "readonly");
    const req = tx.objectStore(store).getAllKeys();
    req.onsuccess = (e) => resolve(e.target.result);
    req.onerror   = (e) => reject(e.target.error);
  });
}

function dbDelete(store, key) {
  return new Promise((resolve, reject) => {
    const tx  = db.transaction(store, "readwrite");
    const req = tx.objectStore(store).delete(key);
    req.onsuccess = () => resolve();
    req.onerror   = (e) => reject(e.target.error);
  });
}

async function saveWords(list) {
  words = list;
  await dbPut("meta", "words", JSON.stringify(list));
}

async function loadWords() {
  const raw = await dbGet("meta", "words");
  if (!raw) { words = []; return; }
  const parsed = JSON.parse(raw);
  // v1 format was a plain string array — upgrade in place
  if (parsed.length > 0 && typeof parsed[0] === "string") {
    words = parsed.map(p => ({ prompt: p, output: p }));
    await saveWords(words);   // persist upgraded format
  } else {
    words = parsed;
  }
}

async function saveAudio(wordIndex, sampleIndex, float32) {
  await dbPut("audio", `${wordIndex}-${sampleIndex}`, float32);
}

async function loadAllReferences() {
  const keys   = await dbGetAllKeys("audio");
  const result = {};
  for (const key of keys) {
    const [wi] = key.split("-").map(Number);
    const audio = await dbGet("audio", key);
    const mfcc  = extractMFCC(trimSilence(audio));
    if (!result[wi]) result[wi] = [];
    result[wi].push(mfcc);
  }
  return result;
}

async function countSamplesFor(wordIndex) {
  const keys = await dbGetAllKeys("audio");
  return keys.filter(k => k.startsWith(`${wordIndex}-`)).length;
}

async function deleteAllAudioFor(wordIndex) {
  const keys = await dbGetAllKeys("audio");
  for (const key of keys.filter(k => k.startsWith(`${wordIndex}-`))) {
    await dbDelete("audio", key);
  }
}


// ── Audio recording ───────────────────────────────────────────────

async function ensureMic() {
  if (mediaStream) return;
  mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
}

function stopRecording() {
  if (activeRecorder && activeRecorder.state === "recording") activeRecorder.stop();
}

function runCountdown(statusFn) {
  return new Promise((resolve) => {
    let remaining = COUNTDOWN_SEC;
    statusFn(`Get ready… ${remaining}`, "var(--amber)");
    const iv = setInterval(() => {
      remaining--;
      if (remaining > 0) {
        statusFn(`Get ready… ${remaining}`, "var(--amber)");
      } else {
        clearInterval(iv);
        resolve();
      }
    }, 1000);
  });
}

function recordAudio(durationMs) {
  return new Promise(async (resolve, reject) => {
    await ensureMic();
    const chunks = [];
    const rec    = new MediaRecorder(mediaStream);
    activeRecorder = rec;

    const autoStop = setTimeout(() => { if (rec.state === "recording") rec.stop(); }, durationMs);

    rec.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
    rec.onstop = async () => {
      clearTimeout(autoStop);
      activeRecorder = null;
      try {
        const blob    = new Blob(chunks, { type: rec.mimeType });
        const buf     = await blob.arrayBuffer();
        const tmpCtx  = new OfflineAudioContext(1, 1, 44100);
        const decoded = await tmpCtx.decodeAudioData(buf);
        resolve(resampleTo16k(decoded));
      } catch (err) { reject(err); }
    };
    rec.start();
  });
}

function resampleTo16k(audioBuffer) {
  const src     = audioBuffer.getChannelData(0);
  const srcRate = audioBuffer.sampleRate;
  if (srcRate === SAMPLE_RATE) return src;
  const ratio  = srcRate / SAMPLE_RATE;
  const outLen = Math.floor(src.length / ratio);
  const out    = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const j  = i * ratio;
    const lo = Math.floor(j), hi = Math.min(lo + 1, src.length - 1);
    out[i]   = src[lo] + (src[hi] - src[lo]) * (j - lo);
  }
  return out;
}


// ── Live level meter ──────────────────────────────────────────────

function setMeterBars(pct) {
  const w = pct + "%";
  ["meter-bar", "train-meter-bar", "addword-meter-bar"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.style.width = w;
  });
}

function startMeter() {
  if (!audioCtx) audioCtx = new AudioContext();
  if (!mediaStream) return;
  const source = audioCtx.createMediaStreamSource(mediaStream);
  analyserNode = audioCtx.createAnalyser();
  analyserNode.fftSize = 256;
  source.connect(analyserNode);
  const buf = new Uint8Array(analyserNode.frequencyBinCount);
  function tick() {
    analyserNode.getByteTimeDomainData(buf);
    let sum = 0;
    for (let i = 0; i < buf.length; i++) { const v = (buf[i] - 128) / 128; sum += v * v; }
    setMeterBars(Math.min(Math.sqrt(sum / buf.length) * 400, 100));
    meterRAF = requestAnimationFrame(tick);
  }
  tick();
}

function stopMeter() {
  if (meterRAF) cancelAnimationFrame(meterRAF);
  setMeterBars(0);
}


// ── DSP: silence trimming ─────────────────────────────────────────

function trimSilence(samples) {
  const frameLen = 512;
  let start = 0, end = samples.length;
  for (let i = 0; i < samples.length - frameLen; i += frameLen) {
    if (calcRMS(samples, i, frameLen) > SILENCE_THRESH) { start = Math.max(0, i - frameLen); break; }
  }
  for (let i = samples.length - frameLen; i > start; i -= frameLen) {
    if (calcRMS(samples, i, frameLen) > SILENCE_THRESH) { end = Math.min(samples.length, i + frameLen * 2); break; }
  }
  return samples.slice(start, end);
}

function calcRMS(samples, offset, len) {
  let sum = 0;
  for (let i = 0; i < len && offset + i < samples.length; i++) sum += samples[offset + i] ** 2;
  return Math.sqrt(sum / len);
}


// ── DSP: MFCC extraction ──────────────────────────────────────────

const N_FILTERS  = 26;
const MEL_LOW    = 0;
const MEL_HIGH   = 8000;
const MEL_FILTERS = buildMelFilters();

function hz2mel(hz) { return 2595 * Math.log10(1 + hz / 700); }
function mel2hz(m)  { return 700 * (10 ** (m / 2595) - 1); }

function buildMelFilters() {
  const melLow  = hz2mel(MEL_LOW), melHigh = hz2mel(MEL_HIGH);
  const points  = N_FILTERS + 2;
  const melPts  = Array.from({ length: points }, (_, i) => melLow + (melHigh - melLow) * i / (points - 1));
  const binPts  = melPts.map(m => Math.floor((FRAME_SIZE + 1) * mel2hz(m) / SAMPLE_RATE));
  const filters = [];
  for (let m = 1; m <= N_FILTERS; m++) {
    const filt = new Float32Array(FRAME_SIZE / 2 + 1);
    for (let k = binPts[m - 1]; k < binPts[m]; k++)
      filt[k] = (k - binPts[m - 1]) / (binPts[m] - binPts[m - 1]);
    for (let k = binPts[m]; k <= binPts[m + 1]; k++)
      filt[k] = (binPts[m + 1] - k) / (binPts[m + 1] - binPts[m]);
    filters.push(filt);
  }
  return filters;
}

function fft(re, im) {
  const n = re.length;
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wRe = Math.cos(ang), wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curRe = 1, curIm = 0;
      for (let k = 0; k < len / 2; k++) {
        const uRe = re[i + k], uIm = im[i + k];
        const vRe = re[i + k + len / 2] * curRe - im[i + k + len / 2] * curIm;
        const vIm = re[i + k + len / 2] * curIm + im[i + k + len / 2] * curRe;
        re[i + k] = uRe + vRe; im[i + k] = uIm + vIm;
        re[i + k + len / 2] = uRe - vRe; im[i + k + len / 2] = uIm - vIm;
        const tmpRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe; curRe = tmpRe;
      }
    }
  }
}

function dct(x, numCoeffs) {
  const n = x.length, out = new Float32Array(numCoeffs);
  for (let k = 0; k < numCoeffs; k++) {
    let sum = 0;
    for (let n_ = 0; n_ < n; n_++) sum += x[n_] * Math.cos(Math.PI * k * (n_ + 0.5) / n);
    out[k] = sum;
  }
  return out;
}

const HAMMING_WIN = Float32Array.from(
  { length: FRAME_SIZE }, (_, i) => 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (FRAME_SIZE - 1))
);

function extractMFCC(samples) {
  const pre = new Float32Array(samples.length);
  pre[0] = samples[0];
  for (let i = 1; i < samples.length; i++) pre[i] = samples[i] - 0.97 * samples[i - 1];

  const frames = [];
  for (let start = 0; start + FRAME_SIZE <= pre.length; start += HOP_SIZE) {
    const re = new Float32Array(FRAME_SIZE), im = new Float32Array(FRAME_SIZE);
    for (let i = 0; i < FRAME_SIZE; i++) re[i] = pre[start + i] * HAMMING_WIN[i];
    fft(re, im);
    const nBins = FRAME_SIZE / 2 + 1;
    const power = new Float32Array(nBins);
    for (let i = 0; i < nBins; i++) power[i] = (re[i] ** 2 + im[i] ** 2) / FRAME_SIZE;
    const melEnergies = MEL_FILTERS.map(filt => {
      let e = 0;
      for (let k = 0; k < nBins; k++) e += filt[k] * power[k];
      return Math.log(Math.max(e, 1e-10));
    });
    frames.push(dct(melEnergies, N_MFCC));
  }
  return frames;
}


// ── DTW matching ──────────────────────────────────────────────────

function euclidean(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += (a[i] - b[i]) ** 2;
  return Math.sqrt(sum);
}

function dtw(seq1, seq2) {
  const n = seq1.length, m = seq2.length;
  const cost = new Float32Array((n + 1) * (m + 1)).fill(Infinity);
  cost[0] = 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      const d    = euclidean(seq1[i - 1], seq2[j - 1]);
      const prev = Math.min(
        cost[(i - 1) * (m + 1) + j],
        cost[i       * (m + 1) + (j - 1)],
        cost[(i - 1) * (m + 1) + (j - 1)]
      );
      cost[i * (m + 1) + j] = d + prev;
    }
  }
  return cost[n * (m + 1) + m] / (n + m);
}

function bestMatch(queryMFCC, refs) {
  let best = { index: -1, distance: Infinity };
  let secondBest = Infinity;
  for (const [wi, refList] of Object.entries(refs)) {
    const idx = Number(wi);
    let total = 0;
    for (const ref of refList) total += dtw(queryMFCC, ref);
    const avg = total / refList.length;
    if (avg < best.distance) { secondBest = best.distance; best = { index: idx, distance: avg }; }
    else if (avg < secondBest) { secondBest = avg; }
  }
  const margin     = secondBest === Infinity ? 1 : (secondBest - best.distance) / secondBest;
  const confidence = Math.min(Math.round(margin * 200), 100);
  return { ...best, confidence };
}


// ── Text-to-speech ────────────────────────────────────────────────

let _speechUnlocked = false;

function unlockSpeech() {
  if (_speechUnlocked) return;
  _speechUnlocked = true;
  const s = new SpeechSynthesisUtterance(" ");
  s.volume = 0; s.rate = 1;
  speechSynthesis.speak(s);
}

function speak(text) {
  speechSynthesis.cancel();
  setTimeout(() => {
    const utt = new SpeechSynthesisUtterance(text);
    utt.rate = 0.7; utt.volume = 1.0;
    const voices = speechSynthesis.getVoices();
    const local  = voices.find(v => v.localService && v.lang.startsWith("en"));
    if (local) utt.voice = local;
    speechSynthesis.speak(utt);
  }, 100);
}


// ── Type & Speak (free keyboard entry) ────────────────────────────

const TYPE_MAX = 1000;

function typeSpeak() {
  const box  = document.getElementById("type-input");
  const text = (box.value || "").trim();
  if (!text) return;
  unlockSpeech();
  speak(text.slice(0, TYPE_MAX));
}

function typeClear() {
  const box = document.getElementById("type-input");
  box.value = "";
  updateTypeCount();
  box.focus();
}

function updateTypeCount() {
  const box = document.getElementById("type-input");
  const lbl = document.getElementById("type-count");
  if (box && lbl) lbl.textContent = box.value.length + " / " + TYPE_MAX;
}


// ── Progress bar ──────────────────────────────────────────────────

let _progressRAF = null, _progressStart = null;

function startProgressBar(barId, durationMs) {
  const el = document.getElementById(barId);
  if (!el) return;
  el.style.width = "0%";
  _progressStart = performance.now();
  function tick(now) {
    const pct = Math.min((now - _progressStart) / durationMs * 100, 100);
    el.style.width = pct + "%";
    if (pct < 100) _progressRAF = requestAnimationFrame(tick);
  }
  _progressRAF = requestAnimationFrame(tick);
}

function stopProgressBar(barId) {
  if (_progressRAF) cancelAnimationFrame(_progressRAF);
  _progressRAF = null;
  const el = document.getElementById(barId);
  if (el) el.style.width = "0%";
}


// ── UI helpers ────────────────────────────────────────────────────

function showScreen(id) {
  document.querySelectorAll(".screen").forEach(s => s.classList.remove("active"));
  document.getElementById(id).classList.add("active");
}

function setStatus(text, color) {
  const el = document.getElementById("status-text");
  if (!el) return;
  el.textContent = text;
  el.style.color = color || "var(--text-dim)";
}

function setTrainStatus(text, color) {
  const el = document.getElementById("train-status");
  if (!el) return;
  el.textContent = text;
  el.style.color = color || "var(--text-dim)";
}

function setAddWordStatus(text, color) {
  const el = document.getElementById("addword-status");
  if (!el) return;
  el.textContent = text;
  el.style.color = color || "var(--text-dim)";
}


// ── Setup screen ──────────────────────────────────────────────────
// Vocabulary is unlimited: we show all existing entries plus one blank row.
// Users can grow it as large as they want — IndexedDB is the only limit.

function buildSetupInputs() {
  const grid = document.getElementById("word-input-grid");
  grid.innerHTML = "";

  const count = Math.max(words.length + 1, 20);   // always show at least 20 rows
  for (let i = 0; i < count; i++) {
    grid.appendChild(makeSetupRow(i));
  }

  // "Add another row" button at the bottom
  const addBtn = document.createElement("button");
  addBtn.className = "btn-small inactive-tab";
  addBtn.style.marginTop = "8px";
  addBtn.textContent = "+ Add another row";
  addBtn.title = "Add one more word slot to the list below";
  addBtn.onclick = () => {
    const idx = grid.querySelectorAll(".word-row").length;
    grid.insertBefore(makeSetupRow(idx), addBtn);
  };
  grid.appendChild(addBtn);
}

function makeSetupRow(i) {
  const row = document.createElement("div");
  row.className = "word-row";

  const num = document.createElement("span");
  num.className = "num-label";
  num.textContent = i + 1;

  const promptInp = document.createElement("input");
  promptInp.type = "text";
  promptInp.id   = `prompt-input-${i}`;
  promptInp.placeholder = "Spoken prompt";
  promptInp.title = "The word or phrase you will speak aloud to trigger output";
  promptInp.autocapitalize = "none";
  promptInp.autocorrect    = "off";
  promptInp.spellcheck     = false;
  if (words[i]) promptInp.value = words[i].prompt;

  const arrow = document.createElement("span");
  arrow.className = "arrow-label";
  arrow.textContent = "→";
  arrow.title = "The app speaks this phrase when it recognises the prompt on the left";

  const outputInp = document.createElement("input");
  outputInp.type = "text";
  outputInp.id   = `output-input-${i}`;
  outputInp.placeholder = "What the app will say";
  outputInp.title = "The full phrase the app will speak aloud when it matches this prompt";
  outputInp.autocorrect = "off";
  outputInp.spellcheck  = false;
  if (words[i]) outputInp.value = words[i].output;

  row.appendChild(num);
  row.appendChild(promptInp);
  row.appendChild(arrow);
  row.appendChild(outputInp);
  return row;
}

async function saveSetup() {
  const rows = document.getElementById("word-input-grid").querySelectorAll(".word-row");
  const list = [];
  rows.forEach((_, i) => {
    const p = (document.getElementById(`prompt-input-${i}`)?.value || "").trim();
    const o = (document.getElementById(`output-input-${i}`)?.value || "").trim();
    if (p) list.push({ prompt: p, output: o || p });
  });
  if (list.length < 1) { alert("Please enter at least one word."); return; }
  await saveWords(list);
  document.getElementById("main-tabs").style.display = "flex";
  buildTrainingScreen();
  showScreen("train-screen");
}


// ── Training screen ───────────────────────────────────────────────

let currentTrainWord   = 0;
let currentTrainSample = 0;

function buildTrainingScreen() {
  const grid = document.getElementById("train-word-grid");
  grid.innerHTML = "";
  words.forEach((w, i) => {
    const tile = document.createElement("div");
    tile.className = "word-tile";
    tile.id = `train-tile-${i}`;
    tile.title = `Tap to record samples for "${w.prompt}" → will speak: "${w.output}"`;

    const label = document.createElement("span");
    label.className = "tile-prompt";
    label.textContent = w.prompt;

    const output = document.createElement("span");
    output.className = "tile-output";
    output.textContent = w.output !== w.prompt ? `→ ${w.output}` : "";

    const badge = document.createElement("span");
    badge.className = "badge";
    badge.id = `train-badge-${i}`;
    badge.textContent = `0 / ${TRAIN_SAMPLES}`;

    tile.appendChild(label);
    if (w.output !== w.prompt) tile.appendChild(output);
    tile.appendChild(badge);
    tile.onclick = () => startTrainingWord(i);
    grid.appendChild(tile);
  });
  updateTrainTiles();
}

async function updateTrainTiles() {
  for (let i = 0; i < words.length; i++) {
    const count = await countSamplesFor(i);
    const badge = document.getElementById(`train-badge-${i}`);
    const tile  = document.getElementById(`train-tile-${i}`);
    if (badge) badge.textContent = `${count} / ${TRAIN_SAMPLES}`;
    if (tile) tile.classList.toggle("trained", count >= TRAIN_SAMPLES);
  }
}

async function startTrainingWord(wordIndex) {
  currentTrainWord   = wordIndex;
  const existing     = await countSamplesFor(wordIndex);
  currentTrainSample = existing;

  if (currentTrainSample >= TRAIN_SAMPLES) {
    if (!confirm(`"${words[wordIndex].prompt}" already has ${TRAIN_SAMPLES} samples. Re-train from scratch?`)) return;
    await deleteAllAudioFor(wordIndex);
    currentTrainSample = 0;
  }

  const w = words[wordIndex];
  document.getElementById("train-word-label").textContent   = `"${w.prompt}"`;
  document.getElementById("train-output-label").textContent = `Will speak: "${w.output}"`;
  document.getElementById("train-panel").style.display = "block";
  updateDots();
  setTrainStatus("Press Record, then say the prompt word or phrase.");
  setTrainRecordingState("idle");
}

function updateDots() {
  const dotsEl = document.getElementById("train-dots");
  dotsEl.innerHTML = "";
  for (let i = 0; i < TRAIN_SAMPLES; i++) {
    const dot = document.createElement("div");
    dot.className = "dot"
      + (i < currentTrainSample ? " filled" : "")
      + (i === currentTrainSample ? " current" : "");
    dotsEl.appendChild(dot);
  }
}

function setTrainRecordingState(mode) {
  const btnRec  = document.getElementById("btn-train-record");
  const btnStop = document.getElementById("btn-train-stop");
  if (mode === "idle") {
    btnRec.disabled = false; btnRec.style.display = "flex";
    btnStop.disabled = true; btnStop.style.display = "none";
  } else if (mode === "countdown") {
    btnRec.disabled = true; btnRec.style.display = "flex";
    btnStop.style.display = "none";
  } else {
    btnRec.disabled = true; btnRec.style.display = "none";
    btnStop.disabled = false; btnStop.style.display = "flex";
  }
}

async function trainRecord() {
  unlockSpeech();
  setTrainRecordingState("countdown");
  await ensureMic();
  await runCountdown(setTrainStatus);

  setTrainRecordingState("recording");
  setTrainStatus("Recording… say the prompt now", "var(--red)");
  startMeter();
  startProgressBar("train-progress-bar", RECORD_MS);

  let audio;
  try { audio = await recordAudio(RECORD_MS); }
  catch (e) {
    setTrainStatus("Microphone error — check permissions.", "var(--red)");
    stopMeter(); stopProgressBar("train-progress-bar"); setTrainRecordingState("idle");
    return;
  }
  stopMeter(); stopProgressBar("train-progress-bar"); setTrainRecordingState("idle");

  const trimmed = trimSilence(audio);
  if (trimmed.length < 800) { setTrainStatus("Too quiet — try again.", "var(--amber)"); return; }

  await saveAudio(currentTrainWord, currentTrainSample, trimmed);
  currentTrainSample++;
  updateDots();

  if (currentTrainSample >= TRAIN_SAMPLES) {
    setTrainStatus(`Done! All ${TRAIN_SAMPLES} samples saved.`, "var(--green)");
    document.getElementById("train-panel").style.display = "none";
    await updateTrainTiles();
    references = await loadAllReferences();
  } else {
    setTrainStatus(
      `Sample ${currentTrainSample} of ${TRAIN_SAMPLES} saved. Press Record for the next.`,
      "var(--green)"
    );
  }
}


// ── Recognition screen ────────────────────────────────────────────

let pendingMatch = null;
let _lastAudio   = null;

function setSpeakRecordingState(mode) {
  const btn     = document.getElementById("btn-speak");
  const btnStop = document.getElementById("btn-speak-stop");
  if (mode === "idle") {
    btn.classList.remove("recording"); btn.disabled = false; btn.style.display = "flex";
    btnStop.disabled = true; btnStop.style.display = "none";
  } else if (mode === "countdown") {
    btn.classList.remove("recording"); btn.disabled = true; btn.style.display = "flex";
    btnStop.style.display = "none";
  } else {
    btn.classList.add("recording"); btn.disabled = true; btn.style.display = "none";
    btnStop.disabled = false; btnStop.style.display = "flex";
  }
}

window.startRecognition = async function () {
  unlockSpeech();
  if (Object.keys(references).length === 0) {
    setStatus("No words trained yet — go to Training first.", "var(--amber)");
    return;
  }

  setSpeakRecordingState("countdown");
  document.getElementById("confirm-row").style.display   = "none";
  document.getElementById("correct-row").style.display   = "none";
  document.getElementById("result-word").textContent     = "…";
  document.getElementById("result-confidence").textContent = "";
  await ensureMic();
  await runCountdown(setStatus);

  setSpeakRecordingState("recording");
  setStatus("Recording… say a prompt now", "var(--red)");
  startMeter();
  startProgressBar("speak-progress-bar", RECORD_MS);

  let audio;
  try { audio = await recordAudio(RECORD_MS); }
  catch (e) {
    setStatus("Microphone error.", "var(--red)");
    setSpeakRecordingState("idle"); stopMeter(); stopProgressBar("speak-progress-bar");
    return;
  }
  stopMeter(); stopProgressBar("speak-progress-bar"); setSpeakRecordingState("idle");

  const trimmed = trimSilence(audio);
  _lastAudio    = trimmed;

  if (trimmed.length < 800) {
    setStatus("Too quiet — try again.", "var(--amber)");
    document.getElementById("result-word").textContent = "—";
    return;
  }

  const result = bestMatch(extractMFCC(trimmed), references);
  if (result.index === -1) { setStatus("No match found.", "var(--amber)"); return; }

  const w = words[result.index];
  document.getElementById("result-word").textContent       = w.output;
  document.getElementById("result-confidence").textContent = `Confidence: ${result.confidence}%`;
  setStatus("Is this correct?");
  pendingMatch = result;
  document.getElementById("confirm-row").style.display = "grid";
};

async function confirmYes() {
  if (!pendingMatch) return;
  document.getElementById("confirm-row").style.display = "none";
  document.getElementById("correct-row").style.display = "none";

  const count = await countSamplesFor(pendingMatch.index);
  if (_lastAudio) await saveAudio(pendingMatch.index, count, _lastAudio);
  references = await loadAllReferences();

  const w = words[pendingMatch.index];
  speak(w.output);
  setStatus(`Speaking: "${w.output}"`, "var(--green)");
  document.getElementById("result-word").textContent = w.output;
  pendingMatch = null;
}

// "No" — show word picker so the utterance can be assigned to the right word
function confirmNo() {
  document.getElementById("confirm-row").style.display = "none";
  buildCorrectPicker();
  document.getElementById("correct-row").style.display = "block";
  setStatus("Which word was it? Tap to reassign.", "var(--amber)");
}

function buildCorrectPicker() {
  const container = document.getElementById("correct-picker");
  container.innerHTML = "";

  words.forEach((w, i) => {
    const btn = document.createElement("button");
    btn.className = "word-chip";
    btn.textContent = w.prompt;
    btn.title = `Assign this recording to "${w.prompt}" → speaks: "${w.output}"`;
    btn.onclick = () => assignCorrection(i);
    container.appendChild(btn);
  });

  // "None / discard" option
  const discardBtn = document.createElement("button");
  discardBtn.className = "word-chip chip-discard";
  discardBtn.textContent = "Discard";
  discardBtn.title = "Discard this recording without saving it";
  discardBtn.onclick = () => {
    document.getElementById("correct-row").style.display = "none";
    document.getElementById("result-word").textContent   = "";
    document.getElementById("result-confidence").textContent = "";
    setStatus("Recording discarded. Try again.", "var(--text-dim)");
    pendingMatch = null;
  };
  container.appendChild(discardBtn);
}

async function assignCorrection(correctIndex) {
  document.getElementById("correct-row").style.display   = "none";
  document.getElementById("result-word").textContent     = "";
  document.getElementById("result-confidence").textContent = "";

  if (_lastAudio) {
    const count = await countSamplesFor(correctIndex);
    await saveAudio(correctIndex, count, _lastAudio);
    references = await loadAllReferences();
    const w = words[correctIndex];
    setStatus(`Saved as "${w.prompt}". ${TRAIN_SAMPLES - Math.min(count + 1, TRAIN_SAMPLES)} more samples help accuracy.`, "var(--green)");
  }
  pendingMatch = null;
}


// ── Add-Word screen (on-the-fly) ──────────────────────────────────
// Reachable from the "Add Word" button on the recognize screen.
// Saves a new word to the vocabulary, then goes straight to recording
// its training samples before returning to recognize.

let addWordIndex   = -1;
let addWordSample  = 0;

function showAddWordScreen() {
  document.getElementById("addword-prompt-input").value = "";
  document.getElementById("addword-output-input").value = "";
  document.getElementById("addword-record-section").style.display = "none";
  document.getElementById("addword-dots").innerHTML = "";
  setAddWordStatus("Enter the spoken prompt and the phrase to speak aloud.");
  showScreen("addword-screen");
}

async function addWordCommit() {
  const prompt = document.getElementById("addword-prompt-input").value.trim();
  const output = document.getElementById("addword-output-input").value.trim();
  if (!prompt) { alert("Please enter a spoken prompt."); return; }

  const newWord = { prompt, output: output || prompt };
  addWordIndex  = words.length;
  addWordSample = 0;

  const newList = [...words, newWord];
  await saveWords(newList);

  document.getElementById("addword-word-label").textContent   = `"${newWord.prompt}"`;
  document.getElementById("addword-output-label").textContent = `Will speak: "${newWord.output}"`;
  document.getElementById("addword-record-section").style.display = "block";
  document.getElementById("addword-prompt-input").disabled = true;
  document.getElementById("addword-output-input").disabled = true;
  document.getElementById("btn-addword-commit").style.display = "none";
  updateAddWordDots();
  setAddWordStatus(`Press Record and say "${newWord.prompt}".`);
  setAddWordRecordingState("idle");
}

function updateAddWordDots() {
  const el = document.getElementById("addword-dots");
  el.innerHTML = "";
  for (let i = 0; i < TRAIN_SAMPLES; i++) {
    const dot = document.createElement("div");
    dot.className = "dot"
      + (i < addWordSample ? " filled" : "")
      + (i === addWordSample ? " current" : "");
    el.appendChild(dot);
  }
}

function setAddWordRecordingState(mode) {
  const btnRec  = document.getElementById("btn-addword-record");
  const btnStop = document.getElementById("btn-addword-stop");
  if (mode === "idle") {
    btnRec.disabled = false; btnRec.style.display = "flex";
    btnStop.disabled = true; btnStop.style.display = "none";
  } else if (mode === "countdown") {
    btnRec.disabled = true; btnRec.style.display = "flex";
    btnStop.style.display = "none";
  } else {
    btnRec.disabled = true; btnRec.style.display = "none";
    btnStop.disabled = false; btnStop.style.display = "flex";
  }
}

async function addWordRecord() {
  unlockSpeech();
  setAddWordRecordingState("countdown");
  await ensureMic();
  await runCountdown(setAddWordStatus);

  setAddWordRecordingState("recording");
  setAddWordStatus("Recording… say the prompt now", "var(--red)");
  startMeter();
  startProgressBar("addword-progress-bar", RECORD_MS);

  let audio;
  try { audio = await recordAudio(RECORD_MS); }
  catch (e) {
    setAddWordStatus("Microphone error.", "var(--red)");
    stopMeter(); stopProgressBar("addword-progress-bar"); setAddWordRecordingState("idle");
    return;
  }
  stopMeter(); stopProgressBar("addword-progress-bar"); setAddWordRecordingState("idle");

  const trimmed = trimSilence(audio);
  if (trimmed.length < 800) { setAddWordStatus("Too quiet — try again.", "var(--amber)"); return; }

  await saveAudio(addWordIndex, addWordSample, trimmed);
  addWordSample++;
  updateAddWordDots();

  if (addWordSample >= TRAIN_SAMPLES) {
    references = await loadAllReferences();
    buildTrainingScreen();   // keep training screen in sync
    setAddWordStatus(`Done! "${words[addWordIndex].prompt}" is ready.`, "var(--green)");
    setTimeout(() => {
      document.getElementById("main-tabs").style.display = "flex";
      showScreen("recognize-screen");
      switchTab("recognize");
    }, 1200);
  } else {
    setAddWordStatus(
      `Sample ${addWordSample} of ${TRAIN_SAMPLES} saved. Keep going.`,
      "var(--green)"
    );
  }
}


// ── Nav tab switching ─────────────────────────────────────────────

function switchTab(tab) {
  document.getElementById("tab-train").className =
    "btn-small " + (tab === "train" ? "active-tab" : "inactive-tab");
  document.getElementById("tab-recognize").className =
    "btn-small " + (tab === "recognize" ? "active-tab" : "inactive-tab");
  const tabMenu = document.getElementById("tab-menu");
  if (tabMenu) tabMenu.className = "btn-small " + (tab === "menu" ? "active-tab" : "inactive-tab");
  const tabType = document.getElementById("tab-type");
  if (tabType) tabType.className = "btn-small " + (tab === "type" ? "active-tab" : "inactive-tab");

  const screenId = tab === "train" ? "train-screen"
                 : tab === "menu"  ? "menu-screen"
                 : tab === "type"  ? "type-screen"
                 : "recognize-screen";
  showScreen(screenId);
  if (tab === "type") {
    const box = document.getElementById("type-input");
    if (box) box.focus();
  }
}


// ── Init ──────────────────────────────────────────────────────────

async function init() {
  db = await openDB();
  await loadWords();

  if (words.length === 0) {
    showScreen("setup-screen");
    buildSetupInputs();
  } else {
    buildSetupInputs();
    buildTrainingScreen();
    references = await loadAllReferences();
    document.getElementById("main-tabs").style.display = "flex";
    showScreen("recognize-screen");
    switchTab("recognize");
  }

  if (speechSynthesis.onvoiceschanged !== undefined)
    speechSynthesis.onvoiceschanged = () => speechSynthesis.getVoices();

  const typeBox = document.getElementById("type-input");
  if (typeBox) typeBox.addEventListener("input", updateTypeCount);

  if ("serviceWorker" in navigator)
    navigator.serviceWorker.register("./sw.js").catch(() => {});
}

document.addEventListener("DOMContentLoaded", init);
