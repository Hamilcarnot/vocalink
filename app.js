// ================================================================
// VOCALINK — app.js
//
// Architecture overview:
//   • Audio recording via Web Audio API / MediaRecorder
//   • MFCC extraction: pure JS, no dependencies
//   • Matching: multidimensional DTW (all MFCC channels at once)
//   • Storage: IndexedDB (persists between sessions, works offline)
//   • TTS: Web Speech API (built into iOS Safari)
//
// The three screens:
//   1. setup    — enter words for the vocabulary
//   2. training — record 5 samples of each word
//   3. recognize — live recognition, confirmation, TTS output
// ================================================================


// ── Constants ────────────────────────────────────────────────────

const SAMPLE_RATE     = 16000;  // Hz — enough for speech
const N_MFCC          = 13;     // number of cepstral coefficients
const FRAME_SIZE      = 512;    // FFT window size (~32ms at 16kHz)
const HOP_SIZE        = 160;    // hop between frames (~10ms)
const RECORD_MS       = 12000;  // ms of audio to capture per utterance
const COUNTDOWN_SEC   = 3;      // seconds of countdown before recording starts
const TRAIN_SAMPLES   = 5;      // recordings collected per word
const SILENCE_THRESH  = 0.015;  // RMS below this is treated as silence
const DB_NAME         = "vocalink";
const DB_VERSION      = 1;


// ── Global state ─────────────────────────────────────────────────

let words         = [];     // the vocabulary list, e.g. ["yes","no",...]
let db            = null;   // IndexedDB handle
let references    = {};     // { wordIndex: [mfcc_matrix, ...] }
let audioCtx      = null;
let mediaStream   = null;
let analyserNode  = null;
let meterRAF      = null;

// Active MediaRecorder — set while recording so stop buttons can reach it
let activeRecorder = null;


// ── IndexedDB helpers ─────────────────────────────────────────────
// We store raw Float32Array audio blobs per word, per sample index.
// Key: `${wordIndex}-${sampleIndex}`, value: Float32Array

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = (e) => {
      const d = e.target.result;
      if (!d.objectStoreNames.contains("audio"))
        d.createObjectStore("audio");
      if (!d.objectStoreNames.contains("meta"))
        d.createObjectStore("meta");
    };
    req.onsuccess  = (e) => resolve(e.target.result);
    req.onerror    = (e) => reject(e.target.error);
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

async function saveWords(list) {
  words = list;
  await dbPut("meta", "words", JSON.stringify(list));
}

async function loadWords() {
  const raw = await dbGet("meta", "words");
  words = raw ? JSON.parse(raw) : [];
  return words;
}

async function saveAudio(wordIndex, sampleIndex, float32) {
  await dbPut("audio", `${wordIndex}-${sampleIndex}`, float32);
}

async function loadAllReferences() {
  // Returns { wordIndex: [mfcc, mfcc, ...], ... }
  const keys = await dbGetAllKeys("audio");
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


// ── Audio recording ───────────────────────────────────────────────
// We use MediaRecorder to capture audio, then decode it via
// OfflineAudioContext to get a Float32Array at our target sample rate.
//
// The recorder is exposed via `activeRecorder` so that stop buttons
// on both screens can call stopRecording() to end early.

async function ensureMic() {
  if (mediaStream) return;
  mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
}

// Call this from any Stop button to immediately end the current recording.
function stopRecording() {
  if (activeRecorder && activeRecorder.state === "recording") {
    activeRecorder.stop();
  }
}

// Countdown before recording starts.
// statusFn(text, color) — call with the screen's own status setter.
// Returns a Promise that resolves when the countdown finishes,
// or rejects if the user somehow navigates away (future-proofing).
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
  // Returns a Promise that resolves to Float32Array of PCM samples.
  // Resolves early if stopRecording() is called before durationMs elapses.
  return new Promise(async (resolve, reject) => {
    await ensureMic();

    const chunks = [];
    const rec    = new MediaRecorder(mediaStream);
    activeRecorder = rec;

    // Auto-stop timer — cancelled if the user stops manually first
    const autoStop = setTimeout(() => {
      if (rec.state === "recording") rec.stop();
    }, durationMs);

    rec.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
    rec.onstop = async () => {
      clearTimeout(autoStop);
      activeRecorder = null;
      try {
        const blob   = new Blob(chunks, { type: rec.mimeType });
        const buf    = await blob.arrayBuffer();
        // Decode at native rate first, then resample
        const tmpCtx = new OfflineAudioContext(1, 1, 44100);
        const decoded = await tmpCtx.decodeAudioData(buf);
        const pcm    = resampleTo16k(decoded);
        resolve(pcm);
      } catch (err) { reject(err); }
    };

    rec.start();
  });
}

function resampleTo16k(audioBuffer) {
  // Downsample from the browser's native rate to SAMPLE_RATE.
  const src     = audioBuffer.getChannelData(0);
  const srcRate = audioBuffer.sampleRate;
  if (srcRate === SAMPLE_RATE) return src;
  const ratio   = srcRate / SAMPLE_RATE;
  const outLen  = Math.floor(src.length / ratio);
  const out     = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const j = i * ratio;
    const lo = Math.floor(j), hi = Math.min(lo + 1, src.length - 1);
    out[i]  = src[lo] + (src[hi] - src[lo]) * (j - lo);
  }
  return out;
}


// ── Live level meter ──────────────────────────────────────────────

function setMeterBars(pct) {
  // Update whichever meter bars exist on the current screen
  const w = pct + "%";
  const a = document.getElementById("meter-bar");
  const b = document.getElementById("train-meter-bar");
  if (a) a.style.width = w;
  if (b) b.style.width = w;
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
    for (let i = 0; i < buf.length; i++) {
      const v = (buf[i] - 128) / 128;
      sum += v * v;
    }
    const rms = Math.sqrt(sum / buf.length);
    setMeterBars(Math.min(rms * 400, 100));
    meterRAF = requestAnimationFrame(tick);
  }
  tick();
}

function stopMeter() {
  if (meterRAF) cancelAnimationFrame(meterRAF);
  setMeterBars(0);
}


// ── DSP: silence trimming ─────────────────────────────────────────
// Crops leading and trailing frames below the RMS silence threshold.
// This prevents the timing of when the user starts speaking from
// affecting the MFCC — a major source of false mismatches.

function trimSilence(samples) {
  const frameLen = 512;
  let start = 0, end = samples.length;

  for (let i = 0; i < samples.length - frameLen; i += frameLen) {
    const rms = calcRMS(samples, i, frameLen);
    if (rms > SILENCE_THRESH) { start = Math.max(0, i - frameLen); break; }
  }
  for (let i = samples.length - frameLen; i > start; i -= frameLen) {
    const rms = calcRMS(samples, i, frameLen);
    if (rms > SILENCE_THRESH) { end = Math.min(samples.length, i + frameLen * 2); break; }
  }
  return samples.slice(start, end);
}

function calcRMS(samples, offset, len) {
  let sum = 0;
  for (let i = 0; i < len && offset + i < samples.length; i++)
    sum += samples[offset + i] ** 2;
  return Math.sqrt(sum / len);
}


// ── DSP: MFCC extraction ──────────────────────────────────────────
//
// Pipeline per frame:
//   1. Pre-emphasis  — boosts high frequencies (compensates mic roll-off)
//   2. Hamming window — reduces spectral leakage at frame edges
//   3. FFT power spectrum
//   4. Mel filterbank — maps linear frequency to perceptual mel scale
//   5. Log compression — models ear's logarithmic loudness perception
//   6. DCT — decorrelates filterbank energies into cepstral coefficients
//
// Output: Float32Array of shape [numFrames * N_MFCC], row-major.
// We return it as a 2D array (array of Float32Array, one per frame)
// for readability in the DTW step.

const N_FILTERS = 26;
const MEL_LOW   = 0;       // Hz
const MEL_HIGH  = 8000;    // Hz (Nyquist at 16kHz)

// Build Mel filterbank once (it's constant for given params)
const MEL_FILTERS = buildMelFilters();

function hz2mel(hz) { return 2595 * Math.log10(1 + hz / 700); }
function mel2hz(m)  { return 700 * (10 ** (m / 2595) - 1); }

function buildMelFilters() {
  const melLow  = hz2mel(MEL_LOW);
  const melHigh = hz2mel(MEL_HIGH);
  const points  = N_FILTERS + 2;
  const melPts  = Array.from({ length: points }, (_, i) =>
    melLow + (melHigh - melLow) * i / (points - 1));
  const hzPts   = melPts.map(mel2hz);
  const binPts  = hzPts.map(hz => Math.floor((FRAME_SIZE + 1) * hz / SAMPLE_RATE));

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

// Minimal real-valued FFT (Cooley-Tukey, power-of-2 only)
function fft(re, im) {
  const n = re.length;
  // Bit-reversal
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  // Butterfly
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wRe = Math.cos(ang), wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curRe = 1, curIm = 0;
      for (let k = 0; k < len / 2; k++) {
        const uRe = re[i + k], uIm = im[i + k];
        const vRe = re[i + k + len / 2] * curRe - im[i + k + len / 2] * curIm;
        const vIm = re[i + k + len / 2] * curIm + im[i + k + len / 2] * curRe;
        re[i + k]           = uRe + vRe;
        im[i + k]           = uIm + vIm;
        re[i + k + len / 2] = uRe - vRe;
        im[i + k + len / 2] = uIm - vIm;
        const tmpRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe;
        curRe = tmpRe;
      }
    }
  }
}

// Discrete cosine transform (DCT-II) — produces cepstral coefficients
function dct(x, numCoeffs) {
  const n   = x.length;
  const out = new Float32Array(numCoeffs);
  for (let k = 0; k < numCoeffs; k++) {
    let sum = 0;
    for (let n_ = 0; n_ < n; n_++)
      sum += x[n_] * Math.cos(Math.PI * k * (n_ + 0.5) / n);
    out[k] = sum;
  }
  return out;
}

// Hamming window
function hamming(n) {
  return Float32Array.from({ length: n }, (_, i) => 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (n - 1)));
}
const HAMMING_WIN = hamming(FRAME_SIZE);

function extractMFCC(samples) {
  // Pre-emphasis: y[t] = x[t] - 0.97 * x[t-1]
  const pre = new Float32Array(samples.length);
  pre[0] = samples[0];
  for (let i = 1; i < samples.length; i++)
    pre[i] = samples[i] - 0.97 * samples[i - 1];

  const frames = [];
  for (let start = 0; start + FRAME_SIZE <= pre.length; start += HOP_SIZE) {
    // Windowed frame
    const re = new Float32Array(FRAME_SIZE);
    const im = new Float32Array(FRAME_SIZE);
    for (let i = 0; i < FRAME_SIZE; i++)
      re[i] = pre[start + i] * HAMMING_WIN[i];

    fft(re, im);

    // Power spectrum (positive frequencies only)
    const nBins  = FRAME_SIZE / 2 + 1;
    const power  = new Float32Array(nBins);
    for (let i = 0; i < nBins; i++)
      power[i] = (re[i] ** 2 + im[i] ** 2) / FRAME_SIZE;

    // Apply Mel filterbank + log
    const melEnergies = MEL_FILTERS.map(filt => {
      let e = 0;
      for (let k = 0; k < nBins; k++) e += filt[k] * power[k];
      return Math.log(Math.max(e, 1e-10));
    });

    // DCT to get N_MFCC coefficients
    const coeffs = dct(melEnergies, N_MFCC);
    frames.push(coeffs);
  }

  return frames; // array of Float32Array(N_MFCC), one per time frame
}


// ── DTW matching ──────────────────────────────────────────────────
//
// Dynamic Time Warping finds the optimal alignment between two
// sequences that may differ in length (because people speak at
// different speeds each time).
//
// We operate on full N_MFCC-dimensional vectors per frame, using
// Euclidean distance in coefficient space — more accurate than the
// per-channel approach in the prior Python version.

function euclidean(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += (a[i] - b[i]) ** 2;
  return Math.sqrt(sum);
}

function dtw(seq1, seq2) {
  const n = seq1.length, m = seq2.length;
  // Use a flat array for the DP table (faster than nested arrays)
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
  // Normalize by path length to make scores comparable across word lengths
  return cost[n * (m + 1) + m] / (n + m);
}

function bestMatch(queryMFCC, refs) {
  // refs: { wordIndex: [mfcc_matrix, ...] }
  // Returns { index, distance, secondBestDistance }
  let best = { index: -1, distance: Infinity };
  let secondBest = Infinity;

  for (const [wi, refList] of Object.entries(refs)) {
    const idx = Number(wi);
    let totalDist = 0;
    for (const ref of refList) totalDist += dtw(queryMFCC, ref);
    const avgDist = totalDist / refList.length;

    if (avgDist < best.distance) {
      secondBest       = best.distance;
      best             = { index: idx, distance: avgDist };
    } else if (avgDist < secondBest) {
      secondBest = avgDist;
    }
  }

  // Confidence: how much better the best is vs the runner-up.
  // A ratio near 1.0 means two words were nearly equally close — uncertain.
  // We invert and scale to a 0–100% range for display.
  const margin     = secondBest === Infinity ? 1 : (secondBest - best.distance) / secondBest;
  const confidence = Math.min(Math.round(margin * 200), 100);

  return { ...best, confidence };
}


// ── Text-to-speech ────────────────────────────────────────────────
//
// iOS Safari requires speechSynthesis.speak() to be called
// synchronously inside a user-gesture handler. Any await before it
// breaks that requirement and iOS silently refuses to speak.
//
// Fix has two parts:
//   1. unlockSpeech() — fires a silent utterance on the very first
//      button tap, while we're still inside the gesture. This warms
//      up the audio session so later calls work even after awaits.
//   2. speak() — cancels any queued utterance first (iOS bug where
//      the queue gets stuck), waits a tick, then speaks.

let _speechUnlocked = false;

function unlockSpeech() {
  if (_speechUnlocked) return;
  _speechUnlocked = true;
  const silent = new SpeechSynthesisUtterance(" ");
  silent.volume = 0;
  silent.rate   = 1;
  speechSynthesis.speak(silent);
}

function speak(text) {
  // Cancel anything stuck in the queue (common iOS glitch)
  speechSynthesis.cancel();
  setTimeout(() => {
    const utt  = new SpeechSynthesisUtterance(text);
    utt.rate   = 0.7;   // slightly slower — easier to hear on iPad speakers
    utt.volume = 1.0;
    // Pick the best available local voice for English
    const voices = speechSynthesis.getVoices();
    const local  = voices.find(v => v.localService && v.lang.startsWith("en"));
    if (local) utt.voice = local;
    speechSynthesis.speak(utt);
  }, 100);  // small delay lets cancel() fully flush before speaking
}


// ── Recording progress bar ────────────────────────────────────────
// Animates a thin bar from 0 → 100% over durationMs.
// barId must match an element in the DOM.
// Stopped early (via Stop button) by stopProgressBar().

let _progressRAF  = null;
let _progressStart = null;

function startProgressBar(barId, durationMs) {
  const el = document.getElementById(barId);
  if (!el) return;
  el.style.width = "0%";
  el.style.transition = "none";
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
  el.textContent = text;
  el.style.color = color || "var(--text-dim)";
}

function setTrainStatus(text, color) {
  const el = document.getElementById("train-status");
  el.textContent = text;
  el.style.color = color || "var(--text-dim)";
}


// ── Setup screen ──────────────────────────────────────────────────

function buildSetupInputs() {
  const grid = document.getElementById("word-input-grid");
  grid.innerHTML = "";
  for (let i = 0; i < 20; i++) {
    const row  = document.createElement("div");
    row.className = "word-num";
    const lbl  = document.createElement("span");
    lbl.className = "num-label";
    lbl.textContent = i + 1;
    const inp  = document.createElement("input");
    inp.type  = "text";
    inp.id    = `word-input-${i}`;
    inp.placeholder = `Word ${i + 1}`;
    inp.autocapitalize = "none";
    inp.autocorrect    = "off";
    inp.spellcheck     = false;
    if (words[i]) inp.value = words[i];
    row.appendChild(lbl);
    row.appendChild(inp);
    grid.appendChild(row);
  }
}

async function saveSetup() {
  const list = [];
  for (let i = 0; i < 20; i++) {
    const v = document.getElementById(`word-input-${i}`).value.trim();
    if (v) list.push(v);
  }
  if (list.length < 2) {
    alert("Please enter at least 2 words.");
    return;
  }
  await saveWords(list);
  document.getElementById("main-tabs").style.display = "flex";
  buildTrainingScreen();
  showScreen("train-screen");
}


// ── Training screen ───────────────────────────────────────────────

let currentTrainWord = 0;
let currentTrainSample = 0;

function buildTrainingScreen() {
  const grid = document.getElementById("train-word-grid");
  grid.innerHTML = "";
  words.forEach((word, i) => {
    const tile = document.createElement("div");
    tile.className = "word-tile";
    tile.id = `train-tile-${i}`;
    tile.textContent = word;
    const badge = document.createElement("span");
    badge.className = "badge";
    badge.id = `train-badge-${i}`;
    badge.textContent = "0 / 5";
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
    if (tile) {
      if (count >= TRAIN_SAMPLES) tile.classList.add("trained");
      else tile.classList.remove("trained");
    }
  }
}

async function startTrainingWord(wordIndex) {
  currentTrainWord   = wordIndex;
  const existing = await countSamplesFor(wordIndex);
  currentTrainSample = existing;

  if (currentTrainSample >= TRAIN_SAMPLES) {
    // Allow re-training: delete existing samples and start fresh
    const keys = await dbGetAllKeys("audio");
    for (const key of keys.filter(k => k.startsWith(`${wordIndex}-`))) {
      await new Promise((res, rej) => {
        const tx = db.transaction("audio", "readwrite");
        tx.objectStore("audio").delete(key).onsuccess = res;
      });
    }
    currentTrainSample = 0;
  }

  document.getElementById("train-panel").style.display = "block";
  document.getElementById("train-word-label").textContent =
    `"${words[wordIndex]}"`;
  updateDots();
  setTrainStatus("Press Record, then say the word.");
  setTrainRecordingState("idle");
}

function updateDots() {
  const dotsEl = document.getElementById("train-dots");
  dotsEl.innerHTML = "";
  for (let i = 0; i < TRAIN_SAMPLES; i++) {
    const dot = document.createElement("div");
    dot.className = "dot" +
      (i < currentTrainSample ? " filled" : "") +
      (i === currentTrainSample ? " current" : "");
    dotsEl.appendChild(dot);
  }
}

// Toggle the training panel between idle and recording states.
// mode: "idle" | "countdown" | "recording"
function setTrainRecordingState(mode) {
  const btnRecord = document.getElementById("btn-train-record");
  const btnStop   = document.getElementById("btn-train-stop");
  if (mode === "idle") {
    btnRecord.disabled    = false;
    btnRecord.style.display = "flex";
    btnStop.disabled      = true;
    btnStop.style.display = "none";
  } else if (mode === "countdown") {
    btnRecord.disabled    = true;
    btnRecord.style.display = "flex";   // still visible but dimmed
    btnStop.style.display = "none";
  } else { // "recording"
    btnRecord.disabled    = true;
    btnRecord.style.display = "none";
    btnStop.disabled      = false;
    btnStop.style.display = "flex";
  }
}

async function trainRecord() {
  // Unlock iOS audio engine synchronously before any await
  unlockSpeech();

  setTrainRecordingState("countdown");
  await ensureMic();

  // ── Countdown ──────────────────────────────────────────────
  await runCountdown(setTrainStatus);

  // ── Recording + progress bar ───────────────────────────────
  setTrainRecordingState("recording");
  setTrainStatus("Recording… say the word now", "var(--red)");
  startMeter();
  startProgressBar("train-progress-bar", RECORD_MS);

  let audio;
  try {
    audio = await recordAudio(RECORD_MS);
  } catch (e) {
    setTrainStatus("Microphone error — check permissions.", "var(--red)");
    stopMeter();
    stopProgressBar("train-progress-bar");
    setTrainRecordingState("idle");
    return;
  }
  stopMeter();
  stopProgressBar("train-progress-bar");
  setTrainRecordingState("idle");

  const trimmed = trimSilence(audio);
  if (trimmed.length < 800) {
    setTrainStatus("Too quiet — try again.", "var(--amber)");
    return;
  }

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
      `Sample ${currentTrainSample} of ${TRAIN_SAMPLES} saved. Press Record for the next one.`,
      "var(--green)"
    );
  }
}


// ── Recognition screen ────────────────────────────────────────────

let pendingMatch = null;   // { index, confidence } while awaiting confirm
let _lastAudio   = null;   // cache of last recorded trimmed audio, for confirm-save

async function getLastAudio() { return _lastAudio; }

// Toggle the Speak button between idle / countdown / recording states
function setSpeakRecordingState(mode) {
  const btn     = document.getElementById("btn-speak");
  const btnStop = document.getElementById("btn-speak-stop");
  if (mode === "idle") {
    btn.classList.remove("recording");
    btn.disabled      = false;
    btn.style.display = "flex";
    btnStop.disabled  = true;
    btnStop.style.display = "none";
  } else if (mode === "countdown") {
    btn.classList.remove("recording");
    btn.disabled      = true;
    btn.style.display = "flex";         // visible but dimmed during countdown
    btnStop.style.display = "none";
  } else { // "recording"
    btn.classList.add("recording");
    btn.disabled      = true;
    btn.style.display = "none";
    btnStop.disabled  = false;
    btnStop.style.display = "flex";
  }
}

window.startRecognition = async function() {
  // Unlock iOS audio engine synchronously before any await
  unlockSpeech();

  const trained = Object.keys(references).length;
  if (trained === 0) {
    setStatus("No words trained yet. Go to Training first.", "var(--amber)");
    return;
  }

  setSpeakRecordingState("countdown");
  document.getElementById("confirm-row").style.display = "none";
  document.getElementById("result-word").textContent = "…";
  document.getElementById("result-confidence").textContent = "";
  await ensureMic();

  // ── Countdown ──────────────────────────────────────────────
  await runCountdown(setStatus);

  // ── Recording + progress bar ───────────────────────────────
  setSpeakRecordingState("recording");
  setStatus("Recording… say a word now", "var(--red)");
  startMeter();
  startProgressBar("speak-progress-bar", RECORD_MS);

  let audio;
  try {
    audio = await recordAudio(RECORD_MS);
  } catch (e) {
    setStatus("Microphone error.", "var(--red)");
    setSpeakRecordingState("idle");
    stopMeter();
    stopProgressBar("speak-progress-bar");
    return;
  }
  stopMeter();
  stopProgressBar("speak-progress-bar");
  setSpeakRecordingState("idle");

  const trimmed = trimSilence(audio);
  _lastAudio    = trimmed;

  if (trimmed.length < 800) {
    setStatus("Too quiet — try again.", "var(--amber)");
    document.getElementById("result-word").textContent = "—";
    return;
  }

  const query  = extractMFCC(trimmed);
  const result = bestMatch(query, references);

  if (result.index === -1) {
    setStatus("No match found.", "var(--amber)");
    return;
  }

  const word = words[result.index];
  document.getElementById("result-word").textContent = word;
  document.getElementById("result-confidence").textContent =
    `Confidence: ${result.confidence}%`;
  setStatus("Is this correct?");

  pendingMatch = result;
  document.getElementById("confirm-row").style.display = "grid";
};

async function confirmYes() {
  if (!pendingMatch) return;
  document.getElementById("confirm-row").style.display = "none";

  // Save confirmed sample — library grows over time, accuracy improves continuously
  const count = await countSamplesFor(pendingMatch.index);
  const audio = await getLastAudio();
  if (audio) await saveAudio(pendingMatch.index, count, audio);
  references  = await loadAllReferences();

  const word = words[pendingMatch.index];
  speak(word);
  setStatus(`Speaking: "${word}"`, "var(--green)");
  document.getElementById("result-word").textContent = word;
  pendingMatch = null;
}

function confirmNo() {
  document.getElementById("confirm-row").style.display = "none";
  document.getElementById("result-word").textContent = "";
  document.getElementById("result-confidence").textContent = "";
  setStatus("Try again.", "var(--amber)");
  pendingMatch = null;
}


// ── Nav tab switching ─────────────────────────────────────────────

function switchTab(tab) {
  document.getElementById("tab-train").className =
    "btn-small " + (tab === "train" ? "active-tab" : "inactive-tab");
  document.getElementById("tab-recognize").className =
    "btn-small " + (tab === "recognize" ? "active-tab" : "inactive-tab");
  showScreen(tab === "train" ? "train-screen" : "recognize-screen");
}


// ── Init ──────────────────────────────────────────────────────────

async function init() {
  db = await openDB();
  await loadWords();

  if (words.length === 0) {
    // First run — show setup
    showScreen("setup-screen");
    buildSetupInputs();
  } else {
    // Returning user — go straight to recognition
    buildSetupInputs();   // keep setup populated if they navigate there
    buildTrainingScreen();
    references = await loadAllReferences();
    document.getElementById("main-tabs").style.display = "flex";
    showScreen("recognize-screen");
    switchTab("recognize");
  }

  // iOS loads voices asynchronously — pre-load them so speak() can
  // pick the right voice without delay when it's first called.
  if (speechSynthesis.onvoiceschanged !== undefined) {
    speechSynthesis.onvoiceschanged = () => speechSynthesis.getVoices();
  }

  // Register service worker for offline support
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }
}

document.addEventListener("DOMContentLoaded", init);