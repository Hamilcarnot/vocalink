// ================================================================
// VOCALINK — menu-integration.js
//
// Purpose: connect the existing vocabulary (the `words` array and
// `saveWords()` / recognition flow in app.js) to the menu-driven
// MenuSpeller module, so:
//
//   • any word entered via Setup or Add Word automatically becomes
//     reachable through the Menu tab too — never entered twice
//   • using a word (by VOICE or by MENU) makes that word migrate
//     toward shorter menu paths over time
//
// This file is purely additive. app.js calls into it only through
// `if (window.someFunction)` guards, so if this file is ever removed,
// app.js runs exactly as it did before — nothing else needs to change.
// ================================================================

// Single bucket for now: every word lives in one category called "All".
// This already gets you very short paths (see the numbers Claude ran
// earlier — average ~2-3 taps even at 1000 words). Splitting into
// semantic categories (Food, Feelings, People, etc.) is a nice future
// upgrade, but requires adding a category field to Setup/Add Word first,
// so it's left out of this first pass to keep this step simple.
let menuSpeller = new MenuSpeller({ branchingFactor: 6, categories: ['All'] });

// With only one category, skip the pointless "tap All to continue"
// screen and land directly on word options.
function autoDescendSingleCategory() {
  const liveCategories = menuSpeller.categories.filter(c => menuSpeller.trees.has(c));
  if (menuSpeller.cursor.level === 'root' && liveCategories.length === 1) {
    menuSpeller.choose(0);
  }
}

// Called by app.js's saveWords() every time the vocabulary changes
// (covers both the Setup screen and the Add Word screen, since both
// ultimately call saveWords()).
window.syncMenuVocab = function () {
  // `words` is the global array declared in app.js — already in scope
  // here because this script loads after app.js.
  for (const w of words) {
    menuSpeller.addWord(w.prompt, 'All', 1);
  }
  menuSpeller.rebuild();
  autoDescendSingleCategory();
  renderMenuScreen();
};

// Called by app.js's confirmYes() and assignCorrection() with the
// prompt of whichever word was just correctly used via VOICE, so voice
// usage also shapes the menu's ordering, not just menu usage.
window.menuBumpFrequency = function (prompt) {
  menuSpeller.bumpFrequency(prompt);
  menuSpeller.rebuild();
  autoDescendSingleCategory();
  renderMenuScreen();
};

// ---- Menu screen rendering -------------------------------------------

function renderMenuScreen() {
  const box = document.getElementById('menu-options');
  if (!box) return; // menu-screen not on this page yet — safe no-op
  box.innerHTML = '';

  const options = menuSpeller.getOptions();
  if (options.length === 0) {
    box.textContent = 'No words yet — add some in Setup or Add Word first.';
    return;
  }

  options.forEach((opt, i) => {
    const btn = document.createElement('button');
    btn.className = 'word-chip';
    btn.textContent = opt.isLeaf
      ? opt.word
      : (opt.preview ? opt.preview.join(' / ') + ' ▸' : (opt.label || '▸'));
    btn.title = opt.isLeaf ? `Speak "${opt.word}"` : 'More options this way';

    btn.onclick = () => {
      const result = menuSpeller.choose(i);
      if (result && result.word) {
        const match  = words.find(w => w.prompt === result.word);
        const phrase = match ? match.output : result.word;
        unlockSpeech();
        speak(phrase);
        const resultEl = document.getElementById('menu-result');
        if (resultEl) resultEl.textContent = phrase;
        window.menuBumpFrequency(result.word); // rebuilds + re-renders
      } else {
        renderMenuScreen(); // just moved one level deeper
      }
    };
    box.appendChild(btn);
  });
}

function menuReset() {
  menuSpeller.reset();
  const resultEl = document.getElementById('menu-result');
  if (resultEl) resultEl.textContent = '';
  autoDescendSingleCategory();
  renderMenuScreen();
}
