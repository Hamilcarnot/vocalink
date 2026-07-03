/**
 * menu-speller.js
 * ----------------------------------------------------------------------
 * A menu-driven "reach any word in as few selections as possible" module,
 * designed to sit alongside Vocalink's voice-recognition interpreter and
 * share the same vocabulary.
 *
 * DESIGN
 * ------
 * Two-level structure:
 *
 *   Level 1 (manual, one-time, per word): a semantic CATEGORY, chosen by
 *   whoever adds the word (e.g. "Needs", "Feelings", "Food", "People").
 *   This is the only human judgment call in the whole system, and it's
 *   coarse-grained -- easy to get right, hard to mess up badly.
 *
 *   Level 2 (fully automatic): within each category, an n-ary HUFFMAN
 *   TREE built from word-usage frequency. This is the algorithmic part --
 *   it provably minimizes the *expected* number of menu selections needed
 *   to reach a word, given how often that word gets used. Words used
 *   constantly drift to 1-2 taps; rare words sink deeper. No human ever
 *   arranges this by hand, and it re-optimizes itself automatically as
 *   real usage data comes in (call bumpFrequency() + rebuild()
 *   periodically).
 *
 * "Branching factor" (k) = how many buttons/options fit on one screen of
 * the manual-input UI. Bigger k = shallower trees but busier screens.
 * 6-8 is a reasonable default for a tablet/switch interface.
 *
 * This file has zero external dependencies and no build step, matching
 * the rest of the Vocalink codebase. It is storage-agnostic: swap the
 * two _load/_save stubs for calls into Vocalink's existing IndexedDB
 * wrapper and it drops straight in (see integration notes below the
 * class).
 * ----------------------------------------------------------------------
 */

// ---------------------------------------------------------------------
// A minimal binary min-heap, keyed by `.freq`. Used to build the Huffman
// tree in O(n log n) instead of the O(n^2) you'd get from repeated
// linear scans over ~1000 items.
// ---------------------------------------------------------------------
class MinHeap {
  constructor() { this.a = []; }
  size() { return this.a.length; }
  push(node) {
    const a = this.a;
    a.push(node);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (a[p].freq <= a[i].freq) break;
      [a[p], a[i]] = [a[i], a[p]];
      i = p;
    }
  }
  pop() {
    const a = this.a;
    const top = a[0];
    const last = a.pop();
    if (a.length) {
      a[0] = last;
      let i = 0;
      while (true) {
        let smallest = i, l = 2 * i + 1, r = 2 * i + 2;
        if (l < a.length && a[l].freq < a[smallest].freq) smallest = l;
        if (r < a.length && a[r].freq < a[smallest].freq) smallest = r;
        if (smallest === i) break;
        [a[i], a[smallest]] = [a[smallest], a[i]];
        i = smallest;
      }
    }
    return top;
  }
}

/**
 * Build an n-ary Huffman tree from a list of {key, freq} leaves.
 * Returns a root node. Node shapes:
 *   leaf:     { type: 'leaf', freq, key }
 *   internal: { type: 'internal', freq, children: [node, ...] }
 * Dummy zero-frequency leaves (key: null) are added as needed to satisfy
 * the standard n-ary Huffman constraint; they're filtered out later when
 * rendering menu options, so the user never sees them.
 */
function buildNaryHuffman(items, k) {
  if (items.length === 0) return null;
  if (items.length === 1) {
    return { type: 'leaf', freq: items[0].freq, key: items[0].key };
  }
  const leaves = items.map(it => ({ type: 'leaf', freq: it.freq, key: it.key }));

  if (k > 2) {
    const rem = (leaves.length - 1) % (k - 1);
    if (rem !== 0) {
      const dummies = (k - 1) - rem;
      for (let i = 0; i < dummies; i++) {
        leaves.push({ type: 'leaf', freq: 0, key: null, dummy: true });
      }
    }
  }

  const heap = new MinHeap();
  for (const leaf of leaves) heap.push(leaf);

  while (heap.size() > 1) {
    const group = [];
    for (let i = 0; i < k && heap.size() > 0; i++) group.push(heap.pop());
    const freq = group.reduce((s, n) => s + n.freq, 0);
    heap.push({ type: 'internal', freq, children: group });
  }
  return heap.pop();
}

// ---------------------------------------------------------------------
// MenuSpeller: the public API you actually wire into the UI.
// ---------------------------------------------------------------------
class MenuSpeller {
  /**
   * @param {object} opts
   * @param {number} opts.branchingFactor - options per menu screen (default 8)
   * @param {string[]} opts.categories - fixed top-level category names
   */
  constructor({
    branchingFactor = 8,
    categories = ['Needs', 'Feelings', 'People', 'Actions', 'Food/Drink',
                  'Places', 'Time', 'Yes/No/Basics', 'Other'],
  } = {}) {
    this.k = branchingFactor;
    this.categories = categories;
    // word -> { freq, category }
    this.vocab = new Map();
    // category -> huffman root
    this.trees = new Map();
    // word -> array of {level:'category', category} then {level:'word', index}
    this.paths = new Map();
    // navigation state
    this.cursor = { level: 'root' }; // 'root' -> pick category; else {category, node}
  }

  // ---- vocabulary management -----------------------------------------

  /** Add or update a word. Called both from manual typed entry and from
   *  whatever registers new vocabulary for the voice interpreter, so the
   *  two input modes always share one word list. */
  addWord(word, category, initialFreq = 1) {
    if (!this.categories.includes(category)) {
      throw new Error(`Unknown category "${category}". Add it to categories[] first.`);
    }
    const key = word.trim();
    if (!key) return;
    const existing = this.vocab.get(key);
    this.vocab.set(key, {
      freq: existing ? existing.freq : initialFreq,
      category,
    });
  }

  removeWord(word) {
    this.vocab.delete(word.trim());
  }

  /** Call this every time a word is actually produced -- whether via the
   *  voice interpreter's recognition, or via this menu system, or via
   *  direct typing. This is what lets the tree adapt: words this specific
   *  user says a lot automatically migrate to shorter paths over time. */
  bumpFrequency(word, amount = 1) {
    const entry = this.vocab.get(word.trim());
    if (entry) entry.freq += amount;
  }

  // ---- tree construction ----------------------------------------------

  /** Rebuild all per-category Huffman trees from current frequencies.
   *  Cheap even at ~1000 words (well under a millisecond) -- call it
   *  after any batch of new words, or periodically (e.g. every N
   *  selections, or on app idle), rather than trying to update
   *  incrementally. Simplicity > cleverness here. */
  rebuild() {
    this.trees.clear();
    this.paths.clear();

    const byCategory = new Map();
    for (const cat of this.categories) byCategory.set(cat, []);
    for (const [word, { freq, category }] of this.vocab.entries()) {
      byCategory.get(category).push({ key: word, freq: Math.max(freq, 1) });
    }

    for (const cat of this.categories) {
      const items = byCategory.get(cat);
      if (items.length === 0) continue;
      const root = buildNaryHuffman(items, this.k);
      this.trees.set(cat, root);
      this._indexPaths(cat, root, []);
    }
    this.cursor = { level: 'root' };
  }

  _indexPaths(category, node, pathSoFar) {
    if (!node) return;
    if (node.type === 'leaf') {
      if (!node.dummy) {
        this.paths.set(node.key, { category, path: pathSoFar.slice() });
      }
      return;
    }
    node.children.forEach((child, i) => {
      this._indexPaths(category, child, [...pathSoFar, i]);
    });
  }

  /** Full path a user would take to reach a word: category name, then
   *  the sequence of menu-option indices within that category's tree. */
  pathFor(word) {
    const info = this.paths.get(word.trim());
    if (!info) return null;
    return { category: info.category, steps: info.path, totalSelections: 1 + info.path.length };
  }

  // ---- live navigation (what the UI actually calls) --------------------

  /** Returns the current screen's options. Each option is either:
   *    { isLeaf: true,  word: '...' }                (selecting produces a word)
   *    { isLeaf: false, preview: ['word','word',...] } (selecting descends further)
   *  `preview` gives the UI a few sample words from that branch, so a
   *  cold-start user isn't just staring at unlabeled buttons -- and once
   *  the user has used the device a while, path selection becomes muscle
   *  memory (as with Minspeak-style icon sequencing) and previews stop
   *  mattering much. */
  getOptions() {
    if (this.cursor.level === 'root') {
      return this.categories
        .filter(cat => this.trees.has(cat))
        .map(cat => ({ isLeaf: false, category: cat, label: cat }));
    }
    const node = this.cursor.node;
    if (!node || node.type !== 'internal') return [];
    return node.children
      .filter(child => !(child.type === 'leaf' && child.dummy))
      .map(child => {
        if (child.type === 'leaf') {
          return { isLeaf: true, word: child.key };
        }
        return { isLeaf: false, preview: this._sampleWords(child, 3) };
      });
  }

  _sampleWords(node, n) {
    const out = [];
    const stack = [node];
    while (stack.length && out.length < n) {
      const cur = stack.pop();
      if (cur.type === 'leaf') { if (!cur.dummy) out.push(cur.key); }
      else stack.push(...cur.children);
    }
    return out;
  }

  /** Choose option `index` from the current getOptions() list.
   *  Returns { word } if that selection produced a final word (and
   *  resets the cursor to root), or { descended: true } if it just
   *  moved one level deeper. */
  choose(index) {
    if (this.cursor.level === 'root') {
      const visibleCats = this.categories.filter(c => this.trees.has(c));
      const cat = visibleCats[index];
      if (!cat) return null;
      this.cursor = { level: 'category', category: cat, node: this.trees.get(cat) };
      return { descended: true };
    }

    const node = this.cursor.node;
    const visibleChildren = node.children.filter(c => !(c.type === 'leaf' && c.dummy));
    const chosen = visibleChildren[index];
    if (!chosen) return null;

    if (chosen.type === 'leaf') {
      this.bumpFrequency(chosen.key);
      this.reset();
      return { word: chosen.key };
    }
    this.cursor = { level: 'category', category: this.cursor.category, node: chosen };
    return { descended: true };
  }

  /** Cancel current in-progress selection, back to category screen. */
  reset() {
    this.cursor = { level: 'root' };
  }

  // ---- diagnostics ------------------------------------------------------

  /** Frequency-weighted average selections, and worst case -- useful for
   *  sanity-checking a real vocabulary before deploying it. */
  stats() {
    let totalFreq = 0, weightedSelections = 0, maxSelections = 0, n = 0;
    for (const [word, { freq }] of this.vocab.entries()) {
      const p = this.pathFor(word);
      if (!p) continue;
      totalFreq += freq;
      weightedSelections += freq * p.totalSelections;
      maxSelections = Math.max(maxSelections, p.totalSelections);
      n++;
    }
    return {
      wordCount: n,
      averageSelections: totalFreq ? +(weightedSelections / totalFreq).toFixed(2) : 0,
      maxSelections,
    };
  }

  // ---- persistence stubs -------------------------------------------------
  // Replace these with calls into Vocalink's existing IndexedDB wrapper.
  // Suggested store: an object store keyed by word, value {freq, category},
  // alongside (or merged into) the existing vocabulary object store.

  toJSON() {
    return {
      branchingFactor: this.k,
      categories: this.categories,
      vocab: Array.from(this.vocab.entries()).map(([word, v]) => ({ word, ...v })),
    };
  }

  static fromJSON(data) {
    const ms = new MenuSpeller({ branchingFactor: data.branchingFactor, categories: data.categories });
    for (const { word, freq, category } of data.vocab) ms.addWord(word, category, freq);
    ms.rebuild();
    return ms;
  }
}

// ---------------------------------------------------------------------
// DEMO / SANITY CHECK -- run with: node menu-speller.js
// Simulates a realistic ~1000-word vocabulary with Zipfian frequency
// (a small number of words used very often, a long tail used rarely --
// this is how real word usage behaves) to show expected selection depth.
// ---------------------------------------------------------------------
function _demo() {
  const ms = new MenuSpeller({ branchingFactor: 8 });
  const cats = ms.categories;
  const N = 1000;
  for (let i = 0; i < N; i++) {
    const cat = cats[i % cats.length];
    // Zipfian-ish frequency: rank 1 word used ~1000x, rank 1000 word used ~1x
    const freq = Math.max(1, Math.round(1000 / (i + 1)));
    ms.addWord(`word_${i}`, cat, freq);
  }
  ms.rebuild();
  console.log('Simulated 1000-word vocabulary, branching factor 8:');
  console.log(ms.stats());
  console.log('Path to the single most-frequent word:', ms.pathFor('word_0'));
  console.log('Path to a rare, low-frequency word:', ms.pathFor('word_999'));
}

if (typeof require !== 'undefined' && require.main === module) {
  _demo();
}

// Export for both browser <script> usage (global) and module usage.
if (typeof module !== 'undefined') module.exports = { MenuSpeller, buildNaryHuffman };
