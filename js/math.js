/**
 * Toy self-attention and sinusoidal positional encoding.
 * The hand-set "bank / river" numbers match the episode's toy_attention.py.
 * Nothing in this file was trained.
 */

export const HAND_WORDS = ["I", "arrived", "at", "the", "bank", "after", "crossing", "the", "river"];

/** Column meanings for the hand-set toy only: [water, place, motion, glue]. */
export const HAND_DIM_NAMES = ["water", "place", "motion", "glue"];

export const HAND_X = [
  [0.0, 0.2, 0.4, 1.8], // I
  [0.0, 0.6, 2.0, 0.4], // arrived
  [0.0, 1.0, 0.4, 1.6], // at
  [0.0, 0.0, 0.0, 2.0], // the
  [0.6, 2.0, 0.0, 0.2], // bank
  [0.0, 0.0, 0.6, 1.8], // after
  [0.8, 0.4, 2.0, 0.2], // crossing
  [0.0, 0.0, 0.0, 2.0], // the
  [2.4, 0.8, 0.0, 0.0], // river
];

/**
 * Query projection. The "place" column of a word is added, boosted, into the
 * query slot that lines up with "water" in the key. That is why "bank"
 * (lots of place) scores "river" (lots of water) so highly.
 */
export const HAND_WQ = [
  [1, 0, 0, 0],
  [1.5, 0, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
];

export const HAND_WK = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
];

export const HAND_WV = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
];

export const RIVER_SENTENCE = "I arrived at the bank after crossing the river.";

/** Attention colour stops: obsidian, a deep cyan, electric cyan, pale, gold. */
export const ATTN_STOPS = [
  [0.0, [0x0a, 0x0d, 0x14]],
  [0.3, [0x12, 0x3a, 0x4c]],
  [0.55, [0x38, 0xbd, 0xf8]],
  [0.75, [0xc5, 0xd9, 0xe3]],
  [1.0, [0xf5, 0xb9, 0x42]],
];

export function matmul(A, B) {
  const n = A.length;
  const m = B.length;
  const p = B[0].length;
  const out = Array.from({ length: n }, () => new Array(p).fill(0));
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < m; k++) {
      const aik = A[i][k];
      if (aik === 0) continue;
      const bk = B[k];
      const row = out[i];
      for (let j = 0; j < p; j++) row[j] += aik * bk[j];
    }
  }
  return out;
}

export function transpose(A) {
  const n = A.length;
  const m = A[0].length;
  const out = Array.from({ length: m }, () => new Array(n));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) out[j][i] = A[i][j];
  }
  return out;
}

export function softmaxRows(scores) {
  return scores.map((row) => {
    let max = -Infinity;
    for (let i = 0; i < row.length; i++) if (row[i] > max) max = row[i];
    const exps = row.map((v) => Math.exp(v - max));
    let sum = 0;
    for (let i = 0; i < exps.length; i++) sum += exps[i];
    return exps.map((v) => v / sum);
  });
}

/**
 * The four steps after Q, K and V exist:
 *   raw scores = Q Kᵀ
 *   scaled = raw / sqrt(d_k)
 *   weights = softmax(scaled)     each row sums to 1
 *   output = weights V
 */
export function selfAttention(X, Wq, Wk, Wv) {
  const Q = matmul(X, Wq);
  const K = matmul(X, Wk);
  const V = matmul(X, Wv);
  const dk = K[0].length;
  const scale = Math.sqrt(dk);
  const raw = matmul(Q, transpose(K));
  const scaled = raw.map((row) => row.map((v) => v / scale));
  const weights = softmaxRows(scaled);
  const output = matmul(weights, V);
  return { Q, K, V, dk, scale, raw, scaled, weights, output };
}

/** Add `delta` to one scaled score, then share that row out again. */
export function nudgeScores(scaled, row, col, delta) {
  const next = scaled.map((r) => r.slice());
  next[row][col] += delta;
  return { scaled: next, weights: softmaxRows(next) };
}

export function maxAbsDiff(A, B) {
  let m = 0;
  for (let i = 0; i < A.length; i++) {
    const ar = A[i];
    const br = B[i];
    for (let j = 0; j < ar.length; j++) {
      const d = Math.abs(ar[j] - br[j]);
      if (d > m) m = d;
    }
  }
  return m;
}

export function permuteRows(M, order) {
  return order.map((i) => M[i].slice());
}

/** One-decimal percentages that add up to exactly 100. */
export function percents(weights) {
  const scale = 1000;
  const raw = weights.map((w) => w * scale);
  const base = raw.map((x) => Math.floor(x + 1e-9));
  let used = 0;
  for (let i = 0; i < base.length; i++) used += base[i];
  let rem = Math.round(scale - used);
  const ranked = raw.map((x, i) => ({ i, frac: x - Math.floor(x + 1e-9) }));
  if (rem > 0) {
    ranked.sort((a, b) => b.frac - a.frac || a.i - b.i);
    for (let k = 0; k < rem; k++) base[ranked[k].i] += 1;
  } else if (rem < 0) {
    ranked.sort((a, b) => a.frac - b.frac || a.i - b.i);
    for (let k = 0; k < -rem; k++) base[ranked[k].i] -= 1;
  }
  return base.map((t) => t / 10);
}

export function rowSumError(weights) {
  let m = 0;
  for (let i = 0; i < weights.length; i++) {
    let s = 0;
    const row = weights[i];
    for (let j = 0; j < row.length; j++) s += row[j];
    const d = Math.abs(s - 1);
    if (d > m) m = d;
  }
  return m;
}

/** Paper formula, Vaswani et al. 2017 §3.5. Even dims are sin, odd dims are cos. */
export function peMatrix(nPos, dModel) {
  if (dModel % 2 !== 0) throw new Error("d_model must be even");
  const pe = Array.from({ length: nPos }, () => new Array(dModel).fill(0));
  const half = dModel / 2;
  for (let pos = 0; pos < nPos; pos++) {
    const row = pe[pos];
    for (let i = 0; i < half; i++) {
      const ang = pos / 10000 ** ((2 * i) / dModel);
      row[2 * i] = Math.sin(ang);
      row[2 * i + 1] = Math.cos(ang);
    }
  }
  return pe;
}

/** Sines in the first half of the columns, cosines in the second. Display only. */
export function groupSinCos(pe) {
  const d = pe[0].length;
  const half = d / 2;
  return pe.map((row) => {
    const out = new Array(d);
    for (let i = 0; i < half; i++) {
      out[i] = row[2 * i];
      out[half + i] = row[2 * i + 1];
    }
    return out;
  });
}

/** Map a column in the grouped view back to the real dimension index. */
export function groupedColumnToDim(col, dModel) {
  const half = dModel / 2;
  if (col < half) return col * 2;
  return (col - half) * 2 + 1;
}

/**
 * PE(pos+k) is a fixed rotation of PE(pos) inside each sin/cos pair.
 * The matrix depends on k and the pair's frequency, not on pos.
 *
 *   [ sin(pos+k) ]   [  cos θ   sin θ ] [ sin(pos) ]
 *   [ cos(pos+k) ] = [ −sin θ   cos θ ] [ cos(pos) ]
 *
 *   θ = k / 10000^(2i/d)
 */
export function rotationForPair(k, pairIndex, dModel) {
  const theta = k / 10000 ** ((2 * pairIndex) / dModel);
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  return {
    theta,
    matrix: [
      [c, s],
      [-s, c],
    ],
  };
}

export function apply2(matrix, vector) {
  return [
    matrix[0][0] * vector[0] + matrix[0][1] * vector[1],
    matrix[1][0] * vector[0] + matrix[1][1] * vector[1],
  ];
}

/** Positions per full turn of pair i. Wavelength = 2π × 10000^(2i/d). */
export function wavelength(pairIndex, dModel) {
  return 2 * Math.PI * 10000 ** ((2 * pairIndex) / dModel);
}

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function hashString(text) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function normal(rng) {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** Seeded toy vectors for a sentence that is not the hand-set example. */
export function seededToy(tokenCount, seed, d = 4) {
  const rng = mulberry32(seed);
  const X = Array.from({ length: tokenCount }, () =>
    Array.from({ length: d }, () => normal(rng) * 0.85),
  );
  const makeW = () =>
    Array.from({ length: d }, () => Array.from({ length: d }, () => normal(rng) * 0.55));
  return { X, Wq: makeW(), Wk: makeW(), Wv: makeW() };
}

export function tokenize(text) {
  return text.match(/[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?/g) || [];
}

export function isRiverSentence(text) {
  const words = tokenize(text).map((w) => w.toLowerCase());
  const canon = HAND_WORDS.map((w) => w.toLowerCase());
  if (words.length !== canon.length) return false;
  return words.every((w, i) => w === canon[i]);
}

export function mixStops(stops, t) {
  const x = Math.min(1, Math.max(0, t));
  let i = 0;
  while (i < stops.length - 2 && x > stops[i + 1][0]) i += 1;
  const [t0, c0] = stops[i];
  const [t1, c1] = stops[i + 1];
  const u = t1 === t0 ? 0 : (x - t0) / (t1 - t0);
  return c0.map((c, k) => Math.round(c + (c1[k] - c) * u));
}

export function attnRgb(t) {
  return mixStops(ATTN_STOPS, t);
}

export function divergingRgb(value) {
  const cyan = [0x38, 0xbd, 0xf8];
  const mid = [0xf4, 0xf1, 0xea];
  const gold = [0xf5, 0xb9, 0x42];
  const t = Math.min(1, Math.max(0, (value + 1) / 2));
  const mix = (a, b, u) => a.map((c, i) => Math.round(c + (b[i] - c) * u));
  return t < 0.5 ? mix(cyan, mid, t / 0.5) : mix(mid, gold, (t - 0.5) / 0.5);
}

export function relativeLuminance(rgb) {
  const lin = (c) => {
    const x = c / 255;
    return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2]);
}

export function inkFor(rgb) {
  return relativeLuminance(rgb) > 0.45 ? "#0A0D14" : "#F4F1EA";
}

export function rgbCss(rgb) {
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

export function formatNum(value, digits = 2) {
  if (!Number.isFinite(value)) return "—";
  const a = Math.abs(value);
  if (a !== 0 && (a < 0.001 || a >= 10000)) return value.toExponential(2);
  return value.toFixed(digits);
}

export function formatTiny(value) {
  if (!Number.isFinite(value)) return "—";
  if (value === 0) return "0";
  if (value < 1e-9) return "< 0.000000001";
  return value.toExponential(2);
}
