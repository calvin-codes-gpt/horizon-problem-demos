import {
  HAND_DIM_NAMES,
  HAND_WK,
  HAND_WQ,
  HAND_WV,
  HAND_WORDS,
  HAND_X,
  RIVER_SENTENCE,
  attnRgb,
  formatNum,
  formatTiny,
  hashString,
  inkFor,
  isRiverSentence,
  matmul,
  maxAbsDiff,
  nudgeScores,
  percents,
  rgbCss,
  rowSumError,
  seededToy,
  selfAttention,
  tokenize,
} from "./math.js";

const state = {
  tokens: [],
  order: [],
  handSet: true,
  Wq: HAND_WQ,
  Wk: HAND_WK,
  Wv: HAND_WV,
  dimNames: HAND_DIM_NAMES.slice(),
  queryId: 4,
  keyId: 8,
  nudge: 0,
  step: 1,
  seed: null,
};

const sentenceInput = document.getElementById("sentence");
const errorBox = document.getElementById("sentence-error");
const note = document.getElementById("sentence-note");
const live = document.getElementById("live");
const nudgeInput = document.getElementById("nudge");
const nudgeOut = document.getElementById("nudge-value");

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

function showError(message) {
  errorBox.hidden = false;
  errorBox.textContent = message;
}

function clearError() {
  errorBox.hidden = true;
  errorBox.textContent = "";
}

function occurrenceMap(tokens) {
  const totals = new Map();
  tokens.forEach((token) => {
    const key = token.text.toLowerCase();
    totals.set(key, (totals.get(key) || 0) + 1);
  });
  const running = new Map();
  const byId = new Map();
  tokens.forEach((token) => {
    const key = token.text.toLowerCase();
    const n = (running.get(key) || 0) + 1;
    running.set(key, n);
    byId.set(token.id, { n, total: totals.get(key), text: token.text });
  });
  return byId;
}

function labelFor(token, occurrences) {
  const info = occurrences.get(token.id);
  if (info.total > 1) return `${info.text} (${info.n})`;
  return info.text;
}

function loadSentence(text) {
  const words = tokenize(text);
  if (words.length < 2) {
    showError("Attention needs at least two words to compare.");
    return;
  }
  if (words.length > 12) {
    showError("Keep it to twelve words so the grid still fits on a phone.");
    return;
  }
  clearError();
  if (isRiverSentence(text)) {
    state.handSet = true;
    state.seed = null;
    state.tokens = HAND_WORDS.map((word, id) => ({ id, text: word, vec: HAND_X[id].slice() }));
    state.Wq = HAND_WQ;
    state.Wk = HAND_WK;
    state.Wv = HAND_WV;
    state.dimNames = HAND_DIM_NAMES.slice();
    state.queryId = HAND_WORDS.indexOf("bank");
    state.keyId = HAND_WORDS.lastIndexOf("river");
  } else {
    const seed = hashString(words.map((word) => word.toLowerCase()).join(" "));
    const toy = seededToy(words.length, seed, 4);
    state.handSet = false;
    state.seed = seed;
    state.tokens = words.map((word, id) => ({ id, text: word, vec: toy.X[id].slice() }));
    state.Wq = toy.Wq;
    state.Wk = toy.Wk;
    state.Wv = toy.Wv;
    state.dimNames = ["d0", "d1", "d2", "d3"];
    state.queryId = 0;
    state.keyId = 0;
  }
  state.order = state.tokens.map((token) => token.id);
  state.nudge = 0;
  nudgeInput.value = "0";
  if (!state.handSet) {
    const base = selfAttention(state.tokens.map((token) => token.vec), state.Wq, state.Wk, state.Wv);
    let best = 0;
    base.weights[0].forEach((weight, index) => {
      if (weight > base.weights[0][best]) best = index;
    });
    state.keyId = best;
  }
  render(true);
}

function rowsInOrder() {
  const tokens = state.order.map((id) => state.tokens.find((token) => token.id === id));
  return { tokens, X: tokens.map((token) => token.vec) };
}

function compute() {
  const { tokens, X } = rowsInOrder();
  const base = selfAttention(X, state.Wq, state.Wk, state.Wv);
  const qPos = tokens.findIndex((token) => token.id === state.queryId);
  const kPos = tokens.findIndex((token) => token.id === state.keyId);
  const nudged = state.nudge === 0 ? { scaled: base.scaled, weights: base.weights } : nudgeScores(base.scaled, qPos, kPos, state.nudge);
  const output = state.nudge === 0 ? base.output : matmul(nudged.weights, base.V);
  const original = selfAttention(state.tokens.map((token) => token.vec), state.Wq, state.Wk, state.Wv);
  const expected = tokens.map((token) => original.output[token.id]);
  const gap = maxAbsDiff(base.output, expected);
  return { tokens, base, scaled: nudged.scaled, weights: nudged.weights, output, qPos, kPos, gap };
}

function stepProse(view) {
  const asker = labelFor(view.tokens[view.qPos], occurrenceMap(state.tokens));
  const dk = view.base.dk;
  const scale = view.base.scale;
  if (state.step === 1) {
    return `Compare. Each word is a short list of numbers. Three matrices turn that list into a query (“what I am looking for”), a key (“what I offer”) and a value (“what I pass on”). The score is a dot product: multiply matching slots and add them up. This row is ${asker} looking at everyone.`;
  }
  if (state.step === 2) {
    return `Scale. Dot products grow just because the lists are long. The paper divides by the square root of dₖ, the width of each key. Here dₖ is ${dk}, so every score is divided by ${formatNum(scale, 3)}. The slider, if you have moved it, is added after this division.`;
  }
  if (state.step === 3) {
    return `Share. Softmax exponentiates the scaled scores, so they are all positive, then divides by the row’s total. ${asker} now holds a budget. It adds up to 1. There is no way to attend hard to everyone: more for one word is less for the others.`;
  }
  const names = state.dimNames.map((name, index) => `${name} ${formatNum(view.output[view.qPos][index], 2)}`).join(", ");
  return `Blend. Multiply each value vector by its share and add them up. ${asker}’s new vector is ${names}. In the hand-set toy the value matrix is the identity, so a word’s value is its own vector. A custom sentence uses a seeded value matrix instead.`;
}

function renderTable(view) {
  const occurrences = occurrenceMap(state.tokens);
  const headers = ["Word", "Raw score", "Scaled", "Weight", "Share"];
  const head = headers.map((label, index) => {
    const mark = (index === state.step) ? " class=\"on\"" : "";
    return `<th${mark}>${label}</th>`;
  }).join("");
  const shares = percents(view.weights[view.qPos]);
  const body = view.tokens.map((token, index) => {
    const picked = index === view.kPos ? " class=\"picked\"" : "";
    const cells = [
      escapeHtml(labelFor(token, occurrences)),
      formatNum(view.base.raw[view.qPos][index], 2),
      formatNum(view.scaled[view.qPos][index], 2),
      formatNum(view.weights[view.qPos][index], 2),
      `${shares[index].toFixed(1)}%`,
    ];
    return `<tr${picked}>${cells.map((cell, cellIndex) => `<td${cellIndex === state.step ? " class=\"on\"" : ""}>${cell}</td>`).join("")}</tr>`;
  }).join("");
  document.getElementById("step-table").innerHTML = `<thead><tr>${head}</tr></thead><tbody>${body}</tbody>`;
}

function renderHeat(view) {
  const occurrences = occurrenceMap(state.tokens);
  const n = view.tokens.length;
  const host = document.getElementById("heat");
  host.style.gridTemplateColumns = `4.8rem repeat(${n}, max-content)`;
  const parts = ["<span class=\"corner\"></span>"];
  view.tokens.forEach((token, index) => {
    const name = escapeHtml(labelFor(token, occurrences));
    const pressed = token.id === state.keyId ? "true" : "false";
    parts.push(`<button type="button" class="colhead" data-key-id="${token.id}" aria-pressed="${pressed}">${name}</button>`);
  });
  view.tokens.forEach((rowToken, row) => {
    const rowName = escapeHtml(labelFor(rowToken, occurrences));
    const rowPressed = rowToken.id === state.queryId ? "true" : "false";
    parts.push(`<button type="button" class="rowhead" data-query-id="${rowToken.id}" aria-pressed="${rowPressed}">${rowName}</button>`);
    view.tokens.forEach((colToken, col) => {
      const weight = view.weights[row][col];
      const rgb = attnRgb(weight);
      const colour = rgbCss(rgb);
      const ink = inkFor(rgb);
      const pressed = rowToken.id === state.queryId && colToken.id === state.keyId ? "true" : "false";
      const inCol = colToken.id === state.keyId ? " in-col" : "";
      const label = `${labelFor(rowToken, occurrences)} attending to ${labelFor(colToken, occurrences)}, weight ${weight.toFixed(2)}`;
      parts.push(
        `<button type="button" class="cell${inCol}" data-query-id="${rowToken.id}" data-key-id="${colToken.id}" aria-pressed="${pressed}" aria-label="${escapeHtml(label)}" style="background:${colour};color:${ink}">${weight.toFixed(2)}</button>`,
      );
    });
  });
  host.innerHTML = parts.join("");
  const signature = `${state.order.join(".")}:${state.queryId}-${state.keyId}`;
  if (signature !== renderHeat.last) {
    renderHeat.last = signature;
    const selected = host.querySelector('.cell[aria-pressed="true"]');
    const scroller = host.closest(".heat-scroll");
    if (selected && scroller) {
      const target = selected.offsetLeft - scroller.clientWidth / 2 + selected.offsetWidth / 2;
      scroller.scrollLeft = Math.max(0, target);
    }
  }
}

function renderBars(view) {
  const occurrences = occurrenceMap(state.tokens);
  const asker = labelFor(view.tokens[view.qPos], occurrences);
  const shares = percents(view.weights[view.qPos]);
  const shown = shares.reduce((sum, value) => sum + value, 0);
  document.getElementById("budget-intro").textContent = `${asker} is spending one budget. The gold bar is the score the slider is nudging.`;
  document.getElementById("bars").innerHTML = view.tokens.map((token, index) => {
    const name = escapeHtml(labelFor(token, occurrences));
    const width = shares[index].toFixed(1);
    const target = token.id === state.keyId ? " target" : "";
    return `<li><span class="bar-name">${name}</span><span class="track"><span class="fill${target}" style="width:${width}%"></span></span><span class="pct">${width}%</span></li>`;
  }).join("");
  document.getElementById("budget-total").textContent = `These shares add up to ${shown.toFixed(1)}%. The exact row sum, before rounding for the labels, is ${view.weights[view.qPos].reduce((a, b) => a + b, 0).toFixed(6)}.`;
  const target = labelFor(view.tokens[view.kPos], occurrences);
  document.getElementById("nudge-pair").textContent = `The slider adds to the scaled score for ${asker} → ${target}.`;
}

function renderMatrices(view) {
  const occurrences = occurrenceMap(state.tokens);
  const names = state.dimNames;
  const table = (title, matrix) => {
    const head = names.map((name) => `<th>${escapeHtml(name)}</th>`).join("");
    const body = view.tokens.map((token, index) => {
      const cells = matrix[index].map((value) => `<td>${formatNum(value, 2)}</td>`).join("");
      return `<tr><td>${escapeHtml(labelFor(token, occurrences))}</td>${cells}</tr>`;
    }).join("");
    return `<h3>${title}</h3><div class="scroll-x"><table class="num-table"><thead><tr><th>Word</th>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
  };
  const note = state.handSet
    ? "Hand-set. Columns are water, place, motion and glue. The query matrix adds “place”, boosted by 1.5, into the slot that lines up with “water” in the key. Bank is mostly place. River is mostly water. That is the whole trick."
    : `Seeded toy. Seed ${state.seed}. Same sentence, same dice, every time. The four columns are just d0 to d3. They do not mean water or place.`;
  document.getElementById("matrices").innerHTML = `<p>${note}</p>${table("Word vectors", view.tokens.map((token) => token.vec))}${table("Queries Q", view.base.Q)}${table("Keys K", view.base.K)}${table("Values V", view.base.V)}`;
}

function render(announce) {
  const active = document.activeElement;
  const restore = active && active.dataset ? {
    query: active.dataset.queryId,
    key: active.dataset.keyId,
    kind: active.classList.contains("cell") ? "cell" : active.classList.contains("rowhead") ? "row" : active.classList.contains("colhead") ? "col" : "",
  } : null;
  const view = compute();
  const occurrences = occurrenceMap(state.tokens);
  document.getElementById("step-prose").textContent = stepProse(view);
  renderTable(view);
  renderHeat(view);
  renderBars(view);
  renderMatrices(view);
  const err = rowSumError(view.weights);
  document.getElementById("check").textContent = `Check: every softmax row sums to 1 (largest gap ${formatTiny(err)}). Scores are divided by √dₖ = √${view.base.dk} = ${formatNum(view.base.scale, 3)}.`;
  const moved = state.order.some((id, index) => id !== index);
  document.getElementById("restore").disabled = !moved;
  document.getElementById("equiv").textContent = moved
    ? `The words have moved. Compare this output with the original output, reordered to match the shuffle. Largest gap: ${formatTiny(view.gap)}. The slider is left out of this check, so you are seeing the layer itself. Without positions, shuffle the input and the output shuffles the same way.`
    : "The words are in their original order. Press “Shuffle the words”. The output rows should move with them, and the gap in the check should stay essentially zero.";
  if (state.handSet) {
    note.textContent = "Hand-set toy, the episode’s river sentence. Not a trained model. “bank” was wired to look for something watery.";
  } else {
    note.textContent = `Seeded toy for this sentence (seed ${state.seed}). Not a trained model. Type the river sentence to get the hand-set version back.`;
  }
  nudgeOut.textContent = Number(state.nudge).toFixed(1);
  document.querySelectorAll("[role=tab]").forEach((tab) => {
    const selected = Number(tab.id.slice(4)) === state.step;
    tab.setAttribute("aria-selected", selected ? "true" : "false");
    tab.classList.toggle("is-on", selected);
  });
  const panel = document.getElementById("step-panel");
  panel.setAttribute("aria-labelledby", `tab-${state.step}`);
  if (announce) {
    const asker = labelFor(view.tokens[view.qPos], occurrences);
    const best = view.weights[view.qPos].indexOf(Math.max(...view.weights[view.qPos]));
    const target = labelFor(view.tokens[best], occurrences);
    live.textContent = `${asker} attends most to ${target}, ${percents(view.weights[view.qPos])[best].toFixed(1)} percent.`;
  }
  if (!restore || !restore.kind) return;
  let next = null;
  if (restore.kind === "cell") {
    next = document.querySelector(`.cell[data-query-id="${restore.query}"][data-key-id="${restore.key}"]`);
  } else if (restore.kind === "row") {
    next = document.querySelector(`.rowhead[data-query-id="${restore.query}"]`);
  } else if (restore.kind === "col") {
    next = document.querySelector(`.colhead[data-key-id="${restore.key}"]`);
  }
  if (next) next.focus();
}

document.getElementById("sentence-form").addEventListener("submit", (event) => {
  event.preventDefault();
  loadSentence(sentenceInput.value);
});

document.getElementById("preset-river").addEventListener("click", () => {
  sentenceInput.value = RIVER_SENTENCE;
  loadSentence(RIVER_SENTENCE);
});

document.getElementById("shuffle").addEventListener("click", () => {
  const ids = state.order.slice();
  for (let i = ids.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [ids[i], ids[j]] = [ids[j], ids[i]];
  }
  if (ids.every((id, index) => id === state.order[index]) && ids.length > 1) {
    [ids[0], ids[1]] = [ids[1], ids[0]];
  }
  state.order = ids;
  render(true);
});

document.getElementById("restore").addEventListener("click", () => {
  state.order = state.tokens.map((token) => token.id);
  render(true);
});

nudgeInput.addEventListener("input", () => {
  state.nudge = Number(nudgeInput.value);
  render(false);
});

document.getElementById("heat").addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  if (button.dataset.queryId) state.queryId = Number(button.dataset.queryId);
  if (button.dataset.keyId) state.keyId = Number(button.dataset.keyId);
  render(true);
});

document.querySelector("[role=tablist]").addEventListener("click", (event) => {
  const tab = event.target.closest("[role=tab]");
  if (!tab) return;
  state.step = Number(tab.id.slice(4));
  render(false);
  tab.focus();
});

document.querySelector("[role=tablist]").addEventListener("keydown", (event) => {
  const tabs = [...document.querySelectorAll("[role=tab]")];
  const index = tabs.indexOf(document.activeElement);
  if (index < 0) return;
  let next = index;
  if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
  else if (event.key === "ArrowLeft") next = (index - 1 + tabs.length) % tabs.length;
  else return;
  event.preventDefault();
  tabs[next].click();
});

loadSentence(sentenceInput.value);
