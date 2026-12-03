import { DOG } from "./dog-data.js";
import {
  apply2,
  attnRgb,
  divergingRgb,
  formatNum,
  formatTiny,
  groupSinCos,
  groupedColumnToDim,
  inkFor,
  maxAbsDiff,
  peMatrix,
  rgbCss,
  rotationForPair,
  selfAttention,
  wavelength,
} from "./math.js";

const PAPER_D = 512;
const PAIRS = [0, 16, 32, 64, 96, 128, 192, 255];
const WORD_COLOUR = { dog: "#F5B942", bites: "#38BDF8", man: "#34D399" };

const geom = {
  n: 48,
  d: 64,
  cell: 7,
  order: "interleaved",
  pe: null,
  hover: null,
  snap: null,
  dpr: 1,
  ctx: null,
};

const canvas = document.getElementById("pe-heat");

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

function formatAngle(radians) {
  const degrees = (radians * 180) / Math.PI;
  if (Math.abs(degrees) < 0.05) return `${degrees.toExponential(2)}°`;
  return `${degrees.toFixed(2)}°`;
}

function cellSize(width) {
  if (width >= 512) return 2;
  if (width >= 128) return 4;
  if (width >= 64) return 7;
  return 12;
}

function dimOfColumn(col) {
  return geom.order === "grouped" ? groupedColumnToDim(col, geom.d) : col;
}

function columnOfDim(dim) {
  if (geom.order !== "grouped") return dim;
  const pair = Math.floor(dim / 2);
  return dim % 2 === 0 ? pair : geom.d / 2 + pair;
}

function describe(pos, dim) {
  if (!Number.isInteger(pos) || !Number.isInteger(dim)) return "Type a whole number.";
  if (pos < 0 || dim < 0 || dim >= geom.d || pos >= geom.n) {
    return "That cell is outside the heatmap. Raise the position slider, or pick a dimension below the width.";
  }
  const value = geom.pe[pos][dim];
  const pair = Math.floor(dim / 2);
  const kind = dim % 2 === 0 ? "sine" : "cosine";
  return `Position ${pos}, dimension ${dim} (${kind}, pair ${pair}). Value ${value.toFixed(4)}. It is drawn in column ${columnOfDim(dim)}.`;
}

function drawCrosshair() {
  const ctx = geom.ctx;
  if (!ctx || !geom.snap) return;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.putImageData(geom.snap, 0, 0);
  if (!geom.hover) return;
  ctx.setTransform(geom.dpr, 0, 0, geom.dpr, 0, 0);
  ctx.strokeStyle = "#F5B942";
  ctx.lineWidth = Math.max(1, 2 / geom.cell);
  const { row, col } = geom.hover;
  ctx.strokeRect(col * geom.cell + 0.5, row * geom.cell + 0.5, Math.max(geom.cell - 1, 1), Math.max(geom.cell - 1, 1));
}

function drawHeat() {
  const d = Number(document.getElementById("width").value);
  const n = Number(document.getElementById("npos").value);
  const grouped = document.getElementById("order-grouped").getAttribute("aria-pressed") === "true";
  const pe = peMatrix(n, d);
  const shown = grouped ? groupSinCos(pe) : pe;
  const cell = cellSize(d);
  const cssW = d * cell;
  const cssH = n * cell;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.style.width = `${cssW}px`;
  canvas.style.height = `${cssH}px`;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  for (let row = 0; row < n; row += 1) {
    for (let col = 0; col < d; col += 1) {
      ctx.fillStyle = rgbCss(divergingRgb(shown[row][col]));
      ctx.fillRect(col * cell, row * cell, cell + 0.2, cell + 0.2);
    }
  }
  geom.n = n;
  geom.d = d;
  geom.cell = cell;
  geom.order = grouped ? "grouped" : "interleaved";
  geom.pe = pe;
  geom.dpr = dpr;
  geom.ctx = ctx;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  geom.snap = ctx.getImageData(0, 0, canvas.width, canvas.height);
  canvas.setAttribute(
    "aria-label",
    `Positional encoding heatmap, ${n} positions by ${d} dimensions, ${geom.order === "grouped" ? "sines then cosines" : "interleaved sin and cos"}. Cyan is negative, gold is positive.`,
  );
  document.getElementById("formula-note").textContent = `This heatmap uses d = ${d}. The clocks and the rotation panel stay at d = 512, the width in the paper. It is the same recipe: a wider vector means more hands, and the slow hands get slower.`;
  document.getElementById("read-dim").max = String(d - 1);
  document.getElementById("read-pos").max = String(n - 1);
  if (geom.hover && (geom.hover.row >= n || geom.hover.col >= d)) geom.hover = null;
  drawCrosshair();
  const pos = Number(document.getElementById("read-pos").value);
  const dim = Number(document.getElementById("read-dim").value);
  document.getElementById("heat-readout").textContent = describe(pos, dim);
}

function setOrder(grouped) {
  document.getElementById("order-grouped").setAttribute("aria-pressed", grouped ? "true" : "false");
  document.getElementById("order-interleaved").setAttribute("aria-pressed", grouped ? "false" : "true");
  document.getElementById("order-grouped").classList.toggle("is-on", grouped);
  document.getElementById("order-interleaved").classList.toggle("is-on", !grouped);
  drawHeat();
}

function pairLabel(index) {
  if (index === 0) return "dims 0–1";
  if (index === 255) return "dims 510–511";
  return `dims ${2 * index}–${2 * index + 1}`;
}

function dialSvg(angle, label) {
  const ticks = [];
  for (let mark = 0; mark < 12; mark += 1) {
    const a = (mark * Math.PI) / 6;
    ticks.push(
      `<line x1="${100 + Math.sin(a) * 62}" y1="${100 - Math.cos(a) * 62}" x2="${100 + Math.sin(a) * 70}" y2="${100 - Math.cos(a) * 70}" stroke="#8B97A8" stroke-width="2"/>`,
    );
  }
  const tipX = 100 + 60 * Math.sin(angle);
  const tipY = 100 - 60 * Math.cos(angle);
  const sinX = 100 + 60 * Math.sin(angle);
  const cosY = 100 - 60 * Math.cos(angle);
  return `<svg viewBox="0 0 200 200" role="img" aria-label="${escapeHtml(label)}">
    <circle cx="100" cy="100" r="70" fill="#07090E" stroke="#F4F1EA" stroke-width="2"/>
    ${ticks.join("")}
    <line x1="100" y1="100" x2="${sinX.toFixed(1)}" y2="100" stroke="#38BDF8" stroke-width="5"/>
    <line x1="100" y1="100" x2="100" y2="${cosY.toFixed(1)}" stroke="#34D399" stroke-width="5"/>
    <line x1="100" y1="100" x2="${tipX.toFixed(1)}" y2="${tipY.toFixed(1)}" stroke="#F5B942" stroke-width="5" stroke-linecap="round"/>
    <circle cx="${tipX.toFixed(1)}" cy="${tipY.toFixed(1)}" r="5" fill="#F5B942"/>
  </svg>`;
}

function drawClocks() {
  const pos = Number(document.getElementById("clock-pos").value);
  document.getElementById("clock-pos-value").textContent = String(pos);
  document.getElementById("clocks").innerHTML = PAIRS.map((pair) => {
    const angle = pos / 10000 ** ((2 * pair) / PAPER_D);
    const turns = wavelength(pair, PAPER_D);
    const speed = turns < 100
      ? `about ${turns.toFixed(1)} positions per turn`
      : `about ${Math.round(turns).toLocaleString("en-GB")} positions per turn`;
    const sin = Math.sin(angle);
    const cos = Math.cos(angle);
    const label = `${pairLabel(pair)}, position ${pos}, sine ${sin.toFixed(3)}, cosine ${cos.toFixed(3)}`;
    return `<article class="dial">
      ${dialSvg(angle, label)}
      <h3>${pairLabel(pair)}</h3>
      <p>${speed}</p>
      <p class="mono">sin ${sin.toFixed(2)} · cos ${cos.toFixed(2)}</p>
    </article>`;
  }).join("");
}

function drawRotation() {
  const pair = Number(document.getElementById("pair").value);
  const pos = Number(document.getElementById("rot-pos").value);
  const k = Number(document.getElementById("rot-k").value);
  document.getElementById("rot-pos-value").textContent = String(pos);
  document.getElementById("rot-k-value").textContent = String(k);
  const { theta, matrix } = rotationForPair(k, pair, PAPER_D);
  const angle = pos / 10000 ** ((2 * pair) / PAPER_D);
  const entry = (value) => (Math.abs(value) < 0.0001 ? value.toExponential(2) : value.toFixed(4));
  document.getElementById("rot-dials").innerHTML = `
    <article class="dial">
      ${dialSvg(angle, `Hand at position ${pos}`)}
      <h3>Position ${pos}</h3>
      <p>sin ${Math.sin(angle).toFixed(3)} · cos ${Math.cos(angle).toFixed(3)}</p>
    </article>
    <article class="dial">
      ${dialSvg(angle + theta, `Hand at position ${pos + k}`)}
      <h3>Position ${pos + k}</h3>
      <p>sin ${Math.sin(angle + theta).toFixed(3)} · cos ${Math.cos(angle + theta).toFixed(3)}</p>
    </article>`;
  document.getElementById("rot-matrix").innerHTML = `
    <div class="matrix" role="group" aria-label="Rotation matrix, same at every position">
      <span>${entry(matrix[0][0])}</span><span>${entry(matrix[0][1])}</span>
      <span>${entry(matrix[1][0])}</span><span>${entry(matrix[1][1])}</span>
    </div>
    <p class="small">Top row: cos θ, sin θ. Bottom row: −sin θ, cos θ. θ = ${formatAngle(theta)}. Position is not in this matrix.</p>`;

  const pe = peMatrix(pos + k + 1, PAPER_D);
  const predicted = apply2(matrix, [pe[pos][2 * pair], pe[pos][2 * pair + 1]]);
  const actual = [pe[pos + k][2 * pair], pe[pos + k][2 * pair + 1]];
  const miss = Math.max(Math.abs(predicted[0] - actual[0]), Math.abs(predicted[1] - actual[1]));
  const atZero = rotationForPair(k, pair, PAPER_D).theta;
  document.getElementById("rot-check").textContent = `Check: stepping ${k} places turns this hand by ${formatAngle(theta)} here, and by ${formatAngle(atZero)} from position 0. Same turn. Applying the matrix to PE(${pos}) misses PE(${pos + k}) by ${formatTiny(miss)}.`;
}

let positionOn = false;

function vectorsFor(words, withPosition) {
  const pe = peMatrix(words.length, 16);
  return words.map((word, pos) => DOG.E[word].map((value, dim) => value + (withPosition ? pe[pos][dim] : 0)));
}

function runSentence(words, withPosition) {
  return selfAttention(vectorsFor(words, withPosition), DOG.Wq, DOG.Wk, DOG.Wv);
}

const OFF = {
  dog: runSentence(["dog", "bites", "man"], false),
  man: runSentence(["man", "bites", "dog"], false),
};
const ON = {
  dog: runSentence(["dog", "bites", "man"], true),
  man: runSentence(["man", "bites", "dog"], true),
};

const colourScale = Math.max(
  ...[OFF, ON].flatMap((mode) => [mode.dog, mode.man].flatMap((result) => result.output.flat().map((value) => Math.abs(value)))),
);

function strip(vec) {
  return `<span class="strip-row" aria-hidden="true">${vec.map((value) => `<span class="strip-cell" style="background:${rgbCss(divergingRgb(value / colourScale))}"></span>`).join("")}</span>`;
}

function mini(weights) {
  return `<div class="mini-heat" aria-hidden="true">${weights.flat().map((weight) => {
    const rgb = attnRgb(weight);
    return `<span style="background:${rgbCss(rgb)};color:${inkFor(rgb)}">${weight.toFixed(2)}</span>`;
  }).join("")}</div>`;
}

function numbers(vec) {
  return vec.map((value) => formatNum(value, 2)).join(", ");
}

function drawDog() {
  document.getElementById("pos-off").classList.toggle("is-on", !positionOn);
  document.getElementById("pos-on").classList.toggle("is-on", positionOn);
  document.getElementById("pos-off").setAttribute("aria-pressed", positionOn ? "false" : "true");
  document.getElementById("pos-on").setAttribute("aria-pressed", positionOn ? "true" : "false");
  const mode = positionOn ? ON : OFF;
  const cards = [
    ["dog bites man", ["dog", "bites", "man"], mode.dog],
    ["man bites dog", ["man", "bites", "dog"], mode.man],
  ];
  document.getElementById("dog").innerHTML = cards.map(([title, words, result]) => `
    <article class="panel" style="box-shadow:none">
      <h3>“${title}”</h3>
      ${words.map((word, index) => `
        <div class="token-line">
          <span class="swatch" style="background:${WORD_COLOUR[word]}"></span>
          <strong style="color:${WORD_COLOUR[word]}; min-width:4.2rem">${word}</strong>
          ${strip(result.output[index])}
        </div>
        <p class="visually-hidden">${word} output: ${numbers(result.output[index])}</p>
      `).join("")}
      <p class="small muted">Attention, row asks, column answers.</p>
      ${mini(result.weights)}
    </article>
  `).join("");

  const offGap = maxAbsDiff([OFF.dog.output[0]], [OFF.man.output[2]]);
  const onGap = maxAbsDiff([ON.dog.output[0]], [ON.man.output[2]]);
  const bitesOff = maxAbsDiff([OFF.dog.output[1]], [OFF.man.output[1]]);
  document.getElementById("dog-note").textContent = positionOn
    ? `Position is on. Dog’s output differs between the two sentences by ${formatNum(onGap, 3)}. With position off, that same gap is ${formatTiny(offGap)}: the strips only swap. “bites” stays in the middle, and without position its vector matches too (gap ${formatTiny(bitesOff)}).`
    : `Position is off. Dog’s output differs between the two sentences by ${formatTiny(offGap)}. The three strips have swapped places and nothing else. Turn position on and dog’s gap jumps to ${formatNum(onGap, 3)}. Order starts to matter.`;
}

canvas.addEventListener("pointermove", (event) => {
  const rect = canvas.getBoundingClientRect();
  const col = Math.floor((event.clientX - rect.left) / geom.cell);
  const row = Math.floor((event.clientY - rect.top) / geom.cell);
  if (row < 0 || col < 0 || row >= geom.n || col >= geom.d) return;
  geom.hover = { row, col };
  drawCrosshair();
  const dim = dimOfColumn(col);
  document.getElementById("read-pos").value = String(row);
  document.getElementById("read-dim").value = String(dim);
  document.getElementById("heat-readout").textContent = describe(row, dim);
});

function readFromFields() {
  const pos = Number(document.getElementById("read-pos").value);
  const dim = Number(document.getElementById("read-dim").value);
  document.getElementById("heat-readout").textContent = describe(pos, dim);
  if (pos >= 0 && pos < geom.n && dim >= 0 && dim < geom.d) {
    geom.hover = { row: pos, col: columnOfDim(dim) };
    drawCrosshair();
  }
}

document.getElementById("read-pos").addEventListener("input", readFromFields);
document.getElementById("read-dim").addEventListener("input", readFromFields);
document.getElementById("width").addEventListener("change", drawHeat);
document.getElementById("npos").addEventListener("input", () => {
  document.getElementById("npos-value").textContent = document.getElementById("npos").value;
  drawHeat();
});
document.getElementById("order-interleaved").addEventListener("click", () => setOrder(false));
document.getElementById("order-grouped").addEventListener("click", () => setOrder(true));
document.getElementById("clock-pos").addEventListener("input", drawClocks);
document.getElementById("pair").addEventListener("change", drawRotation);
document.getElementById("rot-pos").addEventListener("input", drawRotation);
document.getElementById("rot-k").addEventListener("input", drawRotation);
document.getElementById("pos-off").addEventListener("click", () => {
  positionOn = false;
  drawDog();
});
document.getElementById("pos-on").addEventListener("click", () => {
  positionOn = true;
  drawDog();
});

drawHeat();
drawClocks();
drawRotation();
drawDog();
