import {
  HAND_WORDS,
  HAND_WK,
  HAND_WQ,
  HAND_WV,
  HAND_X,
  percents,
  selfAttention,
} from "./math.js";

const result = selfAttention(HAND_X, HAND_WQ, HAND_WK, HAND_WV);
const bank = HAND_WORDS.indexOf("bank");
const shares = percents(result.weights[bank]);
const river = HAND_WORDS.lastIndexOf("river");

const pct = document.getElementById("bank-pct");
if (pct) pct.textContent = `${shares[river].toFixed(1)}%`;

const host = document.getElementById("preview-bars");
if (host) {
  host.hidden = false;
  const items = HAND_WORDS.map((word, i) => {
    const width = shares[i].toFixed(1);
    const target = i === river ? " target" : "";
    return `<div class="token-line"><span class="bar-name">${word}</span><span class="track" style="flex:1"><span class="fill${target}" style="width:${width}%"></span></span><span class="pct">${width}%</span></div>`;
  });
  host.innerHTML = items.join("");
}
