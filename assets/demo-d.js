(function () {
  const presets = [
    { id: "noun", sentence: "bank", layer: 7, head: 10, token: "the", label: "the → noun" },
    { id: "near", sentence: "bank", layer: 6, head: 9, token: "river", label: "nearby words" },
    { id: "slack", sentence: "bank", layer: 5, head: 1, token: "bank", label: "mostly [SEP]" },
    { id: "animal", sentence: "it", layer: 3, head: 10, token: "it", label: "it → animal" },
  ];

  const title = document.getElementById("sentence-title");
  const presetEl = document.getElementById("presets");
  const tokenEl = document.getElementById("tokens");
  const heatEl = document.getElementById("heat");
  const barsEl = document.getElementById("bars");
  const readout = document.getElementById("readout");
  const layer = document.getElementById("layer");
  const head = document.getElementById("head");
  const layerOut = document.getElementById("layer-out");
  const headOut = document.getElementById("head-out");

  let data = null;
  let sentenceId = "bank";
  let tokenIndex = 0;

  function color(t) {
    const a = [10, 13, 20];
    const b = [56, 189, 248];
    const c = [245, 185, 66];
    const mix = (p, q, u) => p.map((v, i) => Math.round(v + (q[i] - v) * u));
    const rgb = t < 0.45 ? mix(a, b, t / 0.45) : mix(b, c, (t - 0.45) / 0.55);
    return `rgb(${rgb.join(",")})`;
  }

  function sentence() {
    return data.sentences.find((s) => s.id === sentenceId);
  }

  function matrix() {
    return sentence().weights[Number(layer.value)][Number(head.value)];
  }

  function draw() {
    const s = sentence();
    const tokens = s.tokens;
    const grid = matrix();
    title.textContent = s.text;
    layerOut.textContent = layer.value;
    headOut.textContent = head.value;
    if (tokenIndex >= tokens.length) tokenIndex = 0;

    tokenEl.replaceChildren();
    tokens.forEach((tok, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = tok;
      btn.setAttribute("aria-pressed", i === tokenIndex ? "true" : "false");
      btn.addEventListener("click", () => {
        tokenIndex = i;
        draw();
      });
      tokenEl.appendChild(btn);
    });

    const row = grid[tokenIndex];
    const peak = row.indexOf(Math.max(...row));
    heatEl.style.gridTemplateColumns = `64px repeat(${tokens.length}, 28px)`;
    heatEl.replaceChildren();
    heatEl.appendChild(document.createElement("span"));
    tokens.forEach((tok) => {
      const lab = document.createElement("span");
      lab.className = "col";
      lab.textContent = tok;
      heatEl.appendChild(lab);
    });
    tokens.forEach((tok, i) => {
      const lab = document.createElement("button");
      lab.type = "button";
      lab.className = "rowlab";
      lab.textContent = tok;
      lab.addEventListener("click", () => {
        tokenIndex = i;
        draw();
      });
      heatEl.appendChild(lab);
      tokens.forEach((other, j) => {
        const cell = document.createElement("button");
        cell.type = "button";
        const t = grid[i][j];
        cell.style.background = color(Math.min(1, t));
        cell.style.outline = i === tokenIndex && j === peak ? "2px solid #34D399" : "";
        cell.setAttribute("aria-label", `${tok} to ${other}`);
        cell.addEventListener("click", () => {
          tokenIndex = i;
          draw();
        });
        heatEl.appendChild(cell);
      });
    });

    readout.replaceChildren();
    const who = document.createElement("strong");
    who.textContent = tokens[tokenIndex];
    const where = document.createElement("strong");
    where.className = "peak";
    where.id = "peak";
    where.textContent = tokens[peak];
    readout.append(
      "Layer ",
      layer.value,
      ", head ",
      head.value,
      ". ",
      who,
      " puts ",
      String(Math.round(row[peak] * 100)),
      "% on ",
      where,
      "."
    );

    const ranked = tokens.map((tok, j) => ({ tok, w: row[j] })).sort((a, b) => b.w - a.w).slice(0, 6);
    barsEl.replaceChildren();
    ranked.forEach(({ tok, w }) => {
      const line = document.createElement("div");
      line.className = "bar-row";
      const name = document.createElement("span");
      name.textContent = tok;
      const track = document.createElement("div");
      track.className = "track";
      const fill = document.createElement("span");
      fill.style.width = `${Math.max(2, w * 100)}%`;
      track.appendChild(fill);
      const pct = document.createElement("span");
      pct.textContent = `${Math.round(w * 100)}%`;
      line.append(name, track, pct);
      barsEl.appendChild(line);
    });
  }

  function applyPreset(p) {
    sentenceId = p.sentence;
    layer.value = String(p.layer);
    head.value = String(p.head);
    const s = sentence();
    tokenIndex = s.tokens.indexOf(p.token);
    [...presetEl.children].forEach((btn) => {
      btn.setAttribute("aria-pressed", btn.dataset.id === p.id ? "true" : "false");
    });
    draw();
  }

  presets.forEach((p) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.id = p.id;
    btn.textContent = p.label;
    btn.setAttribute("aria-pressed", "false");
    btn.addEventListener("click", () => applyPreset(p));
    presetEl.appendChild(btn);
  });

  layer.addEventListener("input", () => {
    [...presetEl.children].forEach((btn) => btn.setAttribute("aria-pressed", "false"));
    draw();
  });
  head.addEventListener("input", () => {
    [...presetEl.children].forEach((btn) => btn.setAttribute("aria-pressed", "false"));
    draw();
  });

  fetch("data/bert-attention.json")
    .then((r) => r.json())
    .then((doc) => {
      data = doc;
      applyPreset(presets[0]);
    })
    .catch(() => {
      title.textContent = "The head map did not load.";
    });
})();
