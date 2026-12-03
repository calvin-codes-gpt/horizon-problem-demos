(function () {
  const { WORDS, X, attention } = window.Toy;
  const { weights } = attention(X);
  const wordsEl = document.getElementById("words");
  const heatEl = document.getElementById("heat");
  const barsEl = document.getElementById("bars");
  const readout = document.getElementById("readout");
  let selected = WORDS.indexOf("bank");

  function color(t) {
    const a = [10, 13, 20];
    const b = [56, 189, 248];
    const c = [245, 185, 66];
    const mix = (p, q, u) => p.map((v, i) => Math.round(v + (q[i] - v) * u));
    const rgb = t < 0.45 ? mix(a, b, t / 0.45) : mix(b, c, (t - 0.45) / 0.55);
    return `rgb(${rgb.join(",")})`;
  }

  WORDS.forEach((word, i) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = word;
    btn.setAttribute("aria-pressed", i === selected ? "true" : "false");
    btn.addEventListener("click", () => {
      selected = i;
      draw();
    });
    wordsEl.appendChild(btn);
  });

  function draw() {
    [...wordsEl.children].forEach((btn, i) => {
      btn.setAttribute("aria-pressed", i === selected ? "true" : "false");
    });
    const row = weights[selected];
    const peak = row.indexOf(Math.max(...row));
    heatEl.style.gridTemplateColumns = `72px repeat(${WORDS.length}, 42px)`;
    heatEl.replaceChildren();
    const corner = document.createElement("span");
    corner.className = "col";
    heatEl.appendChild(corner);
    WORDS.forEach((word) => {
      const lab = document.createElement("span");
      lab.className = "col";
      lab.textContent = word;
      heatEl.appendChild(lab);
    });
    WORDS.forEach((word, i) => {
      const lab = document.createElement("button");
      lab.type = "button";
      lab.className = "rowlab";
      lab.textContent = word;
      lab.setAttribute("aria-pressed", i === selected ? "true" : "false");
      lab.addEventListener("click", () => {
        selected = i;
        draw();
      });
      heatEl.appendChild(lab);
      WORDS.forEach((other, j) => {
        const cell = document.createElement("button");
        cell.type = "button";
        const t = rowWeight(i, j);
        cell.textContent = i === selected ? String(Math.round(t * 100)) : "";
        cell.style.background = color(t);
        cell.style.color = t > 0.62 ? "#0A0D14" : "#F4F1EA";
        cell.style.outline = i === selected && j === peak ? "2px solid #F5B942" : "";
        cell.setAttribute("aria-label", `${word} attends to ${other}: ${Math.round(t * 100)} percent`);
        cell.addEventListener("click", () => {
          selected = i;
          draw();
        });
        heatEl.appendChild(cell);
      });
    });

    const ranked = WORDS.map((word, j) => ({ word, w: row[j] })).sort((a, b) => b.w - a.w);
    readout.innerHTML = "";
    const strong = document.createElement("strong");
    strong.textContent = WORDS[selected];
    readout.append(strong, ` puts ${Math.round(row[peak] * 100)}% of this row on `);
    const peakEl = document.createElement("strong");
    peakEl.className = "peak";
    peakEl.id = "peak";
    peakEl.textContent = WORDS[peak];
    readout.append(peakEl, ".");

    barsEl.replaceChildren();
    ranked.forEach(({ word, w }) => {
      const line = document.createElement("div");
      line.className = "bar-row";
      const name = document.createElement("span");
      name.textContent = word;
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

  function rowWeight(i, j) {
    return weights[i][j];
  }

  draw();
})();
