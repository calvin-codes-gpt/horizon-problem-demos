(function () {
  const { attention, positionalEncoding, add } = window.Toy;
  const words = ["dog", "bites", "man"];
  const base = [
    [0.2, 1.2, 1.0, 0.6],
    [0.0, 0.4, 2.0, 0.6],
    [0.4, 1.8, 0.2, 0.4],
  ];
  const orderB = [2, 1, 0];
  const tintBtn = document.getElementById("tint");
  const stateEl = document.getElementById("tint-state");
  const diffEl = document.getElementById("diff");
  const vectorsEl = document.getElementById("vectors");
  const peEl = document.getElementById("pe");
  let tint = false;

  const pe = positionalEncoding(16, 8);
  peEl.style.gridTemplateColumns = `repeat(${pe[0].length}, 14px)`;
  pe.forEach((row) => {
    row.forEach((v) => {
      const cell = document.createElement("i");
      const t = (v + 1) / 2;
      const cyan = [56, 189, 248];
      const gold = [245, 185, 66];
      const obsidian = [10, 13, 20];
      const mix = (p, q, u) => p.map((x, i) => Math.round(x + (q[i] - x) * u));
      const rgb = t < 0.5 ? mix(cyan, obsidian, t / 0.5) : mix(obsidian, gold, (t - 0.5) / 0.5);
      cell.style.background = `rgb(${rgb.join(",")})`;
      peEl.appendChild(cell);
    });
  });

  function align(output) {
    const back = [];
    orderB.forEach((src, seat) => {
      back[src] = output[seat];
    });
    return back;
  }

  function maxDiff(a, b) {
    let m = 0;
    a.forEach((row, i) => {
      row.forEach((v, j) => {
        m = Math.max(m, Math.abs(v - b[i][j]));
      });
    });
    return m;
  }

  function run() {
    const pe4 = positionalEncoding(3, 4);
    const left = tint ? add(base, pe4) : base;
    const shuffled = orderB.map((i) => base[i]);
    const right = tint ? add(shuffled, pe4) : shuffled;
    const outA = attention(left).output;
    const outB = align(attention(right).output);
    const diff = maxDiff(outA, outB);
    diffEl.textContent = diff < 1e-9 ? "0" : diff.toFixed(2);
    const cap = document.createElement("small");
    cap.textContent = tint
      ? "Largest gap after lining the words back up."
      : "No gap. Shuffle the words and the answers shuffle with them.";
    diffEl.appendChild(cap);
    stateEl.textContent = tint
      ? "Tint on. The same words in different seats are no longer twins."
      : "Tint off. The layer cannot tell the sentences apart.";
    tintBtn.setAttribute("aria-pressed", tint ? "true" : "false");
    tintBtn.textContent = tint ? "Position tint is on" : "Add the position tint";

    vectorsEl.replaceChildren();
    words.forEach((word, i) => {
      const line = document.createElement("div");
      line.className = "vec";
      const name = document.createElement("span");
      name.textContent = word;
      const nums = document.createElement("span");
      if (word === "dog") nums.id = "dog-out";
      nums.textContent = outA[i].map((v) => v.toFixed(2)).join("  ");
      line.append(name, nums);
      vectorsEl.appendChild(line);
    });
  }

  tintBtn.addEventListener("click", () => {
    tint = !tint;
    run();
  });
  run();
})();
