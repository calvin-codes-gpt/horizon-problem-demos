/* Hand-set toy from the episode. Nothing here was trained. */
(function () {
  const WORDS = ["I", "arrived", "at", "the", "bank", "after", "crossing", "the", "river"];
  const X = [
    [0.0, 0.2, 0.4, 1.8],
    [0.0, 0.6, 2.0, 0.4],
    [0.0, 1.0, 0.4, 1.6],
    [0.0, 0.0, 0.0, 2.0],
    [0.6, 2.0, 0.0, 0.2],
    [0.0, 0.0, 0.6, 1.8],
    [0.8, 0.4, 2.0, 0.2],
    [0.0, 0.0, 0.0, 2.0],
    [2.4, 0.8, 0.0, 0.0],
  ];
  // Query side of "place" is wired to look for "water".
  const WQ = [
    [1, 0, 0, 0],
    [1.5, 0, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];

  function matmul(A, B) {
    const rows = A.length;
    const mid = B.length;
    const cols = B[0].length;
    const out = [];
    for (let i = 0; i < rows; i++) {
      const row = [];
      for (let j = 0; j < cols; j++) {
        let s = 0;
        for (let k = 0; k < mid; k++) s += A[i][k] * B[k][j];
        row.push(s);
      }
      out.push(row);
    }
    return out;
  }

  function transpose(A) {
    return A[0].map((_, j) => A.map((row) => row[j]));
  }

  function softmaxRows(S) {
    return S.map((row) => {
      const m = Math.max(...row);
      const e = row.map((v) => Math.exp(v - m));
      const z = e.reduce((a, b) => a + b, 0);
      return e.map((v) => v / z);
    });
  }

  function attention(X) {
    const Q = matmul(X, WQ);
    const K = X.map((row) => row.slice());
    const V = X.map((row) => row.slice());
    const scale = Math.sqrt(K[0].length);
    const scores = matmul(Q, transpose(K)).map((row) => row.map((v) => v / scale));
    const weights = softmaxRows(scores);
    return { weights, output: matmul(weights, V) };
  }

  function positionalEncoding(n, d) {
    const rows = [];
    for (let pos = 0; pos < n; pos++) {
      const row = [];
      for (let i = 0; i < d / 2; i++) {
        const div = Math.pow(10000, (2 * i) / d);
        row.push(Math.sin(pos / div), Math.cos(pos / div));
      }
      rows.push(row);
    }
    return rows;
  }

  function add(A, B) {
    return A.map((row, i) => row.map((v, j) => v + B[i][j]));
  }

  window.Toy = { WORDS, X, WQ, attention, positionalEncoding, add };
})();
