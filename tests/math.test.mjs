import assert from "node:assert/strict";
import test from "node:test";

import { DOG } from "../js/dog-data.js";
import {
  HAND_WORDS,
  HAND_WK,
  HAND_WQ,
  HAND_WV,
  HAND_X,
  apply2,
  groupSinCos,
  groupedColumnToDim,
  maxAbsDiff,
  nudgeScores,
  peMatrix,
  percents,
  permuteRows,
  rotationForPair,
  rowSumError,
  selfAttention,
  wavelength,
} from "../js/math.js";

test("softmax rows sum to 1 and the scale is sqrt(d_k)", () => {
  const result = selfAttention(HAND_X, HAND_WQ, HAND_WK, HAND_WV);
  assert.equal(result.dk, 4);
  assert.equal(result.scale, 2);
  assert.ok(rowSumError(result.weights) < 1e-12);
  for (let i = 0; i < result.raw.length; i++) {
    for (let j = 0; j < result.raw[i].length; j++) {
      assert.ok(Math.abs(result.raw[i][j] / result.scale - result.scaled[i][j]) < 1e-12);
    }
  }
  const bank = HAND_WORDS.indexOf("bank");
  const river = HAND_WORDS.lastIndexOf("river");
  let arg = 0;
  result.weights[bank].forEach((w, j) => {
    if (w > result.weights[bank][arg]) arg = j;
  });
  assert.equal(arg, river);
  assert.ok(result.weights[bank][river] > 0.8);
  assert.ok(Math.abs(result.weights[bank][river] - 0.8396243796279806) < 1e-12);
});

test("a nudged row still sums to 1 and the nudged share grows", () => {
  const { scaled, weights } = selfAttention(HAND_X, HAND_WQ, HAND_WK, HAND_WV);
  const nudged = nudgeScores(scaled, 4, 8, 1.5);
  assert.ok(rowSumError(nudged.weights) < 1e-12);
  assert.ok(nudged.weights[4][8] > weights[4][8]);
  const shares = percents(nudged.weights[4]);
  const total = shares.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(total - 100) < 1e-9);
});

test("shuffling the words shuffles the output the same way", () => {
  const base = selfAttention(HAND_X, HAND_WQ, HAND_WK, HAND_WV);
  const order = [8, 2, 0, 5, 4, 1, 7, 3, 6];
  const shuffled = selfAttention(permuteRows(HAND_X, order), HAND_WQ, HAND_WK, HAND_WV);
  const expectedW = order.map((i) => order.map((j) => base.weights[i][j]));
  const expectedO = permuteRows(base.output, order);
  assert.ok(maxAbsDiff(shuffled.weights, expectedW) < 1e-12);
  assert.ok(maxAbsDiff(shuffled.output, expectedO) < 1e-12);
});

test("positional encoding matches the paper and the rotation is fixed", () => {
  const pe = peMatrix(40, 16);
  for (let i = 0; i < 8; i++) {
    assert.ok(Math.abs(pe[0][2 * i]) < 1e-15);
    assert.ok(Math.abs(pe[0][2 * i + 1] - 1) < 1e-15);
  }
  assert.ok(Math.abs(pe[1][0] - Math.sin(1)) < 1e-12);
  assert.ok(Math.abs(pe[1][1] - Math.cos(1)) < 1e-12);

  const grouped = groupSinCos(pe);
  assert.equal(grouped[3][0], pe[3][0]);
  assert.equal(grouped[3][8], pe[3][1]);
  assert.equal(groupedColumnToDim(0, 16), 0);
  assert.equal(groupedColumnToDim(8, 16), 1);
  assert.equal(groupedColumnToDim(9, 16), 3);

  const k = 5;
  for (let pair = 0; pair < 8; pair++) {
    const { matrix } = rotationForPair(k, pair, 16);
    const { matrix: atZero } = rotationForPair(k, pair, 16);
    assert.ok(maxAbsDiff(matrix, atZero) === 0);
    for (const pos of [0, 4, 18, 30]) {
      const predicted = apply2(matrix, [pe[pos][2 * pair], pe[pos][2 * pair + 1]]);
      const actual = [pe[pos + k][2 * pair], pe[pos + k][2 * pair + 1]];
      assert.ok(Math.abs(predicted[0] - actual[0]) < 1e-9);
      assert.ok(Math.abs(predicted[1] - actual[1]) < 1e-9);
    }
  }

  const fast = wavelength(0, 512);
  const slow = wavelength(255, 512);
  assert.ok(Math.abs(fast - 6.283) < 1e-3);
  assert.ok(slow > 60500 && slow < 60700);
});

test("dog bites man matches the episode seed, and position breaks the shuffle", () => {
  const offDog = selfAttention(
    ["dog", "bites", "man"].map((w) => DOG.E[w]),
    DOG.Wq,
    DOG.Wk,
    DOG.Wv,
  );
  assert.ok(Math.abs(offDog.weights[0][0] - 0.41040999363676767) < 1e-9);

  const offMan = selfAttention(
    ["man", "bites", "dog"].map((w) => DOG.E[w]),
    DOG.Wq,
    DOG.Wk,
    DOG.Wv,
  );
  // "man bites dog" is the reverse of "dog bites man".
  const reversed = [2, 1, 0];
  assert.ok(maxAbsDiff(offMan.output, permuteRows(offDog.output, reversed)) < 1e-9);

  const pe = peMatrix(3, 16);
  const add = (words) =>
    words.map((w, pos) => DOG.E[w].map((v, dim) => v + pe[pos][dim]));
  const onDog = selfAttention(add(["dog", "bites", "man"]), DOG.Wq, DOG.Wk, DOG.Wv);
  const onMan = selfAttention(add(["man", "bites", "dog"]), DOG.Wq, DOG.Wk, DOG.Wv);
  const dogGap = maxAbsDiff([onDog.output[0]], [onMan.output[2]]);
  const manGap = maxAbsDiff([onDog.output[2]], [onMan.output[0]]);
  assert.ok(dogGap > 0.5);
  assert.ok(manGap > 0.5);
});
