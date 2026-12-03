"""Checks the toy maths against the paper and the episode's scripts.

Run from the repository root:

    python3 python/checks.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import positional
import toy_attention as toy


def main():
    out, weights, raw, scores, scale = toy.self_attention(toy.X, toy.Wq, toy.Wk, toy.Wv)
    assert scale == np.sqrt(toy.Wk.shape[0]) == 2.0
    assert np.allclose(scores * scale, raw)
    assert np.allclose(weights.sum(axis=1), 1.0)
    bank, river = toy.words.index("bank"), toy.words.index("river")
    assert weights[bank].argmax() == river
    assert weights[bank, river] > 0.8

    # Permutation equivariance: shuffle the rows, the output shuffles the same way.
    order = [2, 0, 8, 1, 5, 3, 7, 4, 6]
    out_s, w_s, *_ = toy.self_attention(toy.X[order], toy.Wq, toy.Wk, toy.Wv)
    assert np.allclose(w_s, weights[np.ix_(order, order)])
    assert np.allclose(out_s, out[order])

    # Dog / man, no position: same hand-set layer as the episode's Demo B check.
    dog = 2 * np.array([[0.1, 0.6, 0.5, 0.3], [0.0, 0.2, 1.0, 0.3], [0.2, 0.9, 0.1, 0.2]])
    o1, a1, *_ = toy.self_attention(dog, toy.Wq, toy.Wk, toy.Wv)
    perm = [2, 1, 0]
    o2, a2, *_ = toy.self_attention(dog[perm], toy.Wq, toy.Wk, toy.Wv)
    assert np.allclose(a2, a1[np.ix_(perm, perm)]) and np.allclose(o2, o1[perm])

    rng = np.random.default_rng(7)
    x6 = rng.normal(size=(6, 16))
    wq, wk, wv = (rng.normal(size=(16, 16)) / 4 for _ in range(3))
    p6 = rng.permutation(6)
    oa, *_ = toy.self_attention(x6, wq, wk, wv)
    ob, *_ = toy.self_attention(x6[p6], wq, wk, wv)
    assert np.max(np.abs(oa[p6] - ob)) < 1e-9

    pe = positional.pe_matrix(40, 16)
    assert np.allclose(pe[0, 0::2], 0.0)
    assert np.allclose(pe[0, 1::2], 1.0)
    assert abs(pe[1, 0] - np.sin(1.0)) < 1e-12
    assert abs(pe[1, 1] - np.cos(1.0)) < 1e-12

    # The rotation matrix does not depend on position, and it predicts PE(pos+k).
    k = 5
    matrices = []
    for pair in range(8):
        matrix, _theta = positional.rotation_matrix(k, pair, 16)
        matrices.append(matrix)
        for pos in (0, 3, 17, 30):
            sin_cos = np.array([pe[pos, 2 * pair], pe[pos, 2 * pair + 1]])
            predicted = matrix @ sin_cos
            actual = np.array([pe[pos + k, 2 * pair], pe[pos + k, 2 * pair + 1]])
            assert np.allclose(predicted, actual, atol=1e-9)
        again, _ = positional.rotation_matrix(k, pair, 16)
        assert np.allclose(again, matrix)

    # Wavelengths quoted for d_model = 512 in the episode.
    fast = positional.wavelength(0, 512)
    slow = positional.wavelength(255, 512)
    assert abs(fast - 6.283) < 1e-3
    assert 60500 < slow < 60700

    # With position, "dog bites man" is no longer a shuffle of "man bites dog".
    rng = np.random.default_rng(11)
    embed = {w: rng.normal(size=16) for w in ("dog", "bites", "man")}
    Wq, Wk, Wv = (rng.normal(size=(16, 16)) / 4 for _ in range(3))
    pe3 = positional.pe_matrix(3, 16)

    def run(sentence, with_position):
        rows = np.stack([embed[w] for w in sentence])
        if with_position:
            rows = rows + pe3
        output, attn, *_ = toy.self_attention(rows, Wq, Wk, Wv)
        return output, attn

    s1, s2 = ["dog", "bites", "man"], ["man", "bites", "dog"]
    n1, _ = run(s1, False)
    n2, _ = run(s2, False)
    idx = [s1.index(w) for w in s2]
    assert np.allclose(n2, n1[idx])
    p1, _ = run(s1, True)
    p2, _ = run(s2, True)
    for word in ("dog", "man"):
        assert not np.allclose(p2[s2.index(word)], p1[s1.index(word)], atol=1e-3)

    print("softmax rows sum to 1")
    print("scaling uses sqrt(d_k) =", float(scale))
    print(f"bank -> river weight = {weights[bank, river]:.6f}")
    print(f"rotation matrix is shared across positions (k={k})")
    print(f"wavelength pair 0 = {fast:.4f}, pair 255 = {slow:.2f}")
    print("dog bites man changes once position is added")
    print("all checks passed")


if __name__ == "__main__":
    main()
