"""Hand-set toy self-attention. Nothing here was trained.

The numbers are the ones used in the episode. "bank" attends most to "river"
because the query projection wires "place" to look for "water".
"""

import numpy as np

words = ["I", "arrived", "at", "the", "bank", "after", "crossing", "the", "river"]
# Each word is four numbers: [water, place, motion, glue]
X = np.array(
    [
        [0.0, 0.2, 0.4, 1.8],  # I
        [0.0, 0.6, 2.0, 0.4],  # arrived
        [0.0, 1.0, 0.4, 1.6],  # at
        [0.0, 0.0, 0.0, 2.0],  # the
        [0.6, 2.0, 0.0, 0.2],  # bank
        [0.0, 0.0, 0.6, 1.8],  # after
        [0.8, 0.4, 2.0, 0.2],  # crossing
        [0.0, 0.0, 0.0, 2.0],  # the
        [2.4, 0.8, 0.0, 0.0],  # river
    ],
    dtype=float,
)
Wq = np.array([[1, 0, 0, 0], [1.5, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
Wk = np.eye(4)
Wv = np.eye(4)


def softmax(scores):
    shifted = scores - scores.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


def self_attention(X, Wq, Wk, Wv):
    """Four steps: project, score and scale, softmax, blend values."""
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    scale = np.sqrt(K.shape[-1])  # sqrt(d_k), as in Vaswani et al. 2017
    raw = Q @ K.T
    scores = raw / scale
    weights = softmax(scores)
    return weights @ V, weights, raw, scores, scale
