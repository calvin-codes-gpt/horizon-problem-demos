#!/usr/bin/env python3
"""Recompute the toy and check the published head maps. Standard library only."""

import json
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORDS = ["I", "arrived", "at", "the", "bank", "after", "crossing", "the", "river"]
X = [
    [0.0, 0.2, 0.4, 1.8],
    [0.0, 0.6, 2.0, 0.4],
    [0.0, 1.0, 0.4, 1.6],
    [0.0, 0.0, 0.0, 2.0],
    [0.6, 2.0, 0.0, 0.2],
    [0.0, 0.0, 0.6, 1.8],
    [0.8, 0.4, 2.0, 0.2],
    [0.0, 0.0, 0.0, 2.0],
    [2.4, 0.8, 0.0, 0.0],
]
WQ = [
    [1.0, 0.0, 0.0, 0.0],
    [1.5, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]
DOG = [
    [0.2, 1.2, 1.0, 0.6],
    [0.0, 0.4, 2.0, 0.6],
    [0.4, 1.8, 0.2, 0.4],
]


def matmul(a, b):
    rows, mid, cols = len(a), len(b), len(b[0])
    out = []
    for i in range(rows):
        row = []
        for j in range(cols):
            row.append(sum(a[i][k] * b[k][j] for k in range(mid)))
        out.append(row)
    return out


def transpose(a):
    return [[a[i][j] for i in range(len(a))] for j in range(len(a[0]))]


def attention(x):
    q = matmul(x, WQ)
    scale = math.sqrt(len(x[0]))
    scores = [[v / scale for v in row] for row in matmul(q, transpose(x))]
    weights = []
    for row in scores:
        m = max(row)
        e = [math.exp(v - m) for v in row]
        z = sum(e)
        weights.append([v / z for v in e])
    return matmul(weights, x), weights


def pe(n, d):
    rows = []
    for pos in range(n):
        row = []
        for i in range(d // 2):
            div = 10000 ** ((2 * i) / d)
            row.extend((math.sin(pos / div), math.cos(pos / div)))
        rows.append(row)
    return rows


def add(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def max_abs(a, b):
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


def argmax(row):
    return max(range(len(row)), key=lambda j: row[j])


def main():
    errors = []

    def check(ok, msg):
        print(("ok  " if ok else "FAIL") + " " + msg)
        if not ok:
            errors.append(msg)

    _out, weights = attention(X)
    bank = WORDS.index("bank")
    river = WORDS.index("river")
    check(argmax(weights[bank]) == river, "bank attends most to river")
    check(weights[bank][river] > 0.8, "bank gives river most of the row")
    check(all(abs(sum(row) - 1) < 1e-9 for row in weights), "toy rows sum to 1")

    perm = [2, 1, 0]
    out_a, _ = attention(DOG)
    shuffled = [DOG[i] for i in perm]
    out_b, _ = attention(shuffled)
    aligned = [None, None, None]
    for seat, src in enumerate(perm):
        aligned[src] = out_b[seat]
    check(max_abs(out_a, aligned) < 1e-9, "without position, a shuffle only shuffles the answers")

    tint = pe(3, 4)
    out_a, _ = attention(add(DOG, tint))
    out_b, _ = attention(add(shuffled, tint))
    aligned = [None, None, None]
    for seat, src in enumerate(perm):
        aligned[src] = out_b[seat]
    gap = max_abs(out_a, aligned)
    check(gap > 0.2, f"with position, the sentences diverge ({gap:.3f})")

    doc = json.loads((ROOT / "data" / "bert-attention.json").read_text())
    check(doc["model"] == "bert-base-uncased", "head maps name bert-base-uncased")
    by_id = {s["id"]: s for s in doc["sentences"]}
    bank_s, it_s = by_id["bank"], by_id["it"]
    check(len(bank_s["weights"]) == 12 and len(bank_s["weights"][0]) == 12, "bank has 12x12 heads")
    the = bank_s["tokens"].index("the")
    row = bank_s["weights"][7][10][the]
    check(bank_s["tokens"][argmax(row)] == "bank", "layer 7 head 10 sends the first 'the' to bank")
    it_i = it_s["tokens"].index("it")
    row = it_s["weights"][3][10][it_i]
    check(it_s["tokens"][argmax(row)] == "animal", "layer 3 head 10 sends 'it' to animal")
    for s in doc["sentences"]:
        bad = 0
        for layer in s["weights"]:
            for head in layer:
                for r in head:
                    if abs(sum(r) - 1) > 0.02:
                        bad += 1
        check(bad == 0, f"{s['id']} rows sum to about 1")

    palette = ["#0A0D14", "#F5B942", "#38BDF8", "#34D399", "#F4F1EA"]
    css = (ROOT / "assets" / "site.css").read_text().lower()
    for hex_code in palette:
        check(hex_code.lower() in css, f"palette {hex_code} is in the stylesheet")

    private = re.compile(
        r"drive\.google|docs\.google|/workspace/|mailto:|[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}",
        re.I,
    )
    for path in list(ROOT.glob("*.html")) + list(ROOT.glob("*.md")) + list((ROOT / "assets").glob("*")):
        hit = private.search(path.read_text())
        check(hit is None, f"no private marker in {path.name}" + (f" ({hit.group(0)})" if hit else ""))

    if errors:
        print(f"\n{len(errors)} check(s) failed")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
