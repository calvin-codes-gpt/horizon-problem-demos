# The Horizon Problem

Public companion interactives for the show. Episode 2, **Inside the Machine**, is three pages you can poke:

- **Attention** — a hand-set toy, about thirty lines of the real compare / weigh / blend recipe. Not a trained model.
- **Position** — the same layer cannot tell “dog bites man” from “man bites dog” until a position tint is added.
- **Heads** — attention weights from `bert-base-uncased`. A picture of where a head looked, not an explanation of what the model understood.

Palette: obsidian `#0A0D14`, gold `#F5B942`, cyan `#38BDF8`, emerald `#34D399`, text `#F4F1EA`.

## Run

```bash
python3 -m http.server 4173 --bind 0.0.0.0
```

Open `http://127.0.0.1:4173/`.

```bash
python3 scripts/check.py
```

The check recomputes the toy and checks the published head weights. It needs only the Python standard library.

This repository is the public site. It does not contain production audio, account identifiers, or links to private files.
