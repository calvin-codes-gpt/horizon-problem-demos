# The Horizon Problem — Episode 2 demos

Interactive companion to **Inside the Machine**, Episode 2 of The Horizon Problem.

The channel’s line is “From the edge of what we can see.” The episode is a deep dive on how Transformers work, following [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017).

**Live site:** https://calvin-codes-gpt.github.io/horizon-problem-demos/

The film link on the site is a placeholder (`VIDEO_ID`) until the episode is public.

## What is here

| Demo | Page | What you can do |
| --- | --- | --- |
| B | [Self-attention](attention.html) | A toy attention layer in the browser. The hand-set river sentence makes “bank” attend to “river”. A slider redistributes the budget. Shuffle shows permutation equivariance. |
| C | [Position](position.html) | The paper’s sines and cosines: heatmap, clock hands, the fixed rotation `PE(pos+k)`, then “dog bites man” against “man bites dog”. |
| D | [BERT heads](heads.html) | A Colab notebook that loads public `bert-base-uncased` weights and opens four heads in BertViz. |

Demos B and C do not download a model and do not send the sentence anywhere. Demo D runs in [Google Colab](https://colab.research.google.com/github/calvin-codes-gpt/horizon-problem-demos/blob/main/notebooks/real_bert_heads.ipynb) and downloads public weights there. Layers and heads in that notebook are counted from **0**, matching Hugging Face and BertViz.

## Run it locally

Any static file server will do. From the repository root:

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000 . Opening the HTML files directly can block the JavaScript modules, so use a server.

## Checks

The browser toys and these checks share the same sums.

```bash
node tests/math.test.mjs
python3 python/checks.py
```

The Python checks need NumPy. They confirm three things from the paper and the episode:

- softmax rows sum to 1
- scores are divided by √dₖ
- `PE(pos+k)` is the same 2×2 rotation of `PE(pos)` for every position, inside each sin/cos pair

`python/toy_attention.py` holds the hand-set river vectors. `python/positional.py` is the sinusoidal formula.

## Notebook

`notebooks/real_bert_heads.ipynb` is meant to run from top to bottom in Colab with no edits. It pins `transformers==4.46.3` and `bertviz==1.4.1` (that BertViz release imports cleanly on current IPython), loads `bert-base-uncased` with eager attention (so the weights are actually returned), and checks the four heads on the episode’s two sentences.

The Open in Colab badge points at the `main` branch. It works after this repository’s Pages (and the notebook) are on `main`.

## Deploy

Pushes to `main` run `.github/workflows/pages.yml`, which publishes the site with GitHub Actions.

**One-time setting:** in the repository, open **Settings → Pages → Build and deployment → Source** and choose **GitHub Actions**. Until that is set, the workflow cannot publish.

## Licence

Code in this repository is [MIT](LICENSE).

The BERT weights are Google’s, distributed by Hugging Face under their own terms. The papers linked below belong to their authors. This site does not reprint them.

## Credits

- Vaswani et al., 2017, [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Devlin et al., 2019, [BERT](https://arxiv.org/abs/1810.04805).
- Clark, Khandelwal, Levy and Manning, 2019, [What Does BERT Look At?](https://arxiv.org/abs/1906.04341).
- Jain and Wallace, 2019, [Attention is not Explanation](https://arxiv.org/abs/1902.10186).
- Wiegreffe and Pinter, 2019, [Attention is not not Explanation](https://arxiv.org/abs/1908.04626).
- Jesse Vig, [BertViz](https://github.com/jessevig/bertviz).
- Hugging Face `transformers`, and the public `bert-base-uncased` checkpoint.

Attention pictures are clues. Head roles on the two example sentences are loose patterns, not rules.
