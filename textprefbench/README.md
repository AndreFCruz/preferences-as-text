# textprefbench

TextPrefBench measures how well a model predicts what people read, watch and buy: it ranks up to 50 items for each of
12K users across six Amazon and Goodreads datasets, from a text profile, categorical tags or past interactions. This
package downloads the benchmark, scores language models with vLLM or a Chat Completions endpoint, evaluates any model's
scores and reproduces the reference baselines.

[Documentation](https://andrefcruz.github.io/preferences-as-text/textprefbench/)
· [Benchmark on Hugging Face](https://huggingface.co/datasets/acruz/TextPrefBench)
· [Leaderboard](https://andrefcruz.github.io/preferences-as-text/benchmark.html)
· [Code](https://github.com/AndreFCruz/preferences-as-text)
· [Paper](https://arxiv.org/abs/2612.27582)

## Install

Use Python 3.11 to 3.13. Choose one of the following commands.

```bash
pip install textprefbench            # download, preview, evaluate
pip install "textprefbench[vllm]"    # score with local GPUs (Linux, NVIDIA)
```

The other extras (`api`, `baselines`, `link`, `tags`) are listed in the
[documentation](https://andrefcruz.github.io/preferences-as-text/textprefbench/#install).

## Quick start

With the `vllm` extra, score a local model and evaluate its predictions.

```bash
textprefbench download
textprefbench run --model Qwen/Qwen3-0.6B --out runs/qwen3-0.6b --max-users 5
textprefbench evaluate runs/qwen3-0.6b
```

`run` scores the candidates of five test users of each dataset, and resumes when you repeat it. `evaluate` prints
NDCG@10, AUC and MRR per dataset. To evaluate a model of your own, give each candidate a score:

```python
import textprefbench

bench = textprefbench.load()
candidates = bench.candidates("amazon_movies_tv", "test")          # user_id, item_id, label
pairs = candidates[["user_id", "item_id"]]
predictions = pairs.assign(score=my_model(pairs))                  # my_model: your model, one score per pair
per_user, means = textprefbench.evaluate(candidates, predictions)
```

## Guides

- [Score a local model](https://andrefcruz.github.io/preferences-as-text/textprefbench/score-local/)
- [Score a web API model](https://andrefcruz.github.io/preferences-as-text/textprefbench/score-api/)
- [Evaluate your own predictions](https://andrefcruz.github.io/preferences-as-text/textprefbench/predictions/)
- [Write your own profiles](https://andrefcruz.github.io/preferences-as-text/textprefbench/profiles/)
- [Score the baselines](https://andrefcruz.github.io/preferences-as-text/textprefbench/baselines/)
- [Command line](https://andrefcruz.github.io/preferences-as-text/textprefbench/cli/) and
  [Python API](https://andrefcruz.github.io/preferences-as-text/textprefbench/python-api/)

## Licence

The code is [MIT](https://github.com/AndreFCruz/preferences-as-text/blob/main/textprefbench/LICENSE). The
benchmark data has its own terms, stated on the [dataset card](https://huggingface.co/datasets/acruz/TextPrefBench): our
contributions are CC BY 4.0, and source material keeps its original terms (Goodreads: academic use only, no
redistribution).
