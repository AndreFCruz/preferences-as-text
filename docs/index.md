# textprefbench

TextPrefBench measures how well a model predicts what people read, watch and buy. For each of 12K users across six
Amazon and Goodreads datasets, a model ranks up to 50 items, 3 to 10 of which the user chose. It knows the user
from a text profile written from their reviews, from categorical tags, or from their past interactions.

The `textprefbench` package downloads the benchmark, scores language models on it, evaluates any model's scores and
reproduces the baselines of the [leaderboard](https://andrefcruz.github.io/preferences-as-text/benchmark.html).

```mermaid
flowchart LR
    data["download<br/>candidates, profiles, tags, histories"] --> run["run<br/>a language model scores<br/>every candidate"]
    data --> own["your own model<br/>one score per candidate"]
    run --> evaluate["evaluate<br/>NDCG@10, AUC, MRR"]
    own --> evaluate
    evaluate --> compare["baselines<br/>compare with the reference methods"]
```

## Install

Use Python 3.11 to 3.13. Choose one of the following commands.

```bash
pip install textprefbench            # download, preview, evaluate
pip install "textprefbench[vllm]"    # score with local GPUs (Linux, NVIDIA)
```

For other tasks, replace `vllm` with the extra you need.

| Extra | For |
|---|---|
| `vllm` | `run` and `profile` on local NVIDIA GPUs (Linux; vLLM 0.22 or later) |
| `api` | `run` and `profile` with `--backend api` |
| `baselines` | fitted baselines and `tune` (SciPy, scikit-learn, implicit) |
| `link` | `link rebuild` (DuckDB) |
| `tags` | `tags`: item tags from embeddings (sentence-transformers) |
| `all` | `api`, `baselines`, `link` and pytest; not `vllm` and `tags`, which install torch |

## Quick start

With the `vllm` extra, score a small model on five users of each dataset, then evaluate it.

```bash
textprefbench download                              # 66 MB
textprefbench preview --dataset amazon_movies_tv    # shows one prompt
textprefbench run --model Qwen/Qwen3-0.6B --out runs/qwen3-0.6b --max-users 5
textprefbench evaluate runs/qwen3-0.6b              # NDCG@10, AUC, MRR
```

`run` scores 1,500 user-item pairs, in about three minutes on one A100 with the model download. Repeat the command to
resume a stopped run; leave out `--max-users` to score the whole test split. Without a GPU, `--backend stub` in place
of `--model` tries the commands with made-up scores.

## What next

| To | Read |
|---|---|
| score an open-weight model on your GPUs and compare it with the baselines | [Score a local model](score-local.md) |
| score a model behind an OpenAI-compatible API | [Score a web API model](score-api.md) |
| evaluate the scores of a model of your own | [Evaluate your own predictions](predictions.md) |
| write the user profiles with another model | [Write your own profiles](profiles.md) |
| score popularity, collaborative filtering and the other reference methods | [Score the baselines](baselines.md) |
| get the items' original text and the users' reviews | [Rebuild from upstream files](linking.md) |
| run the paper's whole pipeline with your model, up to the figures | [Reproduce the paper](paper/index.md#run-the-pipeline-with-any-model) |
| look up options, tables, metrics or functions | [Command line](cli.md), [Data](data.md), [Metrics](metrics.md), [Python API](python-api.md) |

The repository also has [example notebooks](https://github.com/AndreFCruz/preferences-as-text/tree/main/textprefbench/examples)
and instructions to [add a model to the leaderboard](https://github.com/AndreFCruz/preferences-as-text/blob/main/site/README.md).

## Reproduce the paper

The benchmark comes from the paper [A Description is Worth a Million Clicks](https://arxiv.org/abs/2612.27582).
[Reproduce the paper](paper/index.md) shows how to run its whole pipeline with any model, from the profiles to the
figures, and how to reproduce the published numbers exactly. It also has the [citation](paper/index.md#citation).
