# A Description is Worth a Million Clicks

[![arXiv](https://badgen.net/static/arXiv/2612.27582/b31b1b)](https://arxiv.org/abs/2612.27582)
[![Tests](https://github.com/AndreFCruz/preferences-as-text/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/AndreFCruz/preferences-as-text/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/textprefbench)](https://pypi.org/project/textprefbench/)
[![Dataset on Hugging Face](docs/assets/huggingface.svg)](https://huggingface.co/datasets/acruz/TextPrefBench)
[![Documentation](https://badgen.net/static/docs/textprefbench/blue)](https://andrefcruz.github.io/preferences-as-text/textprefbench/)
[![Licence: MIT](https://badgen.net/static/licence/MIT/green)](LICENSE)

This repository holds TextPrefBench, a benchmark for predicting what people read, watch and buy, with its Python
package `textprefbench`, and the code of the paper that introduced it. The paper compares three ways to represent a
user. Each model ranks the same items per user, across six Amazon and Goodreads datasets.

| Representation | Model | Input |
|---|---|---|
| Interactions | Collaborative filtering (implicit ALS) | The user's history and other users' interactions |
| Categorical | Multilayer perceptron (MLP) | Tags for the user and item |
| Text | Language model, zero-shot | A profile written from the user's reviews and an item description |

| Folder | Holds |
|---|---|
| [`textprefbench/`](textprefbench) | the Python package, with [example notebooks](textprefbench/examples) |
| [`docs/`](docs) | the [documentation](https://andrefcruz.github.io/preferences-as-text/textprefbench/) of the package and of the paper's experiments |
| [`paper/`](paper) | the code of the paper's experiments, tables and figures |
| [`site/`](site) | the [project website](https://andrefcruz.github.io/preferences-as-text/) and the data of its [leaderboard](https://andrefcruz.github.io/preferences-as-text/benchmark.html) |

## Use the benchmark

Install with `python -m pip install textprefbench` to download the benchmark and evaluate predictions. To score a model
on Linux with an NVIDIA GPU, install the `vllm` extra instead.

```bash
python -m pip install "textprefbench[vllm]"
textprefbench download
textprefbench run --model Qwen/Qwen3-0.6B --out runs/qwen3-0.6b --max-users 5
textprefbench evaluate runs/qwen3-0.6b
```

The [documentation](https://andrefcruz.github.io/preferences-as-text/textprefbench/) covers web API models, your
own predictions and profiles, and the baselines. To add a model to the leaderboard, see
[`site/README.md`](site/README.md).

## Reproduce the paper

[Reproduce the paper](https://andrefcruz.github.io/preferences-as-text/textprefbench/paper/) shows how to run the
whole pipeline of the paper with any model: it writes the profiles, scores the items, fits the reference methods and draws
the paper's figures and tables.

For the published numbers, clone this repository and download `paper-results.tar.gz` (166 MB) from
[Zenodo](https://doi.org/10.5281/zenodo.25304576) into the clone. In a fresh Python 3.11 environment, this rebuilds the
figures and tables in a few minutes:

```bash
python -m pip install -r paper/requirements/paper.txt
python -m pip install --no-deps ./paper
mkdir paper-results
tar -xzf paper-results.tar.gz -C paper-results
python paper/figures/reproduce_paper.py --archive paper-results --output out
```

## Citation

```bibtex
@article{cruz2026description,
  title         = {A Description is Worth a Million Clicks},
  author        = {Cruz, Andr{\'e} F. and Bjerre-Nielsen, Andreas and Kleinberg, Jon and Abebe, Rediet},
  journal       = {arXiv preprint arXiv:2612.27582},
  year          = {2026},
  eprint        = {2612.27582},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  doi           = {10.48550/arXiv.2612.27582},
  url           = {https://arxiv.org/abs/2612.27582}
}
```

The code and the website are under the [MIT licence](LICENSE), the website's examples under CC BY 4.0. The source
datasets, [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) and
[Goodreads](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html), keep their own terms.
