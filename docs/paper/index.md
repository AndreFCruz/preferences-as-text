# Reproduce the paper

The paper [A Description is Worth a Million Clicks](https://arxiv.org/abs/2612.27582) compares three representations of a
user: a text profile, categorical tags and past interactions. This page shows how to run its whole pipeline, up to its
figures and tables.

| You want to | Read | Data | Result |
|---|---|---|---|
| run the pipeline with a model of your choice | [Run the pipeline with any model](#run-the-pipeline-with-any-model) | the TextPrefBench benchmark | the paper's figures and tables for your model |
| get the published numbers | [Exact reproduction](#exact-reproduction) | the paper's stored results, or its source databases and models | the paper's figures and tables |

Both take the same steps. The benchmark has the paper's six datasets, but its own candidate lists, and ranks tied scores
by their expected value: compare your model with the benchmark's
[leaderboard](https://andrefcruz.github.io/preferences-as-text/benchmark.html), not with the numbers of the paper.

## Run the pipeline with any model

One language model writes the user profiles and scores the items. The tags come from its profiles, and the reference
methods are tuned on the train split.

```mermaid
flowchart LR
    link["1. link rebuild<br/>source texts"] --> profile["2. profile<br/>model writes profiles"]
    profile --> run["3. run<br/>model scores items"]
    profile --> tags["4. tags<br/>item tags"]
    tags --> tune["5. tune<br/>CF, MLP, popularity"]
    run --> figures["6. figures and tables"]
    tune --> figures
```

The commands run from the root of a clone, on Linux with NVIDIA GPUs. `MODEL` is a Hugging Face name or a local folder:

```bash
git clone https://github.com/AndreFCruz/preferences-as-text
cd preferences-as-text
pip install "./textprefbench[vllm,link,tags,baselines]"
pip install --no-deps ./paper && pip install matplotlib seaborn tqdm python-dotenv    # step 6
MODEL=zai-org/GLM-5.3-Flash
```

### 1. Get the data

```bash
textprefbench download
textprefbench link rebuild all --raw sources --out full --download
```

`link rebuild` restores the item texts, the users' reviews and the interactions of all other users, which the benchmark
cannot publish, from the Goodreads and Amazon files ([details](../linking.md)). It downloads about 165 GB; the rebuild
then takes about 10 minutes.

### 2. Write the profiles

```bash
textprefbench profile --model $MODEL --linked full --split train --out profiles --set engine.max_model_len=135168
textprefbench profile --model $MODEL --linked full --split test --out profiles --set engine.max_model_len=135168
```

Prompts have up to 100,000 tokens, and the engine's length must also hold the reply
([prompt length](../profiles.md#prompt-length)).

### 3. Score the items

```bash
textprefbench run --model $MODEL --linked full --profiles profiles --out runs/text
textprefbench evaluate runs/text
```

This scores 297,434 user-item pairs, most of the GPU time. `--gpus N` spreads the model over GPUs, and `--shard i/n` splits
steps 2 and 3 into jobs with the same `--out` ([local models](../score-local.md)). For a model behind a web API, add
`--backend api` to steps 2 and 3 ([web API models](../score-api.md)).

### 4. Tag the items

```bash
textprefbench tags --linked full --profiles profiles --out runs/tags    # --dataset NAME: one GPU job per dataset
```

Each item gets the five profile tags closest to its text ([item tags](../study.md#item-tags)).

### 5. Fit the reference methods

```bash
STUDY="--linked full --profiles profiles --tags runs/tags --out runs/study"
GRIDS="--method cf --method cf_default --method mlp --method popularity \
    --max-interactions 1000 --max-interactions 3000 --max-interactions 10000 \
    --max-interactions 30000 --max-interactions 100000 --max-interactions 300000 \
    --max-interactions 1000000 --max-interactions 3000000 --max-interactions 10000000"
textprefbench tune grid $STUDY $GRIDS --parts 40 --threads 8 > runs/fits.txt
sh runs/fits.txt                    # or one cluster job per line
textprefbench tune select $STUDY $GRIDS
textprefbench tune collect --linked full --out runs/study --runs text_model=runs/text --save runs/study.json
```

This is the paper's grid: collaborative filtering with 154 configurations at each of nine training sizes, and 160
configurations of the MLP on the tags, each selected by NDCG@10 on the train split ([tuning](../study.md#tuning)). The last
command prints the results of every method. For the bar plots and tables alone, use the sizes 100,000 and 1,000,000: this
takes a small part of the time.

### 6. Draw the figures and tables

```bash
python paper/figures/export_study.py --linked full --study runs/study --run runs/text --out runs/results
python paper/figures/reproduce_paper.py --archive runs/results --output out --ties average
```

`out/figures/` gets the 11 plots of the paper that show one language model: ranking quality and win rate against the number of
training interactions (Figs. 1 and 4), the ensembles (Fig. 5), and the plots of the appendix. `out/tables/` gets Table 1 and
the full results table.

### Example: GLM-5.3-Flash

[The results of this pipeline with GLM-5.3-Flash](glm-5.3-flash/index.md) on all six datasets: every figure and table of step
6, and the settings of the run.

![Ranking quality by number of training interactions, with GLM-5.3-Flash as the text model](glm-5.3-flash/fig1.png)

### What it takes

Measured in the [example run](glm-5.3-flash/index.md):

| Step | Work | Time |
|---|---|---|
| 1. Data | 165 GB of downloads | 10 CPU minutes after the download |
| 2. Profiles | 11,907 users | 15 B200 GPU hours |
| 3. Scores | 297,434 pairs | 109 B200 GPU hours |
| 4. Tags | 42,000 to 104,000 items per dataset | 7 B200 GPU hours |
| 5. Reference methods | about 9,000 fits | 10,300 CPU core hours; 1,200 with only the training sizes 100,000 and 1,000,000 |
| 6. Figures and tables | | a few minutes |

## Exact reproduction

The paper used GPT-5 to write the profiles of the test users and to score, and GPT-5 mini to write the profiles of the
validation users, on its own candidate lists. There are two ways to reproduce it:

| Way | Needs | Result |
|---|---|---|
| [From the stored results](#from-the-stored-results) | 166 MB from Zenodo, a CPU, minutes | equal to the paper: all 432 table cells |
| [Run it again with the paper's models](#run-it-again-with-the-papers-models) | the source databases, paid GPT-5 calls, a GPU, many CPU hours | close to the paper: some code changed since |

### From the stored results

Download `paper-results.tar.gz` from [Zenodo](https://doi.org/10.5281/zenodo.25304576) into the root of a clone. Use a
fresh Python 3.11 environment and a file system with symbolic links. No benchmark download, database or API key is
needed.

```bash
python -m pip install -r paper/requirements/paper.txt
python -m pip install --no-deps ./paper
mkdir paper-results
tar -xzf paper-results.tar.gz -C paper-results
python paper/figures/reproduce_paper.py --archive paper-results --output out
```

This writes Table 1, the full results table and the 12 plots, and compares them with the paper's. Shorter runs, the
output files and the checks: [Tables and figures](results.md). `paper/requirements/paper.txt` pins the versions of the
published runs (NumPy 2.3.5, pandas 2.3.3, scikit-learn 1.8.0, implicit 0.7.2).

### Run it again with the paper's models

The steps are those [above](#run-the-pipeline-with-any-model), with the paper's models, users and settings:

| | In the paper |
|---|---|
| Profiles | GPT-5 for the test users, GPT-5 mini for the validation users; temperature 1, seed 123 |
| Scores | GPT-5, temperature 1, seed 123, one retry of an invalid answer |
| Users | up to 1,000 test and 1,000 validation users per dataset, each with 10 held-out items and 40 popularity-weighted negatives |
| Reference methods | the same grids, selected on the validation users; ties in the order of NumPy 2.3.5 |
| Data | the source databases, which hold more than the benchmark publishes |

These commands run it on one dataset, with the paper's published profiles. First build the [source database](data.md) and,
from it, the dataset directory:

```bash
python -m pip install -r paper/requirements/full.txt
NAME=goodreads_history_biography
DB=databases/goodreads/goodreads.db
python paper/scripts/build_dataset.py --db-path $DB \
    --category history_biography --dataset $NAME \
    --out data/datasets/profiling/$NAME
textprefbench link profiler-inputs $NAME --raw sources --out linked --download
python paper/scripts/import_paper_profiles.py --dataset $NAME \
    --dataset-dir data/datasets/profiling/$NAME --published linked
python paper/scripts/build_dataset.py --db-path $DB \
    --category history_biography --dataset $NAME \
    --profiles-from data/datasets/profiling/$NAME --catalogue-texts \
    --train-cap n_train_interactions=100000,1000000 \
    --out data/datasets/$NAME
```

For another dataset, take `--category` and the user caps from the `0-build-dataset.json` of its
[job folder](https://github.com/AndreFCruz/preferences-as-text/tree/main/paper/scripts/jobs) (mystery has no caps:
`--n-test-users None --n-validation-users None`). Add `--use-tmp-dir` if the database is on a file system without locks.
Then score, tag and tune:

```bash
D=data/datasets/goodreads_history_biography
TUNE="--data $D --tags runs/tags --out runs/tune --seed 123 \
    --cap-users table --matrix-order sorted \
    --negatives-from catalogue --heldout-positives \
    --exclude-from-negatives interactions --shuffle-pairs"
textprefbench run --data $D --linked $D --backend api --model azure/gpt-5 \
    --attempts 2 --set request.seed=123 --out runs/text --yes
textprefbench tags --data $D --linked $D --items catalogue --out runs/tags
textprefbench tune grid $TUNE --ties numpy-2.3.5 > runs/fits.txt
sh runs/fits.txt                    # or one job per line on a cluster
textprefbench tune select $TUNE
textprefbench tune collect --data $D --out runs/tune \
    --runs text_gpt-5=runs/text --save runs/results.json
```

| Step | Work per dataset |
|---|---|
| `run` | about 50,000 test pairs: up to 100,000 GPT-5 requests with `--attempts 2`, plus those sent again after a failure; `--max-requests N` caps the calls. `azure/gpt-5` needs the variables of [API endpoints](../models.md#api-endpoints) |
| `tags` | every catalogue item (166,869 in goodreads_history_biography): 2.4 hours on one A100 with Qwen3-Embedding-0.6B, longer with the default 8B embedder |
| `tune fit` (`runs/fits.txt`) | 472 fits: 308 CF (up to 1,000 factors on 1,000,000 interactions), 160 one-thread MLP, 4 more |

- In the dataset directory, `train` holds the paper's validation users and `test` its test users, with the published
  profiles (GPT-5 for test, GPT-5 mini for train). The prompts, the grids, the CF caps (100,000 and 1,000,000
  interactions), selection by NDCG@10, five tags per item and the embedder are the package's defaults.
- `runs/results.json` holds the eight individual methods: CF tuned and with default settings at each cap, popularity,
  tag overlap, the categorical MLP and GPT-5. The [job files of
  the paper](pipeline.md) also write new profiles, run all nine training sizes and lead to the figures.
- `--exclude-from-negatives interactions --shuffle-pairs` draw the MLP's training pairs as the paper did: a negative
  can be one of the user's candidates, which the package's default never draws. Held-out interactions are never drawn,
  so such a test candidate is always a true negative: the MLP trains on 0.2% to 8.4% of the test negatives (depending
  on the dataset) with their label. Refits without this overlap changed no reported test metric detectably (differences
  between -0.0035 and +0.0042, every 95% interval includes 0).
- The Zenodo archive `paper-inputs.tar.gz` holds JSON and Parquet exports of the paper's profiles, tags, candidates and
  training pairs for inspection. Their ids are aliases, so they cannot be added to a dataset directory built from the
  source databases: `import_paper_profiles.py` reads profile and item-tag files keyed by the source's ids.

The outputs are not byte-identical to the paper's, because bugs were fixed since, such as the parsing that split
Amazon list fields into characters: see [Differences from the original code](differences.md).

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
