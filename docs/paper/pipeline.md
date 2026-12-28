# Run the experiments

The paper's pipeline builds the datasets from the [source databases](data.md), writes profiles and tags, and trains and
evaluates every model. It runs on the current code, whose outputs differ slightly from the published ones
([differences](differences.md)).

## Setup

From the repository root, in a fresh Python 3.11 environment:

```bash
python -m pip install -r paper/requirements/light.txt   # or full.txt
export PAPER_DB_DIR="$PWD/databases"
export PAPER_DATA_DIR="$PWD/data"
export PAPER_RESULTS_DIR="$PWD/results"
```

The light install runs CF, the MLP and the plots; the full one adds language models and item tags. For other paths, API
keys and scheduler settings, copy
[site.example.env](https://github.com/AndreFCruz/preferences-as-text/blob/main/paper/site.example.env) to `.env` in
the repository root. The three folders hold source user ids, profiles and model replies, so the scripts refuse a folder
of the clone that git does not ignore; these three are ignored.

## Job order

```mermaid
flowchart TD
    db[("source database")] --> s0["0: build_dataset.py<br/>data/datasets/profiling/"]
    s0 --> s1["1: generate_profiles.py<br/>profiles and user tags (paid API calls)"]
    s1 --> s11["1.1: build_dataset.py --profiles-from<br/>data/datasets/, --train-cap pools, --catalogue-texts"]
    s11 --> s15["1.5: generate_train_tabular_pairs.py<br/>MLP training pairs"]
    s11 --> s2["2: generate_item_tags.py --catalogue<br/>item tags (GPU)"]
    s15 & s2 --> s3["3: run_eval.py on validation"] & s4["4: run_eval.py on test"]
    s3 & s4 --> sel["selection"] --> out["tables and figures"]
    imp["import_paper_profiles.py<br/>instead of steps 1 and 2"] -.-> s0 & s11
```

Each dataset has a folder of job files in
[`paper/scripts/jobs/`](https://github.com/AndreFCruz/preferences-as-text/tree/main/paper/scripts/jobs):

| Step | Job file | Output |
|---|---|---|
| 0 | `0-build-dataset.json` | the dataset directory the profile step reads |
| 0 | `0-print-eval-data-split-stats.json` | split sizes (optional) |
| 1 | `1-generate-user-profiles_*` | profiles and user tags of each split, by GPT-5 (test) and GPT-5 mini (validation) |
| 1.1 | `1.1-build-dataset-profiled-users.json` | the dataset directory of every later step: candidates for the users with a profile only, the texts of the whole catalogue, and the pool users of each CF training size |
| 1.5 | `1.5-*` | positive and negative training pairs of the MLP, without the evaluated users' candidates; for the pairs of Table 1, see [MLP training pairs](differences.md#mlp-training-pairs) |
| 2 | `2-generate-item-tags.json` | for every catalogue item, the 5 most similar profile tags of each split, from the item text with five reviews (Goodreads) or the concise text with three (Amazon) |
| 3 | `3-*` | validation predictions and metrics |
| 4 | `4-*` | test predictions and metrics |

| Model | Jobs in steps 3 and 4 | Resources per dataset |
|---|---|---|
| Popularity | `*_baselines_validation.json`, `*_baselines_test.json` | CPU |
| Collaborative filtering | `*CF_grid-search*`, plus `*CF_default*` on test | 1,386 grid fits per split, about 1 to 3 CPU hours per fit |
| Categorical MLP | `*unclustered-mlp*` (skip the `representative` files: subsets of the grid) | up to 160 configurations per split; item tagging takes 8 to 10 GPU hours |
| Text | `*LLM-gpt-5_test*` | about 50,000 paid calls, plus profile generation; GPT-5 mini on validation is optional (not for Fantasy & Paranormal) |

- To use the profiles and item tags of the paper's runs instead of steps 1 and 2, add their files with
  `paper/scripts/import_paper_profiles.py`: profiles to the step-0 directory, item tags to the step-1.1 directory. The
  files must be keyed by the source's ids ([the paper's files](index.md#run-it-again-with-the-papers-models)).
- A profiler input whose prompt exceeds 100,000 tokens (estimated as UTF-8 bytes / 4.4) is
  [shortened](../profiles.md#long-profiler-inputs); `--set max_prompt_tokens=0` removes the limit.
- A stopped profile or text job resumes from its run folder when it is submitted again. If it was killed and restarts
  on another node, add `--steal-lock`.

## Run a job file

This prints the command of one job without running it:

```bash
ds=goodreads_history-and-biography_gpt-5
python paper/scripts/submit_htcondor_jobs.py --dry-run \
    --job-file "paper/scripts/jobs/$ds/0-print-eval-data-split-stats.json" \
    --root-results-dir "$PAPER_RESULTS_DIR/$ds/step0"
```

Run the printed commands yourself or with your scheduler. Without `--dry-run`, the script submits them to HTCondor
(needs its Python bindings). Use `$PAPER_RESULTS_DIR/$ds/validation` for step 3 and `$PAPER_RESULTS_DIR/$ds/test` for
step 4. Check the number of commands and the API costs first: a file can expand to hundreds of jobs.

Each key of a job file is an argument of its script; `job_*` keys set the job's resources and `__NOTE__` is a comment.
A list is a grid axis, at the top level and inside `param`. These lines give 2 training sizes × 3 factors × 2 alphas =
12 jobs:

```json
"n_train_interactions": [100000, 1000000],
"param": {"factors": [10, 50, 100], "alpha": [1.0, 40.0], "iterations": 100}
```

A value that is itself a list is written as a string: `"hidden_layer_sizes": ["[64]", "[64, 32]"]` is an axis of two
network shapes. A list of dicts, for `param` or the whole file, gives the jobs of each dict. Jobs with `--use-tmp-dir`
copy the database to the temporary folder (`TMPDIR`) and share the copy on one machine until the database changes;
`--refresh-tmp-copy` copies it again.

To run one evaluation by hand:

```bash
python paper/scripts/run_eval.py --split test \
    --dataset-dir data/datasets/goodreads_history_biography \
    --dataset goodreads_history_biography \
    --model collaborative_filtering_baseline --n-train-interactions 1000000 \
    --param factors=100 --param alpha=40.0 --param iterations=100 \
    --results-dir results/goodreads_history-and-biography_gpt-5/test/cf_1M
```

| `--model` | Model |
|---|---|
| `random_baseline`, `review_count_baseline` | random order, popularity |
| `collaborative_filtering_baseline` | implicit ALS |
| `supervised_tabular_baseline` | the categorical MLP, with `--param train_pairs=<file of step 1.5>` |
| `azure/<deployment>`, `openai/<model>` | a text model; keys as in [API endpoints](../models.md#api-endpoints) |
| `bifrost/<model>` | a text model behind an OpenAI-compatible gateway: `BIFROST_API_BASE`, `BIFROST_KEY` |

The results folder gets `<prefix>_eval_stats.json`, `<prefix>_predictions.csv` and a log. Give each configuration its
own folder, as the job files do: the selection and the figures refuse a folder with several runs.

## Dataset directories

`build_dataset.py` writes the tables of one dataset in the layout of the benchmark, with a `MANIFEST.json`, so the
package opens it as [a benchmark of your own](../data.md#dataset-directories). The split `train` holds the paper's
validation users and `test` its test users.

| Tables | Hold |
|---|---|
| `candidates` | 10 held-out items and 40 popularity-weighted negatives per user |
| `history`, `profile_interactions` | each user's profile items, which also fit their CF user factors |
| `profiler_inputs` | the text the profile writer reads |
| `interactions/pool`, `train_caps` | the interactions of the users who are never evaluated, and the pool users of each CF training size |
| `items`, `item_text`, `item_metadata` | the items, their texts and fields |
| `catalogue` | every item of the source with its popularity: the pool of the MLP's training negatives |
| `heldout` | every interaction held out of a user's profile: positives of the MLP's pairs for the test split, never negatives |
| `profiles`, `item_tags` | added by steps 1 and 2 |

An existing table is never overwritten: to change one, build a new directory. `generate_profiles.py --max-users N` is a
test run that writes no table. Everything is under `$PAPER_DATA_DIR`:

```
datasets/profiling/<dataset>/       step 0
datasets/<dataset>/                 steps 1.1 and 2, read by the later steps
profile_runs/<dataset>/<model>/     replies of the profile writer (step 1)
<amazon|goodreads>/train_tabular/   training pairs of the MLP (step 1.5)
llm_runs/<dataset>/<model>/         replies of the text model (steps 3 and 4)
```

## Selection

After steps 3 and 4 of a dataset, link the configuration with the best validation NDCG@10 and its test run, at both
training sizes:

```bash
for cap in 100K:100000 1M:1000000
do
    python paper/scripts/results/summarize_best_results.py \
        --results-dir "$PAPER_RESULTS_DIR/$ds" --update-symlinks \
        --symlinks-dir "all-selected-models-cf-train-interactions-${cap%:*}" \
        --config-filter "CollaborativeFilteringClassifier:n_train_interactions=${cap#*:}"
done
```

- `--dry-run` shows the links without making them. Each selection folder gets a `SUMMARY.md`.
- Test scores never choose: the script stops, without changing a link, at several configurations of a model that have
  no validation metric, and at results it cannot read.
- It keeps the newest run of each configuration, so keep runs with other seeds in another results folder.

With all six datasets selected, build the [tables and figures](results.md#from-new-runs).
