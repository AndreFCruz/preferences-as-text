# Run new experiments

For the published figures, use the [stored results](experiments/reproduce.md). The steps below train and evaluate models on the [source datasets](data.md).

## Setup

Run from the repository root in a fresh Python 3.11 environment. The base install covers collaborative filtering, the MLP and plotting. Add the full requirements for language models and item embeddings.

```bash
python -m pip install .
python -m pip install -r requirements/full.txt
export LLMS_FOR_MD_DB_DIR="$PWD/databases"
export LLMS_FOR_MD_DATA_DIR="$PWD/data"
export LLMS_FOR_MD_RESULTS_DIR="$PWD/results"
```

Build the [databases](data.md) in the first directory. The other two hold generated inputs and model outputs. For alternative paths and provider credentials, see [site.example.env](../site.example.env). The job launcher also reads `.env`. Keep credentials out of Git. Treat local results as private. They can include filesystem paths, profiles and model requests.

## Preview a job

Choose a folder under [scripts/jobs](../scripts/jobs). This example prints the command for checking the Goodreads History split.

```bash
ds=goodreads_history-and-biography_gpt-5
python scripts/submit_htcondor_jobs.py --dry-run \
    --job-file "scripts/jobs/$ds/0-print-eval-data-split-stats.json" \
    --root-results-dir "$LLMS_FOR_MD_RESULTS_DIR/$ds/step0"
```

- Run the printed commands locally or with your scheduler. Omitting `--dry-run` submits to HTCondor and requires its Python bindings.
- Each JSON file can expand to many commands. Check the command count and API costs first.
- Jobs with `--use-tmp-dir` copy the database to local scratch space. Allow enough space for the copy.

## Job order

Repeat the preview with the relevant JSON filename. Use `$LLMS_FOR_MD_RESULTS_DIR/$ds/validation` for step 3 and `$LLMS_FOR_MD_RESULTS_DIR/$ds/test` for step 4.

| Step | Job filename | Output |
|---|---|---|
| 0 | `0-*` | Split sizes and database hash |
| 1 | `1-generate-user-profiles_*` | Profiles, user tags and evaluation candidates for both splits |
| 1.5 | `1.5-*` | Positive and negative MLP training pairs |
| 2 | `2-generate_*`, then `2-cluster_*` | Item tags and merged user tags |
| 3 | `3-*` | Validation predictions and metrics |
| 4 | `4-*` | Test predictions and metrics |

Profiles and evaluation points have split-specific filenames. If your filenames differ, update the paths in subsequent jobs. The `representative` MLP jobs are subsets of the full grid. Skip them when running the full grid.

| Model | Jobs in steps 3 and 4 | Resources per dataset |
|---|---|---|
| Popularity | `*_baselines_validation.json`, `*_baselines_test.json` | CPU |
| Collaborative filtering | Both `*CF_grid-search*` files per split, plus `*CF_default*` on test | 1,386 grid fits per split, about 1 to 3 CPU hours per fit |
| Categorical MLP | `*unclustered-mlp*` | Up to 160 configurations per split. Item tagging takes about 8 to 10 GPU hours per split |
| Text | `*LLM-gpt-5_test*` | About 50,000 paid calls per dataset, plus profile generation |

GPT-5 writes test profiles and GPT-5 mini writes validation profiles. Test scoring uses GPT-5. GPT-5 mini validation scoring is optional and has jobs for five datasets, excluding Fantasy & Paranormal.

## Selection

After steps 3 and 4, run the following for each dataset. It links the best validation NDCG@10 configuration and its test run at both training sizes. Add `--dry-run` to preview the links.

```bash
for cap in 100K 1M
do
    interactions=100000
    if [ "$cap" = 1M ]; then interactions=1000000; fi
    python scripts/results/summarize_best_results.py \
        --results-dir "$LLMS_FOR_MD_RESULTS_DIR/$ds" \
        --selection-metric user_wise_ndcg_at_10 --update-symlinks \
        --symlinks-dir "all-selected-models-cf-train-interactions-$cap" \
        --config-filter "CollaborativeFilteringClassifier:n_train_interactions=$interactions"
done
```

Each selection directory contains a `SUMMARY.md`. Keep seed replicates in separate results directories because selection retains the newest run per configuration. Once all six datasets are ready, build [Table 1](experiments/table1_base_models.md), [Figs. 1 and 4](experiments/fig1_fig4_cf_scaling.md) and [Fig. 5](experiments/fig5_ensembles.md).

## Training and evaluation

The test MLP trains on validation interactions and test users' profile interactions. Collaborative filtering trains on the pool and uses each evaluation user's profile interactions to fit their user factors.

This release fixes a parsing error that garbled Amazon product metadata in the original runs.
