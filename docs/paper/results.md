# Tables and figures

## From the stored results

Follow [the installation](index.md#from-the-stored-results), then run one of these from the repository root:

| To generate | Command |
|---|---|
| Table 1 and the full results table | `python paper/figures/reproduce_paper.py --archive paper-results --output out-tables --tables` |
| Figs. 1, 4 and 5 | `python paper/figures/reproduce_paper.py --archive paper-results --output out-main --main` |
| both tables, main and supplementary plots | `python paper/figures/reproduce_paper.py --archive paper-results --output out` |

Allow several minutes on a CPU, and choose a new output folder for each run. `--jobs 4` runs up to four scripts at
once. Extract the archive with `tar`, and do not sort or rewrite its files: the rankings replay the paper's
[order of tied scores](differences.md#order-of-tied-scores), which depends on the row order. To check the extracted
files on Linux: `(cd paper-results && sha256sum --quiet -c paper-results.sha256)`.

| Output | Input in `paper-results/` | Script in [`paper/figures/`](https://github.com/AndreFCruz/preferences-as-text/tree/main/paper/figures) |
|---|---|---|
| Table 1 (168 cells): `tables/table_base_models_cf-variants.tex` | test predictions at 100K and 1M training interactions, with default CF fits | `build_ensemble_tables.py` |
| Full results table (264 cells): `tables/table_all_models_cf-variants.tex` | the same | `build_ensemble_tables.py` |
| Fig. 1, ranking quality as the number of training interactions grows: `figures/fig1.pdf` | validation and test metrics, selected predictions | `plot_cf_scaling_curve.py` |
| Fig. 4, how often collaborative filtering (CF) beats the text model for a user: `figures/fig4.pdf` | the same | `plot_cf_scaling_curve.py` |
| Fig. 5, ensembles of text, tags and interactions: `figures/fig5.pdf`, `figures/fig5-wide.pdf` | test predictions at 1M training interactions | `main_paper_plots.py` |
| Cold and warm users, profile length | the same | `main_paper_plots.py` |
| Popularity by profile length | `figure_inputs/validation_popularity.csv` | `plot_supplement.py` |
| Movies & TV win rates of six language models | `figure_inputs/movies_tv_win_rates.csv` | `plot_supplement.py` |
| CF tuning heatmaps | validation NDCG@10 at the 10M cap | `plot_supplement.py` |

The short names `fig1.pdf` to `fig5-wide.pdf` are those of `--main`; a full run keeps the paper's file names. Figs. 2
and 3 are diagrams in `paper-results/reference/paper_figures/`.

**Checks.** The script compares every score, significance mark and label of both tables, and their LaTeX, with the
paper's, and the plot PDFs byte for byte after masking their creation times. A missing output or a table difference
gives a nonzero exit code. `--ties average` instead ranks tied scores as the benchmark does, prints how many of the
432 cells still match, and never fails on a difference.

**View the tables.** Each file holds one `tabular` block (`booktabs`, `multirow`). To compile both into
`out-tables/tables/results_tables.pdf` with pdfLaTeX:

```bash
(cd out-tables/tables &&
    pdflatex -halt-on-error ../../paper/figures/results_tables.tex)
```

## From new runs

Complete the [pipeline](pipeline.md) on all six datasets, with its [selection](pipeline.md#selection) at 100K and 1M
training interactions.

### Table 1 and the full results table

```bash
python paper/figures/build_ensemble_tables.py \
    --results-root "$PAPER_RESULTS_DIR" --output-dir out-tables/tables
```

Table 1 has the rows Text, Categorical, Interactions (two training sizes, tuned and default settings) and Popularity;
the full table adds four ensembles, each the average of its models' scores for the same user and item. Scores are user
averages of NDCG@10, MRR, AUC and Recall@10. Bold marks the best model and statistical ties (paired Wilcoxon test on the
users shared by the rows of a table, p > 0.05). The full table also underlines the best base model and its ties, unless
they are bold.

### Figs. 1 and 4

They need the full sweep of CF: 154 configurations at each of nine interaction caps, from 1,000 to 10 million (the jobs
`3-*CF_grid-search*` on validation and `4-*CF_grid-search*` on test), and GPT-5 on test. The script selects by
validation NDCG@10 at each training size, directly from the runs. Fig. 4 counts ties as half a win.

```bash
python paper/figures/plot_cf_scaling_curve.py --paper-hero --win-rate-grid \
    --x-axis-mode interactions --splits test --metric user_wise_ndcg_at_10 \
    --results-root "$PAPER_RESULTS_DIR" --imgs-root out/plots
python paper/figures/compute_cf_llm_intersection_points.py \
    --results-root "$PAPER_RESULTS_DIR" --output out/crossovers.md
```

The second command estimates where the curves cross. The plots are `cf_scaling_hero_*.pdf` and `cf_winrate_grid_*.pdf` in `out/plots/amazon_and_goodreads_all/test/`.

### Fig. 5

It uses the predictions selected for Table 1 at 1M training interactions.

```bash
python paper/figures/main_paper_plots.py --main-only \
    --variants all-selected-models-cf-train-interactions-1M \
    --results-root "$PAPER_RESULTS_DIR" --imgs-root out/plots
```

In `out/plots/amazon_and_goodreads_all/test/`, the file ending in `all-ensembles-ndcg-at-10-stacked.test.pdf` has two
rows of three datasets, the one ending in `all-ensembles-ndcg-at-10.test.pdf` one row of six. For the appendix plots of
cold and warm users and of profile length, pass `--metric ndcg_at_10` instead of `--main-only`.

### Six language models on Movies & TV

The supplement compares six models that write the profiles and score the items. Repeat
[steps 0 to 4](pipeline.md#job-order) for each, starting from `paper/scripts/jobs/amazon_Movies_TV_gpt-5/`:

| Model | Results folder | `model` |
|---|---|---|
| GPT-5 | `amazon_Movies_TV_gpt-5` | `azure/gpt-5` |
| GPT-6.1-sol | `amazon_Movies_TV_gpt-6` | `bifrost/gpt-6.1-sol` |
| GPT-6-astra | `amazon_Movies_TV_gpt-6-astra` | `bifrost/gpt-6-astra` |
| Claude Opus 5.5 | `amazon_Movies_TV_claude-opus-5-5` | `bifrost/claude-opus-5-5` |
| GPT-6-luna | `amazon_Movies_TV_gpt-6-luna` | `bifrost/gpt-6-luna` |
| GPT-5-mini | `amazon_Movies_TV_gpt-5-mini` | `bifrost/gpt-5-mini` |

- Set `model` in the profile and text-model jobs, and give each model its own results folder, dataset directories, run
  folders and MLP pairs (`dataset_dir`, `out`, `profiles_from`, `run_dir`, the step-1.5 `output_path` and the MLP jobs'
  `train_pairs`).
- Profile generation and scoring are paid API calls: check the prices first.
- GPT-6-luna and GPT-5-mini share the CF sweep of GPT-6.1-sol. This holds only while their datasets have the same
  candidates: a user without a profile in one of them changes the draws of the users after it. The scripts below stop
  when they differ; then run the CF and popularity jobs for that model too and set its folder in `MODELS`
  ([multi_llm_winrate_figures.py](https://github.com/AndreFCruz/preferences-as-text/blob/main/paper/figures/multi_llm_winrate_figures.py)).

Run the [selection](pipeline.md#selection) for each folder. For the comparison at 10M, also select that size in each
folder with a CF sweep (`ds`: its name):

```bash
variant=all-selected-models
if [ "$ds" = amazon_Movies_TV_gpt-5 ]; then variant=all-selected-models-cf-full-train; fi
python paper/scripts/results/summarize_best_results.py \
    --results-dir "$PAPER_RESULTS_DIR/$ds" \
    --update-symlinks --symlinks-dir "$variant" \
    --config-filter "CollaborativeFilteringClassifier:n_train_interactions=10000000"
```

Then write the summaries (`--results-root` for the GPT-5 results, `--multi-llm-results-root` for the other models,
`--out-dir` for the outputs):

```bash
python paper/figures/multi_llm_winrate_figures.py llm
python paper/figures/multi_llm_metrics.py --split test
python paper/figures/multi_llm_winrate_inputs.py
```
