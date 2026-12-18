# Update the TextPrefBench leaderboard

The [leaderboard](https://socialfoundations.github.io/preferences-as-text/benchmark.html) is built from data. A new model needs no HTML changes.

## Add a model

1. **Get its results** as JSON in the schema of the benchmark's [`reference_results.json`](https://huggingface.co/datasets/acruz/TextPrefBench/blob/main/reference_results.json), with `test` scores for all six datasets. If the run covers only part of the test set, include `settings.n_pairs`. The cost per recommendation is worked out from it.
2. **Add an entry** to `methods` in [`textprefbench_methods.json`](../scripts/tools/textprefbench_methods.json). Use the same `key` as in the results file. One row per model.

   | Field | Value |
   |---|---|
   | `name`, `subtitle` | Name on the chart, and the short line below it in the table |
   | `kind` | `llm` (ranked, in colour) or `baseline` (unranked, striped) |
   | `maker` | For an LLM, its key in [`logos.js`](../site/js/logos.js) |
   | `description`, `details` | Text and extra rows of the hover card |
   | `footnote` | Only for an unusual run, such as a subsample. It also appears in the grey note below the table |
   | `cost_usd` | Cost of the run as scored, or `null`: its tokens at the public list price of the model developer's own API |

3. **Rebuild.** Pass every results file, because each build starts from scratch.

   ```bash
   python scripts/tools/build_site_data.py --results reference_results.json --results new_model.json
   ```

4. **Preview** with `python3 -m http.server 8000 -d site`, then commit `site/data/leaderboard.json` and `site/data/paperfigs-data.js` with the methods file.

## Updates itself

- Six-dataset means and confidence intervals
- Bars, ranks and the order of rows, on both the benchmark page and the landing page
- Cost per million recommendations, so a run on a subsample compares with a full run
- The rank correlation between datasets, in the grey note below the table
- The footnotes in that note

## Check by hand

- [ ] **Logo.** A maker missing from `logos.js` gets a badge with its first letter. Add its logo and colour there.
- [ ] **Footnotes.** Remove a model's `footnote` when its full run replaces a subsample, as for GPT-6 Luna.
- [ ] **Rank correlation.** Read the sentence again. It covers every row, baselines included, and is coarse with few rows.
- [ ] **Baseline text.** If a baseline is refitted, update its `description` and `details`.
- [ ] **1M Clicks (CF).** Its scores are the `clicks_1m` entry of `reference_results.json`. Versions of that file without the entry stop the build with "No results for 'clicks_1m'". In that case, pass the results as one more `--results` file. To get them, run `python examples/interactions_als.py --max-interactions 1000000 --seed 0 --out clicks_1m.json` in a [full local copy](https://huggingface.co/datasets/acruz/TextPrefBench/blob/main/LINKING.md#rebuild-the-full-benchmark) of the benchmark, then move each dataset's `metrics` to `results` in the schema above.
- [ ] **Datasets.** If the test set changes, update `test_pairs` in the methods file, and the dataset table and the line above it in `benchmark.html`.
- [ ] **Hugging Face.** Keep `reference_results.json`, `BASELINES.md` and the dataset card in line with the page.
- [ ] **Layout.** Look at the chart on a phone and in dark mode, especially with long model names.
